"""Evaluate a local JEPA-WAM checkpoint on LIBERO-Plus."""

import json
import os
import re
import sys
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Union

import draccus
import numpy as np
import torch
import tqdm

LIBERO_PATH = os.environ.get("LIBERO_PATH")
if not LIBERO_PATH:
    raise RuntimeError("Set LIBERO_PATH to a LIBERO-Plus checkout before running evaluation.")
if LIBERO_PATH not in sys.path:
    sys.path.insert(0, LIBERO_PATH)

from libero.libero import benchmark

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import _is_native_prismatic_checkpoint_path
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)
from prismatic.vla.constants import NUM_ACTIONS_CHUNK


class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL.value: 220,
    TaskSuite.LIBERO_OBJECT.value: 280,
    TaskSuite.LIBERO_GOAL.value: 300,
    TaskSuite.LIBERO_10.value: 520,
    TaskSuite.LIBERO_90.value: 400,
}

LIBERO_PLUS_CATEGORIES = (
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
    "Objects Layout",
)

CATEGORY_ALIASES = {
    "camera": "Camera Viewpoints",
    "robot": "Robot Initial States",
    "language": "Language Instructions",
    "light": "Light Conditions",
    "background": "Background Textures",
    "sensor": "Sensor Noise",
    "noise": "Sensor Noise",
    "objects": "Objects Layout",
    "layout": "Objects Layout",
}

SENSOR_NOISE_ENV_RESOLUTION = 224


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class GenerateConfig:
    pretrained_checkpoint: Union[str, Path] = ""
    base_vlm: Union[str, Path] = ""
    llm_checkpoint_path: Union[str, Path] = ""
    vjepa_checkpoint_path: Union[str, Path] = ""
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL.value
    libero_plus_categories: str = "all"
    num_trials_per_task: int = 1
    max_tasks: Optional[int] = None
    max_episode_steps: Optional[int] = None
    num_steps_wait: int = 10
    num_open_loop_steps: int = field(
        default_factory=lambda: int(os.environ.get("JEPA_OPEN_LOOP_STEPS", str(NUM_ACTIONS_CHUNK)))
    )
    env_img_res: int = 384
    unnorm_key: Optional[str] = None
    local_log_dir: str = "./experiments/logs"
    save_rollouts: bool = True
    seed: int = 7
    # Optional instruction decomposition. Disabled by default; when enabled the
    # episode's step budget is split evenly across ordered subtasks and only the
    # instruction string changes at each boundary. Success detection, the step
    # budget, and every other evaluation behaviour stay unchanged.
    # The subtask plan is generated offline by the model and read from disk, so
    # no extra model is loaded during evaluation.
    decompose_instructions: bool = field(default_factory=lambda: _env_flag("JEPA_DECOMPOSE"))
    instruction_plan_path: str = field(
        default_factory=lambda: os.environ.get(
            "JEPA_PLAN_PATH",
            str(Path(__file__).resolve().parents[3] / "experiments" / "instruction_plans" / "libero_spatial.json"),
        )
    )
    # Parallel evaluation: each process owns one disjoint shard of the task ids.
    task_shard_index: int = field(default_factory=lambda: int(os.environ.get("JEPA_TASK_SHARD_INDEX", "0")))
    task_num_shards: int = field(default_factory=lambda: int(os.environ.get("JEPA_TASK_NUM_SHARDS", "1")))
    eval_run_tag: str = field(default_factory=lambda: os.environ.get("JEPA_EVAL_TAG", ""))
    summary_json: Optional[str] = field(default_factory=lambda: os.environ.get("JEPA_SUMMARY_JSON"))
    # Standard LIBERO suites (original 10-task spatial/object/goal/10), as opposed
    # to the LIBERO-Plus perturbation benchmark in the same checkout.
    standard_libero: bool = field(default_factory=lambda: _env_flag("JEPA_STANDARD_LIBERO"))


@dataclass
class EvalStats:
    total_episodes: int = 0
    total_successes: int = 0
    category_totals: Dict[str, int] = field(default_factory=dict)
    category_successes: Dict[str, int] = field(default_factory=dict)
    difficulty_totals: Dict[int, int] = field(default_factory=dict)
    difficulty_successes: Dict[int, int] = field(default_factory=dict)


def _classification_path() -> Path:
    return Path(LIBERO_PATH) / "libero" / "libero" / "benchmark" / "task_classification.json"


def _load_task_classification(task_suite_name: str) -> Dict[str, dict]:
    path = _classification_path()
    if not path.is_file():
        raise ValueError(f"LIBERO-Plus task classification not found: {path}")

    with open(path, "r", encoding="utf-8") as handle:
        classification = json.load(handle)
    entries = classification.get(task_suite_name)
    if not isinstance(entries, list) or not entries:
        if task_suite_name == "libero_90":
            # Standard LIBERO-90 is not part of the LIBERO-Plus classification.
            # Evaluate all 90 original tasks with no category/difficulty labels.
            print("[eval] `libero_90` has no LIBERO-Plus classification; evaluating standard LIBERO-90 tasks.")
            return {}
        raise ValueError(f"No LIBERO-Plus classification entries found for `{task_suite_name}` in {path}")

    return {str(entry["name"]): entry for entry in entries if entry.get("name")}


def _resolve_categories(spec: str) -> Optional[set[str]]:
    normalized = str(spec or "all").strip()
    if normalized.lower() in {"all", "*"}:
        return None

    selected = set()
    for raw_category in normalized.split(","):
        category = raw_category.strip()
        if not category:
            continue
        canonical = CATEGORY_ALIASES.get(category.lower(), category)
        if canonical not in LIBERO_PLUS_CATEGORIES:
            raise ValueError(
                f"Unsupported LIBERO-Plus category `{category}`. "
                f"Choose from {LIBERO_PLUS_CATEGORIES} or use `all`."
            )
        selected.add(canonical)
    return selected or None


def _validate_config(cfg: GenerateConfig) -> None:
    if not _is_native_prismatic_checkpoint_path(cfg.pretrained_checkpoint):
        raise ValueError("pretrained_checkpoint must be a local `runs/.../checkpoints/*.pt` file.")
    for name in ("base_vlm", "llm_checkpoint_path", "vjepa_checkpoint_path"):
        path = Path(os.path.expanduser(str(getattr(cfg, name))))
        if not path.exists():
            raise ValueError(f"{name} does not exist: {path}")
    if cfg.task_suite_name not in TASK_MAX_STEPS:
        raise ValueError(f"Unsupported suite `{cfg.task_suite_name}`; choose from {sorted(TASK_MAX_STEPS)}.")
    if cfg.num_trials_per_task <= 0:
        raise ValueError("num_trials_per_task must be positive.")
    if cfg.max_tasks is not None and cfg.max_tasks <= 0:
        raise ValueError("max_tasks must be positive when provided.")
    if cfg.max_episode_steps is not None and cfg.max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive when provided.")
    if cfg.num_open_loop_steps <= 0:
        raise ValueError("num_open_loop_steps must be positive.")
    if cfg.task_num_shards <= 0:
        raise ValueError("task_num_shards must be positive.")
    if not (0 <= cfg.task_shard_index < cfg.task_num_shards):
        raise ValueError(
            f"task_shard_index={cfg.task_shard_index} must be in [0, {cfg.task_num_shards})."
        )


def _resolve_unnorm_key(cfg: GenerateConfig, model) -> None:
    candidates = [cfg.unnorm_key, cfg.task_suite_name, f"{cfg.task_suite_name}_no_noops"]
    cfg.unnorm_key = next((key for key in candidates if key and key in model.norm_stats), None)
    if cfg.unnorm_key is None and len(model.norm_stats) == 1:
        # Checkpoints trained on a single (e.g. partial) dataset expose exactly
        # one statistics key; use it instead of failing the suite-name match.
        cfg.unnorm_key = next(iter(model.norm_stats))
    if cfg.unnorm_key is None:
        # Standard LIBERO-90 has no statistics in the four-suite checkpoint.
        # The action/proprio spaces are shared, so use the closest LIBERO-10
        # statistics as a normalization proxy.
        fallback = next((key for key in model.norm_stats if "libero_10" in key), None)
        if fallback is None and model.norm_stats:
            fallback = next(iter(model.norm_stats))
        if fallback is not None:
            cfg.unnorm_key = fallback
            print(
                f"[eval] No norm stats for `{cfg.task_suite_name}`; using `{fallback}` as proxy."
            )
    if cfg.unnorm_key is None:
        raise ValueError(f"No matching unnorm key in checkpoint statistics: {sorted(model.norm_stats)}")


class _StandardSuite:
    """Minimal original-LIBERO suite built from the base BDDL/init files."""

    def __init__(self, name: str, tasks):
        self.name = name
        self.tasks = tasks
        self.n_tasks = len(tasks)

    def get_task(self, index: int):
        return self.tasks[index]

    def get_task_init_states(self, index: int):
        from libero.libero import get_libero_path

        task = self.tasks[index]
        init_path = os.path.join(
            get_libero_path("init_states"),
            task.problem_folder,
            task.init_states_file,
        )
        return torch.load(init_path)


def _build_standard_suite(task_suite_name: str) -> _StandardSuite:
    """Rebuild the original 10-task LIBERO suite from base BDDL/init files.

    The LIBERO-Plus checkout stores the base files next to the perturbation
    variants, but its benchmark task map only contains perturbed names.
    """
    from libero.libero import get_libero_path
    from libero.libero.benchmark import Task, grab_language_from_filename

    perturbation = re.compile(
        r"(_add_\d+|_table_\d+|_tb_\d+|_light_\d+|_view_|_level| copy|_language_)"
    )
    bddl_dir = Path(get_libero_path("bddl_files")) / task_suite_name
    init_dir = Path(get_libero_path("init_states")) / task_suite_name

    names = []
    for bddl_path in sorted(bddl_dir.glob("*.bddl")):
        name = bddl_path.stem
        if perturbation.search(name):
            continue
        if not (init_dir / f"{name}.pruned_init").exists():
            continue
        names.append(name)

    tasks = [
        Task(
            name=name,
            language=grab_language_from_filename(task_suite_name, f"{name}.bddl"),
            problem="Libero",
            problem_folder=task_suite_name,
            bddl_file=f"{name}.bddl",
            init_states_file=f"{name}.pruned_init",
        )
        for name in names
    ]
    print(f"[eval] Standard LIBERO suite `{task_suite_name}`: {len(tasks)} tasks")
    return _StandardSuite(task_suite_name, tasks)


def _prepare_observation(obs) -> dict:
    proprio = np.concatenate(
        [
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        ]
    )
    return {
        "full_image": get_libero_image(obs),
        "wrist_image": get_libero_wrist_image(obs),
        "state": proprio,
    }


def _process_action(action: np.ndarray) -> np.ndarray:
    return invert_gripper_action(normalize_gripper_action(action, binarize=True))


# LIBERO-Plus appends a perturbation id to the instruction text, e.g.
# "... on the plate table 12", "... view 0 0 100 0 0 initstate 1 noise 3",
# "... add 10" or "... level2 sample1". Plans are keyed by the base instruction.
_INSTRUCTION_SUFFIX_RE = re.compile(
    r"\s+(?:view(?:\s+-?\d+)+(?:\s+initstate\s+\d+)?(?:\s+noise\s+\d+)?|"
    r"table\s+\d+|tb\s+\d+|light\s+\d+|add\s+\d+|level\d+\s+sample\d+)\s*$",
    re.IGNORECASE,
)
_PLAN_CACHE = {}


def _split_instruction(instruction: str) -> tuple:
    """Split off the LIBERO-Plus perturbation suffix from an instruction."""
    text = " ".join(str(instruction).strip().split())
    match = _INSTRUCTION_SUFFIX_RE.search(text)
    if match is None:
        return text, ""
    return text[: match.start()].strip(), text[match.start() :].strip()


def _load_instruction_plan(path: str) -> dict:
    plan_path = Path(os.path.expanduser(str(path)))
    if not plan_path.is_file():
        print(f"[decompose] instruction plan not found: {plan_path}; falling back to raw instructions")
        return {}
    try:
        with open(plan_path, "r", encoding="utf-8") as handle:
            plan = json.load(handle)
    except (json.JSONDecodeError, OSError) as error:
        print(f"[decompose] could not read instruction plan {plan_path}: {error}; falling back")
        return {}
    return plan if isinstance(plan, dict) else {}


def _subtasks_for(instruction: str, plan_path: str) -> list:
    """Look up the model-written subtask plan, preserving the perturbation suffix."""
    key = str(plan_path)
    if key not in _PLAN_CACHE:
        _PLAN_CACHE[key] = _load_instruction_plan(plan_path)
    plan = _PLAN_CACHE[key]

    base, suffix = _split_instruction(instruction)
    subtasks = plan.get(base) or plan.get(instruction)
    if not isinstance(subtasks, list):
        return [instruction]
    subtasks = [str(item).strip() for item in subtasks if str(item).strip()]
    if not subtasks:
        return [instruction]
    if suffix:
        subtasks[-1] = f"{subtasks[-1]} {suffix}"
    return subtasks


def _run_episode(
    cfg: GenerateConfig,
    env,
    task_description: str,
    model,
    initial_state,
    log_file=None,
):
    env.reset()
    obs = env.set_init_state(initial_state)
    action_queue = deque(maxlen=cfg.num_open_loop_steps)
    replay_images = []

    def episode_log(message: str) -> None:
        if log_file is not None:
            _log(message, log_file)
        else:
            print(message)

    episode_steps = cfg.max_episode_steps or TASK_MAX_STEPS[cfg.task_suite_name]
    subtasks = (
        _subtasks_for(task_description, cfg.instruction_plan_path)
        if cfg.decompose_instructions
        else [task_description]
    )
    subtasks = subtasks or [task_description]
    num_subtasks = len(subtasks)
    boundaries = [episode_steps * (idx + 1) // num_subtasks for idx in range(num_subtasks)]
    subtask_idx = 0
    if num_subtasks > 1:
        episode_log(f"[decompose] {task_description} -> {num_subtasks} subtasks")
        for idx, subtask in enumerate(subtasks):
            episode_log(f"  {idx + 1}. {subtask}")

    for step in range(episode_steps + cfg.num_steps_wait):
        if step < cfg.num_steps_wait:
            obs, _, done, _ = env.step(get_libero_dummy_action())
            if done:
                return True, replay_images
            continue

        env_step = step - cfg.num_steps_wait
        while subtask_idx < num_subtasks - 1 and env_step >= boundaries[subtask_idx]:
            subtask_idx += 1
            episode_log(
                f"[subtask {subtask_idx + 1}/{num_subtasks}] step {env_step}: {subtasks[subtask_idx]}"
            )

        replay_images.append(get_libero_image(obs))
        if not action_queue:
            action_queue.extend(
                get_action(cfg, model, _prepare_observation(obs), subtasks[subtask_idx])
            )
        action = _process_action(np.asarray(action_queue.popleft()))
        obs, _, done, _ = env.step(action.tolist())
        if done:
            return True, replay_images

    return False, replay_images


def _record_episode(stats: EvalStats, success: bool, category: Optional[str], difficulty: Optional[int]) -> None:
    stats.total_episodes += 1
    stats.total_successes += int(success)
    if category is not None:
        stats.category_totals[category] = stats.category_totals.get(category, 0) + 1
        stats.category_successes[category] = stats.category_successes.get(category, 0) + int(success)
    if difficulty is not None:
        stats.difficulty_totals[difficulty] = stats.difficulty_totals.get(difficulty, 0) + 1
        stats.difficulty_successes[difficulty] = stats.difficulty_successes.get(difficulty, 0) + int(success)


def _log(message: str, log_file) -> None:
    print(message)
    log_file.write(message + "\n")
    log_file.flush()


def _log_summary(stats: EvalStats, log_file) -> float:
    success_rate = stats.total_successes / stats.total_episodes if stats.total_episodes else 0.0
    _log(f"Overall: {stats.total_successes}/{stats.total_episodes} = {success_rate:.4f}", log_file)

    for category in LIBERO_PLUS_CATEGORIES:
        total = stats.category_totals.get(category, 0)
        if total:
            successes = stats.category_successes.get(category, 0)
            _log(f"{category}: {successes}/{total} = {successes / total:.4f}", log_file)
    for difficulty in sorted(stats.difficulty_totals):
        total = stats.difficulty_totals[difficulty]
        successes = stats.difficulty_successes.get(difficulty, 0)
        _log(f"Difficulty {difficulty}: {successes}/{total} = {successes / total:.4f}", log_file)
    return success_rate


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> float:
    _validate_config(cfg)
    selected_categories = _resolve_categories(cfg.libero_plus_categories)
    if cfg.standard_libero:
        task_metadata = {}
        task_suite = _build_standard_suite(cfg.task_suite_name)
    else:
        task_metadata = _load_task_classification(cfg.task_suite_name)
        task_suite = None
    set_seed_everywhere(cfg.seed)
    model = get_model(cfg)
    _resolve_unnorm_key(cfg, model)

    log_dir = Path(cfg.local_log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"-{cfg.eval_run_tag}" if cfg.eval_run_tag else ""
    log_path = log_dir / f"libero-plus-{cfg.task_suite_name}-{DATE_TIME}{tag_suffix}.txt"
    if task_suite is None:
        task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    stats = EvalStats()
    evaluated_tasks = 0

    with open(log_path, "w", encoding="utf-8") as log_file:
        _log(f"Suite: {cfg.task_suite_name}", log_file)
        _log(f"Categories: {cfg.libero_plus_categories}", log_file)
        _log(f"Standard LIBERO: {cfg.standard_libero}", log_file)
        _log(
            f"Shard: {cfg.task_shard_index}/{cfg.task_num_shards} tag=`{cfg.eval_run_tag}`",
            log_file,
        )
        _log(
            f"Open-loop steps: {cfg.num_open_loop_steps}/{NUM_ACTIONS_CHUNK}",
            log_file,
        )
        for task_id in tqdm.tqdm(range(task_suite.n_tasks), desc=cfg.task_suite_name):
            if cfg.task_num_shards > 1 and (task_id % cfg.task_num_shards) != cfg.task_shard_index:
                continue
            task = task_suite.get_task(task_id)
            metadata = task_metadata.get(task.name, {})
            category = metadata.get("category")
            difficulty_value = metadata.get("difficulty_level")
            difficulty = int(difficulty_value) if difficulty_value is not None else None
            if selected_categories is not None and category not in selected_categories:
                continue
            if cfg.max_tasks is not None and evaluated_tasks >= cfg.max_tasks:
                break

            initial_states = task_suite.get_task_init_states(task_id)
            if len(initial_states) < cfg.num_trials_per_task:
                raise ValueError(
                    f"Task `{task.name}` only has {len(initial_states)} initial states, "
                    f"but {cfg.num_trials_per_task} trials were requested."
                )

            env_resolution = SENSOR_NOISE_ENV_RESOLUTION if category == "Sensor Noise" else cfg.env_img_res
            env, task_description = get_libero_env(task, resolution=env_resolution)
            task_successes = 0
            try:
                for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task), leave=False):
                    success, replay_images = _run_episode(
                        cfg,
                        env,
                        task_description,
                        model,
                        initial_states[episode_idx],
                        log_file=log_file,
                    )
                    task_successes += int(success)
                    _record_episode(stats, success, category, difficulty)
                    if cfg.save_rollouts:
                        save_rollout_video(
                            replay_images,
                            stats.total_episodes,
                            success,
                            task_description,
                            log_file=log_file,
                            task_suite_name=cfg.task_suite_name,
                            run_tag=cfg.eval_run_tag,
                        )
            finally:
                env.close()

            _log(
                f"{task_id:03d} [{category or 'Unclassified'}] {task_description}: "
                f"{task_successes}/{cfg.num_trials_per_task}",
                log_file,
            )
            evaluated_tasks += 1

        if stats.total_episodes == 0:
            raise ValueError("No LIBERO-Plus tasks matched the requested category filter.")
        success_rate = _log_summary(stats, log_file)
        if cfg.summary_json:
            summary = {
                "suite": cfg.task_suite_name,
                "categories": cfg.libero_plus_categories,
                "num_trials_per_task": cfg.num_trials_per_task,
                "shard_index": cfg.task_shard_index,
                "num_shards": cfg.task_num_shards,
                "run_tag": cfg.eval_run_tag,
                "total_episodes": stats.total_episodes,
                "total_successes": stats.total_successes,
                "success_rate": success_rate,
                "category_totals": stats.category_totals,
                "category_successes": stats.category_successes,
                "difficulty_totals": {str(k): v for k, v in stats.difficulty_totals.items()},
                "difficulty_successes": {str(k): v for k, v in stats.difficulty_successes.items()},
            }
            summary_path = Path(cfg.summary_json)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            with open(summary_path, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, ensure_ascii=False, indent=2)
            _log(f"Summary written: {summary_path}", log_file)
        return success_rate


if __name__ == "__main__":
    eval_libero()
