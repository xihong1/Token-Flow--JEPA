#!/usr/bin/env bash
# Fine-tune / train a token-flow JEPA-WAM (LLM action slots, no external head).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

TORCHRUN_BIN="${TORCHRUN_BIN:-$(command -v torchrun || true)}"
if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
    # Prefer the project environment's Python (works even when another conda
    # env is active in the invoking shell, e.g. inside tmux).
    TORCHRUN_CMD=("${PYTHON_BIN}" -m torch.distributed.run)
elif [[ -n "${TORCHRUN_BIN}" && -x "${TORCHRUN_BIN}" ]]; then
    TORCHRUN_CMD=("${TORCHRUN_BIN}")
else
    TORCHRUN_CMD=()
fi

LOG_DIR="${LOG_DIR:-./logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_token_flow_$(date +%Y%m%d_%H%M%S).log"

: "${LIBERO_DATA:?Set LIBERO_DATA to the modified LIBERO RLDS dataset root}"
: "${QWEN_PATH:?Set QWEN_PATH to the Qwen2.5-0.5B directory}"
: "${VJEPA_CKPT:?Set VJEPA_CKPT to the V-JEPA 2.1 ViT-L checkpoint}"
: "${BASE_VLM_RUN:?Set BASE_VLM_RUN to the pretrained VLM run directory}"
: "${CHECKPOINT:?Set CHECKPOINT to the released LIBERO policy checkpoint for warm start}"

RUNS_DIR="${RUNS_DIR:-./runs_token_flow}"
STEPS="${STEPS:-1000}"
NPROC="${NPROC:-1}"
BATCH="${BATCH:-2}"
GLOBAL_BATCH=$(( BATCH * NPROC ))
LR="${LR:-1e-4}"
MIN_LR="${MIN_LR:-1e-5}"
SHUFFLE="${SHUFFLE:-512}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
RUN_ID_NOTE="${RUN_ID_NOTE:-token-flow}"
DATA_MIX="${DATA_MIX:-libero_4_task_suites_no_noops}"
INIT_CKPT="${INIT_CKPT:-${CHECKPOINT}}"

if [[ ${#TORCHRUN_CMD[@]} -eq 0 ]]; then
    echo "torchrun is not available. Activate the project environment or set TORCHRUN_BIN." >&2
    exit 1
fi

CMD=(
    "${TORCHRUN_CMD[@]}" --standalone --nnodes 1 --nproc-per-node "${NPROC}" --module prismatic.training.train
    --vla.base_vlm "${BASE_VLM_RUN}"
    --vla.vjepa_checkpoint_path "${VJEPA_CKPT}"
    --vla.action_head_type token_flow
    --vla.llm_use_flash_attention_2 False
    --vla.expected_world_size "${NPROC}"
    --vla.global_batch_size "${GLOBAL_BATCH}"
    --vla.per_device_batch_size "${BATCH}"
    --vla.max_steps "${STEPS}"
    --vla.data_mix "${DATA_MIX}"
    --vla.shuffle_buffer_size "${SHUFFLE}"
    --vla.learning_rate "${LR}"
    --vla.min_learning_rate "${MIN_LR}"
    --initial_checkpoint "${INIT_CKPT}"
    --llm_checkpoint_path "${QWEN_PATH}"
    --data_root_dir "${LIBERO_DATA}"
    --run_root_dir "${RUNS_DIR}"
    --run_id_note "${RUN_ID_NOTE}"
    --save_interval "${SAVE_INTERVAL}"
    --seed 7
    --use_swanlab False
    --cpu_memory_log_interval 0
    --debug_batch_shapes False
    --debug_memory_stats False
)

"${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
echo "Log saved to: ${LOG_FILE}"
