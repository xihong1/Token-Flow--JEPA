#!/usr/bin/env python
"""Merge per-shard LIBERO-Plus evaluation summaries."""

import argparse
import glob
import json
from pathlib import Path

CATEGORY_ORDER = (
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
    "Objects Layout",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    files = sorted(glob.glob(str(Path(args.summary_dir) / "shard*.json")))
    if not files:
        raise SystemExit(f"No shard summaries found in {args.summary_dir}")

    total = successes = 0
    category_totals, category_successes = {}, {}
    difficulty_totals, difficulty_successes = {}, {}
    suites = set()
    shards = []

    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        suites.add(data["suite"])
        shards.append((data["shard_index"], data["num_shards"], data["total_episodes"]))
        total += data["total_episodes"]
        successes += data["total_successes"]
        for key, value in data["category_totals"].items():
            category_totals[key] = category_totals.get(key, 0) + value
        for key, value in data["category_successes"].items():
            category_successes[key] = category_successes.get(key, 0) + value
        for key, value in data["difficulty_totals"].items():
            difficulty_totals[key] = difficulty_totals.get(key, 0) + value
        for key, value in data["difficulty_successes"].items():
            difficulty_successes[key] = difficulty_successes.get(key, 0) + value

    rate = successes / total if total else 0.0
    print(f"Shards merged: {len(files)} (expected unique shard ids: {len({s[0] for s in shards})})")
    print(f"Suites: {sorted(suites)}")
    print(f"Overall: {successes}/{total} = {rate:.4f}")
    for category in CATEGORY_ORDER:
        cat_total = category_totals.get(category, 0)
        if cat_total:
            cat_success = category_successes.get(category, 0)
            print(f"{category}: {cat_success}/{cat_total} = {cat_success / cat_total:.4f}")
    for difficulty in sorted(difficulty_totals, key=lambda value: int(value)):
        diff_total = difficulty_totals[difficulty]
        diff_success = difficulty_successes.get(difficulty, 0)
        print(f"Difficulty {difficulty}: {diff_success}/{diff_total} = {diff_success / diff_total:.4f}")

    merged = {
        "suites": sorted(suites),
        "shards": [list(item) for item in sorted(shards)],
        "total_episodes": total,
        "total_successes": successes,
        "success_rate": rate,
        "category_totals": category_totals,
        "category_successes": category_successes,
        "difficulty_totals": difficulty_totals,
        "difficulty_successes": difficulty_successes,
    }
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(merged, handle, ensure_ascii=False, indent=2)
        print(f"Merged summary written: {output_path}")


if __name__ == "__main__":
    main()
