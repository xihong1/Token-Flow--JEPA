#!/usr/bin/env bash
# Parallel LIBERO-Plus evaluation: task sharding across GPUs, N workers per GPU.
#
# Usage:
#   CUDA_VISIBLE_DEVICES is NOT used here; pass explicit GPU ids via GPUS.
#   GPUS=0,1,2,3 WORKERS_PER_GPU=3 \
#     bash vla-scripts/libero_plus_parallel.sh "$CHECKPOINT" libero_spatial all 1
#
# Videos are written to ./rollout/<suite>/<date>/ with a --shardX-of-Y tag.
# Per-shard summaries are merged into <OUT_DIR>/merged_summary.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/setup_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/setup_env.sh"
fi

CHECKPOINT="${1:-${CHECKPOINT:-}}"
TASK_SUITE="${2:-${TASK_SUITE:-libero_spatial}}"
CATEGORIES="${3:-${CATEGORIES:-all}}"
TRIALS="${4:-${TRIALS:-1}}"

GPUS="${GPUS:-0,1,2,3}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
SAVE_ROLLOUTS="${SAVE_ROLLOUTS:-True}"
OPEN_LOOP_STEPS="${OPEN_LOOP_STEPS:-8}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/eval_parallel/$(date +%Y%m%d_%H%M%S)}"

if [[ -z "${CHECKPOINT}" ]]; then
    echo "Usage: GPUS=0,1,2,3 WORKERS_PER_GPU=2 bash vla-scripts/libero_plus_parallel.sh CHECKPOINT [SUITE] [CATEGORIES] [TRIALS]" >&2
    exit 1
fi

IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
NUM_GPUS=${#GPU_ARR[@]}
NUM_SHARDS=$(( NUM_GPUS * WORKERS_PER_GPU ))
mkdir -p "${OUT_DIR}"

echo "Parallel LIBERO-Plus evaluation"
echo "  checkpoint : ${CHECKPOINT}"
echo "  suite      : ${TASK_SUITE} | categories: ${CATEGORIES} | trials: ${TRIALS}"
echo "  GPUs       : ${GPUS} x ${WORKERS_PER_GPU} workers = ${NUM_SHARDS} shards"
echo "  save videos: ${SAVE_ROLLOUTS} | open-loop steps: ${OPEN_LOOP_STEPS}"
echo "  output dir : ${OUT_DIR}"

pids=()
shard=0
for ((worker = 0; worker < WORKERS_PER_GPU; worker++)); do
    for ((gpu_index = 0; gpu_index < NUM_GPUS; gpu_index++)); do
        gpu="${GPU_ARR[$gpu_index]}"
        tag="shard${shard}of${NUM_SHARDS}"
        printf '  starting %s on GPU %s\n' "${tag}" "${gpu}"
        CUDA_VISIBLE_DEVICES="${gpu}" \
        JEPA_TASK_SHARD_INDEX="${shard}" \
        JEPA_TASK_NUM_SHARDS="${NUM_SHARDS}" \
        JEPA_EVAL_TAG="${tag}" \
        JEPA_SUMMARY_JSON="${OUT_DIR}/shard${shard}.json" \
        JEPA_OPEN_LOOP_STEPS="${OPEN_LOOP_STEPS}" \
        SAVE_ROLLOUTS="${SAVE_ROLLOUTS}" \
        bash "${SCRIPT_DIR}/libero_plus.sh" "${CHECKPOINT}" "${TASK_SUITE}" "${CATEGORIES}" "${TRIALS}" \
            > "${OUT_DIR}/shard${shard}.log" 2>&1 &
        pids+=("$!")
        shard=$(( shard + 1 ))
    done
done

fail=0
for index in "${!pids[@]}"; do
    if ! wait "${pids[$index]}"; then
        echo "shard ${index} FAILED (see ${OUT_DIR}/shard${index}.log)" >&2
        fail=1
    fi
done

echo "All shards finished. Merging summaries..."
python3 "${SCRIPT_DIR}/merge_eval_summaries.py" \
    --summary_dir "${OUT_DIR}" \
    --output "${OUT_DIR}/merged_summary.json" || true

echo "Per-shard logs: ${OUT_DIR}/shard*.log"
echo "Rollout videos: ./rollout/${TASK_SUITE}/"
exit "${fail}"
