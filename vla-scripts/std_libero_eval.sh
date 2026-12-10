#!/usr/bin/env bash
# Standard LIBERO (original 10-task suites) evaluation for Token-Flow.
# Optional: set BASELINE_CKPT to also run the reference checkpoint.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -f "${REPO_ROOT}/setup_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/setup_env.sh"
fi

TOKENFLOW_CKPT="${TOKENFLOW_CKPT:-${1:-}}"
if [[ -z "${TOKENFLOW_CKPT}" ]]; then
    TOKENFLOW_CKPT="$(ls -td "${REPO_ROOT}"/runs_token_flow/*/checkpoints/latest-checkpoint.pt 2>/dev/null | head -1)"
fi
if [[ -z "${TOKENFLOW_CKPT}" || ! -e "${TOKENFLOW_CKPT}" ]]; then
    echo "Set TOKENFLOW_CKPT to a Token-Flow checkpoint (or place it under runs_token_flow/)." >&2
    exit 1
fi
BASELINE_CKPT="${BASELINE_CKPT:-${CHECKPOINT:-}}"

SUITES="libero_spatial libero_object libero_goal libero_10"
DATE_TAG="$(date +%Y_%m_%d)"
GPUS="${GPUS:-0,1,2,3}"
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
mkdir -p "${REPO_ROOT}/eval_parallel"

run_phase() {
    local model_tag="$1"
    local model_ckpt="$2"
    local out_prefix="$3"
    local i=0
    for suite in ${SUITES}; do
        local gpu="${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}"
        echo "[std] ${model_tag} ${suite} on GPU ${gpu}"
        JEPA_STANDARD_LIBERO=1 \
        OUT_DIR="${REPO_ROOT}/eval_parallel/${out_prefix}_${suite}_ol8" \
        GPUS="${gpu}" WORKERS_PER_GPU=1 OPEN_LOOP_STEPS=8 SAVE_ROLLOUTS=True \
        bash "${REPO_ROOT}/vla-scripts/libero_plus_parallel.sh" "${model_ckpt}" "${suite}" all 1 \
            > "${REPO_ROOT}/eval_parallel/std_${model_tag}_${suite}.log" 2>&1 &
        i=$((i + 1))
    done
    wait || true
    for suite in ${SUITES}; do
        if [ -d "${REPO_ROOT}/rollout/${suite}/${DATE_TAG}" ]; then
            mv "${REPO_ROOT}/rollout/${suite}/${DATE_TAG}" "${REPO_ROOT}/rollout/${suite}/${DATE_TAG}_${model_tag}" 2>/dev/null || true
        fi
    done
}

run_phase tokenflow "${TOKENFLOW_CKPT}" tokenflow_std
if [[ -n "${BASELINE_CKPT}" && -e "${BASELINE_CKPT}" ]]; then
    run_phase reference "${BASELINE_CKPT}" reference_std
else
    echo "[std] BASELINE_CKPT not set; only Token-Flow is evaluated."
fi

for suite in ${SUITES}; do
    for tag in tokenflow reference; do
        dd="${REPO_ROOT}/rollout/${suite}/${DATE_TAG}_${tag}"
        if [ -d "${dd}" ]; then
            python3 "${REPO_ROOT}/vla-scripts/make_rollout_gallery.py" --rollout_dir "${dd}" --output "${dd}/index.html" >/dev/null 2>&1 || true
        fi
    done
done

print_summary() {
    local label="$1"
    local prefix="$2"
    echo "=== ${label} ==="
    for suite in ${SUITES}; do
        python3 - "$suite" "$prefix" <<'PY' 2>/dev/null || true
import json, sys
suite, prefix = sys.argv[1], sys.argv[2]
d = json.load(open(f"eval_parallel/{prefix}_{suite}_ol8/merged_summary.json"))
print(suite, d["total_successes"], "/", d["total_episodes"], "=", round(d["success_rate"], 4))
PY
    done
}

print_summary "TOKENFLOW STANDARD LIBERO" tokenflow_std
print_summary "REFERENCE STANDARD LIBERO" reference_std
echo "STD_LIBERO_ALL_DONE"
