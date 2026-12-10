#!/usr/bin/env bash
# Copy to setup_env.sh and edit the paths for your machine.
export JEPA_WAM_ROOT="${JEPA_WAM_ROOT:-/path/to/JEPA_WAM}"
export LIBERO_DATA="${LIBERO_DATA:-/path/to/modified_libero_rlds}"
export LIBERO_PATH="${LIBERO_PATH:-/path/to/LIBERO-plus}"

export QWEN_PATH="${QWEN_PATH:-/path/to/Qwen2.5-0.5B}"
export VJEPA_CKPT="${VJEPA_CKPT:-/path/to/vjepa2_1_vitl_dist_vitG_384.pt}"
export BASE_VLM_RUN="${BASE_VLM_RUN:-/path/to/prism-qwen25-vjepa21-vitl-384px+0_5b+stage-finetune+x7}"
export CHECKPOINT="${CHECKPOINT:-/path/to/released-policy/checkpoints/step-040000-epoch-37-loss=0.0262.pt}"

export PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"

# Optional
# export CUDA_VISIBLE_DEVICES=0,1,2,3
# export MUJOCO_GL=egl
# export PYOPENGL_PLATFORM=egl
