# Token-Flow JEPA-WAM

**Removing the external action expert: LLM action slots as the flow-matching denoiser.**

[中文文档](README.zh-CN.md) · [Technical report](docs/tokenflow_report.html)

Token-Flow is a variant of [JEPA-WAM](https://github.com/SpriteWithoutIce/JEPA_WAM). It keeps the frozen V-JEPA 2.1 vision encoder, the Qwen2.5-0.5B + LoRA language backbone, and the future-latent visual cosine alignment, but **removes the 16-layer Flow-GR00T DiT action head**. Instead, the LLM action slots themselves perform flow-matching denoising, and a single forward pass outputs both the future V-JEPA hidden-state alignment and the 20×7 action chunk.

## Highlights

- **No external action head.** No DiT, no separate cross-attention action expert.
- **Direct action output from LLM slots.** 1 proprio/state slot + 20 action slots, with noisy actions, flow time, and slot positions injected into Qwen.
- **Bidirectional action-block self-attention.** A lightweight refiner restores joint reasoning inside the action chunk, which Qwen's causal mask cannot provide.
- **One forward, two outputs.** Visual tokens still align to future V-JEPA features; action slots output the velocity field.
- **KV-cache inference.** The visual+text prefix is prefilled once; each Euler step only decodes 21 slot tokens.

```
V-JEPA 2.1 ViT-L (frozen, 384px) ──► projector (frozen) ──► 1152 visual tokens
                                                             │
text instruction ──► tokenizer ──► text tokens ──────────────┤
                                                             ▼
sequence: [first token][visual 1152][text] [proprio slot] [20 noisy action slots]
                                                             │
                                       Qwen2.5-0.5B + LoRA (causal attention)
                                                             │
                 ┌───────────────────────────────────────────┴──────────────────────────────┐
                 ▼                                                                         ▼
 visual tokens → cosine head → future V-JEPA hidden states          action slots → bidirectional
 (same forward)                                                     self-attention refiner → MLP → [20,7]
```

## Results

All evaluations use **open-loop 8** (execute 8 predicted actions, then re-plan), the same task sets, seeds, and initial states. "Reference" is the released JEPA-WAM checkpoint evaluated under the same protocol.

| Benchmark | Ours (Token-Flow) | Reference (JEPA-WAM) |
|---|---:|---:|
| Standard LIBERO, 40 original tasks | **36/40 = 90.0%** | 38/40 = 95.0% |
| LIBERO-Plus spatial, 2402 perturbation tasks | **1707/2402 = 71.07%** | 2020/2402 = 84.10% |
| Standard LIBERO-90, 90 tasks (OOD) | 5/90 = 5.56% | 9/90 = 10.00% |

Per-suite standard LIBERO:

| Suite | Ours | Reference |
|---|---:|---:|
| libero_spatial | 10/10 = 100% | 10/10 = 100% |
| libero_object | 9/10 = 90% | 9/10 = 90% |
| libero_goal | 9/10 = 90% | 9/10 = 90% |
| libero_10 | 8/10 = 80% | 10/10 = 100% |

### Important: training budget

The test side is controlled: identical tasks, one trial per task, identical seeds/initial states, and the same open-loop 8. The **training side is not budget-matched**:

| Item | Token-Flow | Reference |
|---|---|---|
| Training data source | modified_libero_rlds, 4 suites | same 4 suites |
| Action-head samples | 20k steps × global 32 = **0.64M** | 40k × global 256 = **10.24M** |
| Initialization | pretrained VLM/LoRA; new Token-Flow head | trained from the base VLM |
| Hardware | 4×RTX 4090 | 8×H100 |

The action head sees about **1/16** of the reference's samples. The 5.0 pp gap on standard LIBERO and the 13.0 pp gap on LIBERO-Plus should therefore be read as a **budget-limited feasibility result**, not as a controlled architecture comparison. See [docs/token_flow_results.md](docs/token_flow_results.md) for details.

## Method

### 1. Slot construction

For a 20-step action chunk, one state slot and 20 action slots are appended after the text:

```
e_i     = W_a · a_t,i + MLP_time(sinusoidal(t)) + p_i + s
e_state = MLP_proprio(proprio)
a_t     = (1 - t) · ε + t · a,      ε ~ N(0, I),   t ~ Beta(1.5, 1.0)
```

`W_a: 7 → 896`, the time MLP is `64 → 896`, `p_i` is a learned slot position, and `s` is a learned slot token. The state slot is followed by the 20 action slots.

### 2. Qwen + action-block self-attention

Qwen's causal mask prevents an action slot from seeing later slots. After Qwen, a **1-layer bidirectional TransformerEncoder** (8 heads, d=896, norm-first, no dropout) refines `[state, 20 actions]`. A two-layer velocity MLP then maps each of the 20 action slots to a 7-D velocity.

The Token-Flow head has about **12.16M** trainable parameters; LoRA adds about **17.6M**. V-JEPA, the projector, and the Qwen base stay frozen.

### 3. Training objective

```
L_action = mean((v̂ - v)²),              v = a - ε
L_visual = mean(1 - cos(pred_i, target_i))
L_total  = L_action + 0.5 · L_visual
```

`target_i` are the detached future V-JEPA tokens from the paired frame `[t, t+31]`, flattened over both views (1152 tokens). The visual cosine head is unchanged from JEPA-WAM.

### 4. Inference

```
a ~ N(0, I)
prefill prefix once, keep KV cache
for step in 0..3:
    t = step / 4
    slots = embed(a, t, proprio)          # [1, 21, 896]
    out = Qwen(slots, past=copy(prefix_cache))
    v = velocity_head(refiner(out.slots))
    a = a + v / 4
return unnormalize(a)                     # [20, 7]
```

**KV-cache caveat:** HuggingFace `DynamicCache` grows in place. Reusing the same cache across Euler steps leaks the previous step's action slots into the next step. The implementation deep-copies the prefix-only cache for each step. Full-forward vs cached forward max difference drops from **0.46 to 0.0078** (bf16 noise level).

## Getting started

### 1. Environment

```bash
conda create -n token-flow python=3.10.16 -y
conda activate token-flow
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt --no-build-isolation
pip install -e .
```

This project's training path uses SDPA (`--vla.llm_use_flash_attention_2 False`); FlashAttention is optional. The released environment was tested with PyTorch 2.2.0 / CUDA 12.1.

### 2. Assets and data

- **Qwen2.5-0.5B:** https://huggingface.co/Qwen/Qwen2.5-0.5B
- **V-JEPA 2.1 ViT-L (384px):** https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt
- **JEPA-WAM base VLM and policy checkpoint:** https://huggingface.co/CokeAnd1ce/JEPA_WAM
- **LIBERO RLDS training data:** https://huggingface.co/datasets/openvla/modified_libero_rlds
- **LIBERO-Plus:** https://github.com/sylvestf/LIBERO-plus and its `assets.zip`

The base VLM directory must keep the structure `prism-.../config.json` + `checkpoints/latest-checkpoint.pt`. The policy checkpoint must be a `runs/.../checkpoints/*.pt` file.

### 3. Environment variables

Create `setup_env.sh` from the template:

```bash
cp setup_env.example.sh setup_env.sh
# edit the paths
source setup_env.sh
```

Required variables: `LIBERO_DATA`, `LIBERO_PATH`, `QWEN_PATH`, `VJEPA_CKPT`, `BASE_VLM_RUN`, `CHECKPOINT` (released policy checkpoint used for warm start), and `PYTHON_BIN`.

### 4. Train

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC=4 BATCH=8 STEPS=20000 \
DATA_MIX=libero_4_task_suites_no_noops \
INIT_CKPT="$CHECKPOINT" RUN_ID_NOTE=token-flow-full4 \
bash vla-scripts/token_flow_train.sh
```

The released configuration used 4×RTX 4090, batch 8/GPU (global 32), 20k steps, and warm start from the JEPA-WAM VLM/LoRA. Final training loss was 0.0849 (action ≈0.07, visual cosine ≈0.024). Checkpoints are written to `runs_token_flow/<run_id>/checkpoints/` every `SAVE_INTERVAL` steps.

### 5. Evaluate

LIBERO-Plus (parallel task shards, optional rollout videos):

```bash
GPUS=0,1,2,3 WORKERS_PER_GPU=4 \
OPEN_LOOP_STEPS=8 SAVE_ROLLOUTS=True \
OUT_DIR=./eval_parallel/spatial_ol8 \
bash vla-scripts/libero_plus_parallel.sh \
  "$TOKENFLOW_CHECKPOINT" libero_spatial all 1
```

Standard LIBERO (original 10-task suites):

```bash
JEPA_STANDARD_LIBERO=1 \
GPUS=0 WORKERS_PER_GPU=1 OPEN_LOOP_STEPS=8 SAVE_ROLLOUTS=True \
OUT_DIR=./eval_parallel/std_spatial \
bash vla-scripts/libero_plus_parallel.sh \
  "$TOKENFLOW_CHECKPOINT" libero_spatial all 1
```

Run all four standard suites (spatial/object/goal/10) in one go:

```bash
TOKENFLOW_CKPT="$TOKENFLOW_CHECKPOINT" bash vla-scripts/std_libero_eval.sh
```

Build the HTML rollout gallery:

```bash
python3 vla-scripts/make_rollout_gallery.py \
  --rollout_dir rollout/libero_spatial/<date> \
  --output rollout/libero_spatial/<date>/index.html
```

## Repository layout

```text
prismatic/
  models/token_flow_action_head.py   # Token-Flow head + bidirectional refiner
  models/vlms/prismatic.py           # forward: token-flow branch, visual cosine
  models/vlas/openvla.py             # KV-cached token-flow inference
  models/load.py                     # action-mode / warm-start loading
  models/materialize.py              # backbone factories
  conf/vla.py                        # action_head_type, token-flow knobs
  training/train.py                  # 4-GPU FSDP training entry
  vla/datasets/...                   # RLDS pipeline, mixtures, transforms
experiments/robot/libero/
  run_libero_eval.py                 # LIBERO / LIBERO-Plus evaluator
  libero_utils.py                    # env, images, rollout videos
vla-scripts/
  token_flow_train.sh                # 4-GPU training launcher
  libero_plus_parallel.sh            # task-sharded parallel evaluation
  std_libero_eval.sh                 # standard LIBERO (4 suites)
  merge_eval_summaries.py            # merge per-shard summaries
  make_rollout_gallery.py            # HTML video gallery
  token_flow_probe.py                # synthetic forward/backward probe
  token_flow_check.py                # integration check
docs/
  token_flow_results.md              # full experiment log
  tokenflow_report.html              # technical report
```

## Engineering notes

- **FSDP:** under 4-GPU sharding, the Token-Flow head's helper methods are called between Qwen passes and do not trigger a child-module pre-forward hook. The head is intentionally left in the root flat parameter so root FSDP unshards it for the whole forward.
- **KV cache:** each Euler step deep-copies the prefix-only cache; see above.
- **Standard LIBERO reconstruction:** the LIBERO-Plus checkout's benchmark map only contains perturbation tasks. `JEPA_STANDARD_LIBERO=1` rebuilds the original 10-task suites from the base BDDL/init files; it also fixes the benchmark's commented-out init path and the `from_table_center` filter.
- **Parallel evaluation:** `task_id % num_shards` sharding, per-shard summary JSON, merged metrics, shard-tagged rollout videos, and HTML galleries.

## Limitations

- The training budget is not matched to the reference (0.64M vs 10.24M action-head samples; 4×4090 vs 8×H100). The results are a budget-limited feasibility study, not a controlled architecture comparison.
- Standard LIBERO uses 40 tasks and a single seed; LIBERO-90 is out of the training mixture and uses LIBERO-10 normalization statistics as a proxy.
- The reported LIBERO-Plus numbers use open-loop 8. Open-loop changes the absolute success rate substantially; always compare at the same open-loop setting.
- No weights, datasets, or rollout videos are included in this repository.

## Acknowledgements

Token-Flow builds on [JEPA-WAM](https://github.com/SpriteWithoutIce/JEPA_WAM), [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B), [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms), [OpenVLA](https://github.com/openvla/openvla), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus).

## License

MIT. See [LICENSE](LICENSE). Third-party models, datasets, and simulators remain subject to their own licenses.
