# Token-Flow JEPA-WAM

**去掉外接动作头：让 LLM 动作槽位直接完成 Flow-Matching 去噪。**

[English](README.md) · [技术报告](docs/tokenflow_report.html)

Token-Flow 是 [JEPA-WAM](https://github.com/SpriteWithoutIce/JEPA_WAM) 的一个变体：保留冻结的 V-JEPA 2.1 视觉编码器、Qwen2.5-0.5B + LoRA 语言主干、以及未来隐状态的视觉余弦对齐，但**移除 16 层 Flow-GR00T DiT 动作头**。动作槽位本身承担 flow-matching 去噪；同一次前向同时输出未来 V-JEPA 隐状态对齐与 20×7 动作。

## 核心特点

- **没有外接动作头**：不需要 DiT，也不需要独立的 cross-attention action expert。
- **LLM 槽位直接输出动作**：1 个 proprio/state 槽 + 20 个动作槽；带噪动作、flow 时间与槽位位置注入 Qwen。
- **动作块双向 self-attention**：用轻量 refiner 补上动作块内部的联合推理，弥补 Qwen 因果 mask 的限制。
- **一次前向、两个输出**：视觉 token 继续对齐未来 V-JEPA 特征；动作槽输出速度场。
- **KV-cache 推理**：视觉+文本 prefix 只 prefill 一次；每个 Euler step 只解码 21 个 slot token。

```
V-JEPA 2.1 ViT-L（冻结，384px）──► projector（冻结）──► 1152 visual tokens
                                                          │
文本指令 ──► tokenizer ──► text tokens ────────────────────┤
                                                          ▼
序列: [首token][visual 1152][text] [proprio 槽] [20 个带噪动作槽]
                                                          │
                                    Qwen2.5-0.5B + LoRA（因果注意力）
                                                          │
                 ┌────────────────────────────────────────┴──────────────────────────────┐
                 ▼                                                                       ▼
 visual tokens → 余弦头 → 未来 V-JEPA 隐状态                    动作槽 → 双向 self-attention
 （同一次前向）                                                  refiner → MLP → [20,7]
```

## 结果

所有评测统一使用 **open-loop 8**（执行 8 个预测动作后重新规划），任务集、seed、初始状态一致。"参考方案"为已发布 JEPA-WAM checkpoint 在相同协议下的结果。

| 测试 | 本方法（Token-Flow） | 参考方案（JEPA-WAM） |
|---|---:|---:|
| 标准 LIBERO，40 个原始任务 | **36/40 = 90.0%** | 38/40 = 95.0% |
| LIBERO-Plus spatial，2402 个扰动任务 | **1707/2402 = 71.07%** | 2020/2402 = 84.10% |
| 标准 LIBERO-90，90 任务（OOD） | 5/90 = 5.56% | 9/90 = 10.00% |

标准 LIBERO 分 suite：

| Suite | 本方法 | 参考方案 |
|---|---:|---:|
| libero_spatial | 10/10 = 100% | 10/10 = 100% |
| libero_object | 9/10 = 90% | 9/10 = 90% |
| libero_goal | 9/10 = 90% | 9/10 = 90% |
| libero_10 | 8/10 = 80% | 10/10 = 100% |

### 重要：训练预算说明

测试侧是受控的：同一任务集、每任务 1 trial、同 seed/初始状态、同 open-loop 8。但**训练侧不是等预算**：

| 项 | Token-Flow | 参考方案 |
|---|---|---|
| 训练数据源 | modified_libero_rlds 4 suites | 同 4 suites |
| 动作头样本量 | 20k steps × global 32 = **0.64M** | 40k × global 256 = **10.24M** |
| 初始化 | 预训练 VLM/LoRA + 新 Token-Flow 头 | 从 base VLM 训练 |
| 硬件 | 4×RTX 4090 | 8×H100 |

动作头的训练样本约为参考方案的 **1/16**。因此标准 LIBERO 的 5.0pp 差距和 LIBERO-Plus 的 13.0pp 差距应理解为**预算受限的可行性结果**，而不是受控的架构优劣结论。详细记录见 [docs/token_flow_results.md](docs/token_flow_results.md)。

## 方法

### 1. 槽位构造

对 20 步动作 chunk，在文本后追加 1 个 state 槽 + 20 个动作槽：

```
e_i     = W_a · a_t,i + MLP_time(sinusoidal(t)) + p_i + s
e_state = MLP_proprio(proprio)
a_t     = (1 - t) · ε + t · a,      ε ~ N(0, I),   t ~ Beta(1.5, 1.0)
```

`W_a: 7 → 896`，时间 MLP 为 `64 → 896`，`p_i` 是 20 个可学习槽位位置，`s` 是可学习 slot token。

### 2. Qwen + 动作块 self-attention

Qwen 的因果 mask 使第 i 个动作槽看不到后面的槽。Qwen 之后接 **1 层双向 TransformerEncoder**（8 heads、d=896、norm-first、无 dropout）对 `[state, 20 actions]` 做联合 refine，再由两层速度 MLP 输出每个动作槽的 7 维速度。

Token-Flow 头约 **12.16M** 可训练参数；LoRA 约 **17.6M**；V-JEPA、projector、Qwen 主体冻结。

### 3. 训练目标

```
L_action = mean((v̂ - v)²),              v = a - ε
L_visual = mean(1 - cos(pred_i, target_i))
L_total  = L_action + 0.5 · L_visual
```

`target_i` 是配对帧 `[t, t+31]` 经冻结 V-JEPA 得到的未来 token（双视角共 1152 个），detach 后作为目标；视觉余弦头与 JEPA-WAM 保持一致。

### 4. 推理

```
a ~ N(0, I)
prefix 只 prefill 一次，保留 KV cache
for step in 0..3:
    t = step / 4
    slots = embed(a, t, proprio)          # [1, 21, 896]
    out = Qwen(slots, past=copy(prefix_cache))
    v = velocity_head(refiner(out.slots))
    a = a + v / 4
return unnormalize(a)                     # [20, 7]
```

**KV cache 注意：** HuggingFace `DynamicCache` 会原地增长；4 个 Euler step 如果复用同一个 cache，会把上一步的动作槽位泄漏到下一步。实现对每个 step 使用 prefix-only cache 的独立副本；全量 vs 缓存最大差从 **0.46 降到 0.0078**（bf16 噪声级）。

## 快速开始

### 1. 环境

```bash
conda create -n token-flow python=3.10.16 -y
conda activate token-flow
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt --no-build-isolation
pip install -e .
```

训练路径使用 SDPA（`--vla.llm_use_flash_attention_2 False`），FlashAttention 可选。

### 2. 权重与数据

- **Qwen2.5-0.5B**：https://huggingface.co/Qwen/Qwen2.5-0.5B
- **V-JEPA 2.1 ViT-L（384px）**：https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt
- **JEPA-WAM base VLM + policy checkpoint**：https://huggingface.co/CokeAnd1ce/JEPA_WAM
- **LIBERO RLDS 训练数据**：https://huggingface.co/datasets/openvla/modified_libero_rlds
- **LIBERO-Plus**：https://github.com/sylvestf/LIBERO-plus 及其 `assets.zip`

base VLM 目录需保留 `prism-.../config.json` + `checkpoints/latest-checkpoint.pt` 结构；policy checkpoint 必须位于 `runs/.../checkpoints/*.pt`。

### 3. 环境变量

```bash
cp setup_env.example.sh setup_env.sh
# 修改路径
source setup_env.sh
```

需要：`LIBERO_DATA`、`LIBERO_PATH`、`QWEN_PATH`、`VJEPA_CKPT`、`BASE_VLM_RUN`、`CHECKPOINT`（用于热启动的已发布 policy checkpoint）、`PYTHON_BIN`。

### 4. 训练

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC=4 BATCH=8 STEPS=20000 \
DATA_MIX=libero_4_task_suites_no_noops \
INIT_CKPT="$CHECKPOINT" RUN_ID_NOTE=token-flow-full4 \
bash vla-scripts/token_flow_train.sh
```

发布配置：4×RTX 4090、batch 8/卡（global 32）、20k 步、从 JEPA-WAM VLM/LoRA 热启动；最终 loss 0.0849（action ≈0.07，visual cosine ≈0.024）。checkpoint 每 `SAVE_INTERVAL` 步写入 `runs_token_flow/<run_id>/checkpoints/`。

### 5. 评测

LIBERO-Plus（并行任务分片，可选保存视频）：

```bash
GPUS=0,1,2,3 WORKERS_PER_GPU=4 \
OPEN_LOOP_STEPS=8 SAVE_ROLLOUTS=True \
OUT_DIR=./eval_parallel/spatial_ol8 \
bash vla-scripts/libero_plus_parallel.sh \
  "$TOKENFLOW_CHECKPOINT" libero_spatial all 1
```

标准 LIBERO（原始 10-task suites）：

```bash
JEPA_STANDARD_LIBERO=1 \
GPUS=0 WORKERS_PER_GPU=1 OPEN_LOOP_STEPS=8 SAVE_ROLLOUTS=True \
OUT_DIR=./eval_parallel/std_spatial \
bash vla-scripts/libero_plus_parallel.sh \
  "$TOKENFLOW_CHECKPOINT" libero_spatial all 1
```

一次跑四个标准 suite：

```bash
TOKENFLOW_CKPT="$TOKENFLOW_CHECKPOINT" bash vla-scripts/std_libero_eval.sh
```

生成视频画廊：

```bash
python3 vla-scripts/make_rollout_gallery.py \
  --rollout_dir rollout/libero_spatial/<date> \
  --output rollout/libero_spatial/<date>/index.html
```

## 目录结构

```text
prismatic/
  models/token_flow_action_head.py   # Token-Flow 头 + 双向 refiner
  models/vlms/prismatic.py           # token-flow 前向、视觉余弦
  models/vlas/openvla.py             # KV-cache token-flow 推理
  models/load.py                     # action-mode / 热启动加载
  models/materialize.py              # backbone 工厂
  conf/vla.py                        # action_head_type、token-flow 参数
  training/train.py                  # 4 卡 FSDP 训练入口
  vla/datasets/...                   # RLDS 数据管线、mixtures、transforms
experiments/robot/libero/
  run_libero_eval.py                 # LIBERO / LIBERO-Plus 评测
  libero_utils.py                    # 环境、图像、rollout 视频
vla-scripts/
  token_flow_train.sh                # 4 卡训练启动
  libero_plus_parallel.sh            # 任务分片并行评测
  std_libero_eval.sh                 # 标准 LIBERO 四个 suite
  merge_eval_summaries.py            # 合并分片 summary
  make_rollout_gallery.py            # HTML 视频画廊
  token_flow_probe.py                # 合成前向/反传探针
  token_flow_check.py                # 集成检查
docs/
  token_flow_results.md              # 完整实验记录
  tokenflow_report.html              # 技术报告
```

## 工程说明

- **FSDP**：4 卡分片时，Token-Flow 头的辅助方法在 Qwen 前后被调用，不会触发子模块 pre-forward hook；将该头留在 root flat parameter 中，由 root FSDP 在整个前向期间统一解分片。
- **KV cache**：每个 Euler step 深拷贝 prefix-only cache，避免跨步污染。
- **标准 LIBERO 重建**：LIBERO-Plus 的 benchmark map 只含扰动任务；`JEPA_STANDARD_LIBERO=1` 从 base BDDL/init 重建原始 10-task suites，并修复 benchmark 中 init 路径与 `from_table_center` 过滤问题。
- **并行评测**：`task_id % num_shards` 分片、每 shard summary、合并指标、带 shard 标签的视频与 HTML 画廊。

## 局限

- 训练预算与参考方案不一致（0.64M vs 10.24M 动作头样本；4×4090 vs 8×H100）；结果是预算受限的可行性研究，不是受控架构对比。
- 标准 LIBERO 只有 40 个任务、单 seed；LIBERO-90 不在训练 mixture 内，且使用 LIBERO-10 归一化统计作为代理。
- LIBERO-Plus 结果使用 open-loop 8；open-loop 会显著影响绝对成功率，比较时必须固定同一设置。
- 本仓库不包含权重、数据集与 rollout 视频。

## 致谢

Token-Flow 基于 [JEPA-WAM](https://github.com/SpriteWithoutIce/JEPA_WAM)、[V-JEPA 2](https://github.com/facebookresearch/vjepa2)、[Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B)、[Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms)、[OpenVLA](https://github.com/openvla/openvla)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 与 [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus)。

## License

MIT，见 [LICENSE](LICENSE)。第三方模型、数据集与仿真器遵循其各自许可证。
