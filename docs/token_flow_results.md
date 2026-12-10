# Token-Flow JEPA-WAM 实验记录（2026-12-07）

## 1. 方法概要

- 保留原 VLM 主干（V-JEPA + projector + Qwen + 视觉余弦头），**去掉外接 DiT action expert**。
- 动作槽位直接作为 flow-matching 去噪器：每个槽位输入「带噪动作 + flow 时间 + 位置」，Qwen 前向后接 **动作块双向 self-attention refiner** 和轻量速度头，直接输出动作。
- 同一次前向保留未来 V-JEPA 隐状态余弦对齐；VLM/LoRA/projector/V-JEPA/余弦头从参考 checkpoint 热启动。
- 代码开关：`vla.action_head_type=token_flow`；默认 `flow_gr00t` 路径不变。

## 2. 数据与训练现状

| 阶段 | 数据 | 训练量 | 说明 |
|---|---|---|---|
| 已有 token-flow checkpoint | libero_10 partial（29/32 shard） | 6,000 steps | 服务器当时断网、spatial/object 缺失 |
| 对照方案 | 4 suites（spatial/object/goal/10） | 40,000 steps | 官方 release |
| 当前全量训练（进行中） | **完整 4 suites**（spatial 16 / object 32 / goal 16 / 10 32 shards） | 20,000 steps，4 GPU，batch 8/卡（global 32） | 从参考 VLM 热启动，token-flow 头重新训练 |

关键事实：**已有的 6k token-flow 没有在 spatial 上训练**，所以之前的 spatial 评测对动作头是零样本，不能和对照方案 75.73% 直接比较。

## 3. 已有结果

### 3.1 LIBERO-Plus spatial（基准标准）

| 模型 | 训练 | open-loop | 结果 |
|---|---|---|---|
| 对照方案 | 4 suites / 40k | 20 | **1819/2402 = 75.73%**（全量） |
| token-flow 6k | libero_10 partial | 20 | 0/331（零样本人头；评测中途停止） |
| token-flow 6k | libero_10 partial | **8** | **50/1577 ≈ 3.2%**（零样本；评测中途停止） |

OL8 vs OL20 是同一 checkpoint 的干净对照：更频繁重规划让抓取开始出现成功（0/331 → 50/1577），但绝对水平仍受「未在 spatial 训练」限制。

### 3.2 LIBERO-Plus libero_10 50-task 子集（Background Textures）

| 模型 | open-loop | 结果 |
|---|---|---|
| 对照方案 | 20 | **38/50 = 76.0%** |
| token-flow 6k | 20 | **12/50 = 24.0%** |

## 4. 已修复的工程问题

1. **Flow-matching KV cache**：4 个 Euler step 复用同一个 HF `DynamicCache` 会原地增长，后几步看到上一步动作槽位；改为每步使用 prefix-only cache 的独立副本。全量 vs 缓存最大差从 **0.46 → 0.0078**（bf16 噪声级）。
2. **4 卡 FSDP**：token-flow 头的辅助方法在 Qwen 前向后调用，无法触发子模块 pre-forward 解分片；将其从 FSDP 子模块 wrapping 中移出，由 root FSDP 在整个前向期间统一解分片。4 卡 batch 8/卡验证通过。
3. **并行评测**：任务分片（`JEPA_TASK_SHARD_INDEX/NUM_SHARDS`）、每 shard summary JSON、合并脚本、rollout 视频 `--shardXofY` 标签、HTML 画廊。4 卡 × 3 worker 可稳定运行（~10GB/卡）。

## 5. 进行中与下一步

- **正在训练**：4 suites、4 GPU、batch 8/卡、global 32、20k steps，checkpoint 每 1k 保存；从参考 VLM 热启动。
- 训练完成后：
  1. 在 LIBERO-Plus 的 `libero_spatial / object / goal / 10` 上用 **open-loop 8** 并行评测（保存 rollout 视频 + 画廊）；
  2. 用同一 open-loop 8 重跑对照方案，做 apples-to-apples 对比；
  3. 评估标准 LIBERO（若 LIBERO-Plus 包内可用）与 LIBERO-Plus 扰动类别。
- 若 20k 步未收敛，可继续从最新 checkpoint 续训；容量实验（refiner 1→4 层）可作为后续消融。

## 6. 命令

```bash
# 全量 4-suite 训练（已在 tmux jepa_wam-0 运行）
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 BATCH=8 STEPS=20000 \
DATA_MIX=libero_4_task_suites_no_noops INIT_CKPT="$CHECKPOINT" \
RUN_ID_NOTE=token-flow-full4 SAVE_INTERVAL=1000 \
bash vla-scripts/token_flow_train.sh

# 并行评测（示例：libero_10 all，open-loop 8，保存视频）
GPUS=0,1,2,3 WORKERS_PER_GPU=3 OPEN_LOOP_STEPS=8 SAVE_ROLLOUTS=True \
OUT_DIR=./eval_parallel/tokenflow_libero10_ol8 \
bash vla-scripts/libero_plus_parallel.sh "<tokenflow_checkpoint>" libero_10 all 1

# 视频画廊
python3 vla-scripts/make_rollout_gallery.py \
  --rollout_dir rollout/libero_10/<date> --output rollout/libero_10/<date>/index.html
```

## 7. 全量 4-suite 训练结果（2026-12-07）

训练：4 suites（spatial/object/goal/10），4 GPU FSDP，batch 8/卡（global 32），20,000 步，从参考 VLM 热启动；final loss 0.0849。

### LIBERO-Plus spatial（全量 2402，open-loop 8）

**1707/2402 = 71.07%**

| 类别 | token-flow (20k, OL8) | 对照方案 (40k, OL20) |
|---|---:|---:|
| Camera Viewpoints | 272/376 = 72.34% | 85.11% |
| Robot Initial States | 169/350 = 48.29% | 46.86% |
| Language Instructions | 186/390 = 47.69% | 53.59% |
| Light Conditions | 252/292 = 86.30% | 94.52% |
| Background Textures | 242/258 = 93.80% | 93.80% |
| Sensor Noise | 281/351 = 80.06% | 82.62% |
| Objects Layout | 305/385 = 79.22% | 82.60% |
| **Overall** | **1707/2402 = 71.07%** | **75.73%** |

### 标准 LIBERO-90（90 tasks，open-loop 8）

**5/90 = 5.56%**

说明：libero_90 不在训练 mixture（`libero_4_task_suites_no_noops`）内，且 checkpoint 没有 libero_90 的 norm stats，评测使用 libero_10 统计作为代理；对照方案需用相同设置在同样 90 任务上跑对照。

### 产物位置

- spatial 汇总：`eval_parallel/tokenflow_full4_spatial_ol8_20261207/merged_summary.json`
- libero_90 汇总：`eval_parallel/tokenflow_full4_libero90_ol8_b/merged_summary.json`
- spatial 视频/画廊：`rollout/libero_spatial/2026_12_07_tokenflow_full4/` + `index.html`
- libero_90 视频/画廊：`rollout/libero_90/2026_12_07_tokenflow_full4/` + `index.html`
- 全量 checkpoint：`runs_token_flow/...--token-flow-full4--20261207_061747/checkpoints/step-020000-epoch-02-loss=0.0849.pt`

### 标准 LIBERO-90 对比（open-loop 8）

| 模型 | 结果 |
|---|---:|
| token-flow full4 (20k) | 5/90 = 5.56% |
| 对照方案 | 9/90 = 10.00% |

两者都在训练 mixture 外（libero_90 不属于 libero_4_task_suites），且 norm stats 使用 libero_10 作为代理；对照方案约为 token-flow 的 2 倍。

## 8. 同 open-loop 的最终对比与可信度（2026-12-08）

对照方案也用 open-loop 8 在完全相同的 2402 个 spatial 任务上重跑：

| 类别 | token-flow full4 (20k, global 32) | 对照方案 (40k, global 256) | 差值 |
|---|---:|---:|---:|
| Camera Viewpoints | 272/376 = 72.34% | 341/376 = 90.69% | −18.35 |
| Robot Initial States | 169/350 = 48.29% | 226/350 = 64.57% | −16.28 |
| Language Instructions | 186/390 = 47.69% | 231/390 = 59.23% | −11.54 |
| Light Conditions | 252/292 = 86.30% | 282/292 = 96.58% | −10.28 |
| Background Textures | 242/258 = 93.80% | 253/258 = 98.06% | −4.26 |
| Sensor Noise | 281/351 = 80.06% | 336/351 = 95.73% | −15.67 |
| Objects Layout | 305/385 = 79.22% | 351/385 = 91.17% | −11.95 |
| **Overall** | **1707/2402 = 71.07%** | **2020/2402 = 84.10%** | **−13.03** |

（对照方案 OL20 时为 75.73%；OL8 对对照方案本身提升约 +8.4pp。）

### 训练/测试数据量

| 项 | token-flow full4 | 对照方案 |
|---|---|---|
| 训练数据源 | modified_libero_rlds 4 suites | 同左（4 suites） |
| 训练样本量 | 20k steps × global 32 = **0.64M** | 40k steps × global 256 = **10.24M** |
| 初始化 | 参考 VLM/LoRA 热启动 | 从 base VLM 训练 |
| 动作头样本量 | 0.64M（新 token-flow 头） | 10.24M（DiT 头） |
| 硬件 | 4×4090 | 8×H100 |
| 测试数据 | spatial 2402×1 trial（*同*） | spatial 2402×1 trial（*同*） |
| 测试 open-loop | 8 | 8（本次重跑） |

### 可信度结论

- **测试侧可比**：同一 suite、同一 2402 个任务、同一 seed/initial state、同一 open-loop 8；测试数据量完全一致，评测本身可信。
- **训练侧不可比**：token-flow 的样本量约为对照方案的 **1/16**，且初始化/动作头/硬件不同；13pp 差距很可能主要来自训练量，而不是架构优劣。
- 因此当前结果应表述为：**在约 1/16 训练样本、4×4090 条件下，token-flow 达到 71.07%（对照方案同 OL8 84.10%）**；不能据此断言架构等价或更差。
- 标准 LIBERO-90：token-flow 5/90 vs 对照方案 9/90（同 OL8、同 90 任务；两者都在训练 mixture 外，正常化用 libero_10 代理）。

### 若要得到可信的架构对比

1. 把 token-flow 训练到与对照方案相同的样本量（10.24M）；4×4090 上相当于 ~320k steps（global 32），约 3–4 天，或通过增大 global batch/梯度累积缩短；
2. 或用**相同预算**从 base VLM 训练一个对照方案（例如 20k×32），做预算对齐对比；
3. 或报告为“预算受限”的可行性结果，明确不宣称架构优势。

## 9. 标准 LIBERO（原始 10-task suites）结果（2026-12-08）

之前的 71.07% 是 **LIBERO-Plus spatial（扰动 benchmark，2402 任务）**；标准 LIBERO 是原始 10-task suites（各 10 任务，共 40 任务），从 LIBERO-plus checkout 的基础 BDDL/init 文件重建，OL8、保存视频。

| Suite | token-flow full4 (20k) | 对照方案 |
|---|---:|---:|
| libero_spatial | 10/10 = 100% | 10/10 = 100% |
| libero_object | 9/10 = 90% | 9/10 = 90% |
| libero_goal | 9/10 = 90% | 9/10 = 90% |
| libero_10 | 8/10 = 80% | 10/10 = 100% |
| **标准 LIBERO 合计** | **36/40 = 90.0%** | **38/40 = 95.0%** |

对比汇总：

| 测试 | token-flow full4 (0.64M 样本) | 对照方案 (10.24M 样本) | 差 |
|---|---:|---:|---:|
| 标准 LIBERO（40 原始任务） | **90.0%** (36/40) | **95.0%** (38/40) | −5.0pp |
| LIBERO-Plus spatial（2402 扰动任务） | **71.07%** (1707/2402) | **84.10%** (2020/2402) | −13.03pp |
| 标准 LIBERO-90（90 任务，训练 mixture 外） | 5.56% (5/90) | 10.00% (9/90) | −4.44pp |

- **测试数据量一致**：每个 benchmark 两边使用完全相同的任务集/初始状态/seed/OL8。
- **训练数据量不一致**：token-flow 0.64M 样本（20k×32，且从参考 VLM 热启动），对照方案 10.24M 样本（40k×256，从 base VLM 训练）。
- 标准 LIBERO 是 in-distribution（4 suite 训练任务覆盖），差距只有 5pp；扰动 benchmark 差距 13pp，说明 token-flow 对分布偏移（camera/light/language）的鲁棒性更弱。
- 这仍不是等训练预算的受控对比；标准 LIBERO 的 90% 是在约 1/16 动作头样本下取得的结果。

### 标准 LIBERO 视频/画廊

- token-flow：`rollout/<suite>/2026_12_08_tokenflow/index.html`
- 对照方案：`rollout/<suite>/2026_12_08_baseline/index.html`
- 汇总：`eval_parallel/tokenflow_full4_std_<suite>_ol8/merged_summary.json`、`eval_parallel/baseline_std_<suite>_ol8/merged_summary.json`
