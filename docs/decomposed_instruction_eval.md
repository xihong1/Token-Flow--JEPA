# 指令分解评测说明（LIBERO-Plus）

目标：评测时把一条长指令拆成多条短指令，按 1 → 2 → 3 … 的顺序喂给策略。
**模型、权重、训练、数据、LIBERO-Plus、成功判定、步数预算都不变。**

## 一、变更清单

- [x] 修改 `experiments/robot/libero/run_libero_eval.py`
  - 新增 `_subtasks_for()`：从计划表读取该指令的子任务，保留 LIBERO-Plus 扰动后缀
  - 新增 `_split_instruction()`：只负责剥离 `table N / light N / add N / view … initstate … [noise N] / levelN sampleM` 后缀
  - 新增开关 `JEPA_DECOMPOSE`（默认关闭，不设置时与原行为逐行一致）和 `JEPA_PLAN_PATH`
  - 日志记录每条 episode 的子任务计划与切换点
- [x] 新增 `experiments/instruction_plans/libero_spatial.json`（**模型逐条输出**，不是规则拆分）
  - 10 条基础空间指令 + 389 条 Language Instructions 改写，共 399 条
  - 覆盖 libero_spatial 全部 2402 个任务，0 回退
- [x] 更新本文档
- [ ] 未修改：`vla-scripts/libero_plus.sh`、模型代码、权重、数据集、LIBERO-Plus、环境变量脚本

## 二、拆解是怎么来的

1. 把 2402 个任务的指令按扰动后缀归一，得到 **10 条基础指令 + 389 条语言改写**。
2. 把这些指令**逐条交给当前模型（ds-flash）**，输出固定格式的两个步骤：
   - 第 1 步：拿起（pick/grasp/lift/retrieve…）+ 物体描述 + 来源位置
   - 第 2 步：放置（place/put/set/position/transfer…）+ 目标位置
3. 结果写入 `experiments/instruction_plans/libero_spatial.json`，键是原指令（去掉扰动后缀），值是两步子任务。
4. 运行时不再调用任何模型、不再按 `and` 做规则切分；只做一次 JSON 查表。

示例：

```json
{
  "pick up the black bowl between the plate and the ramekin and place it on the plate": [
    "pick up the black bowl between the plate and the ramekin",
    "place it on the plate"
  ],
  "could you put the black bowl on the plate for me its the one sitting between the plate and the ramekin": [
    "pick up the black bowl, the one sitting between the plate and the ramekin",
    "put it on the plate"
  ]
}
```

## 三、运行时行为

1. **后缀分离**：`pick up the black bowl … on the plate table 12` → 基础指令 + 后缀 `table 12`。
2. **查表**：用基础指令查计划，得到两步子任务；后缀原样接回**最后一步**，保持原来的文本形态。
3. **顺序执行**：episode 的步数预算平均分给两个子任务。
   例：`libero_spatial` 预算 220 步 → 第 0–109 步用子任务 1，第 110–219 步用子任务 2。
   指令只在 action chunk 生成时传入（每 `num_open_loop_steps = 8` 步一次），8 步 open-loop 逻辑不变。
4. **成功判定**：完全沿用原逻辑。环境 `done=True` 立即结束并记为成功；跑满预算仍未 `done` 记为失败。
5. **未命中计划**：原样使用整条指令（单步），不会崩溃，也不会回退到规则拆分。
6. **日志格式**：

```text
[decompose] pick up the black bowl between the plate and the ramekin and place it on the plate table 16 -> 2 subtasks
  1. pick up the black bowl between the plate and the ramekin
  2. place it on the plate table 16
[subtask 2/2] step 110: place it on the plate table 16
```

## 四、使用方法

默认行为不变（一个指令到底）：

```bash
CUDA_VISIBLE_DEVICES=1 bash vla-scripts/libero_plus.sh "$CHECKPOINT" libero_spatial all 1
```

启用模型拆解：

```bash
CUDA_VISIBLE_DEVICES=1 JEPA_DECOMPOSE=1 \
bash vla-scripts/libero_plus.sh "$CHECKPOINT" libero_spatial all 1
```

如需换成另一份计划表：

```bash
JEPA_DECOMPOSE=1 JEPA_PLAN_PATH=/path/to/plan.json \
CUDA_VISIBLE_DEVICES=1 bash vla-scripts/libero_plus.sh "$CHECKPOINT" libero_spatial all 1
```

冒烟测试（1 个任务、30 步，应在第 15 步看到切换日志）：

```bash
CUDA_VISIBLE_DEVICES=1 JEPA_DECOMPOSE=1 MAX_TASKS=1 MAX_EPISODE_STEPS=30 SAVE_ROLLOUTS=False \
bash vla-scripts/libero_plus.sh "$CHECKPOINT" libero_spatial all 1
```

## 五、对比与注意事项

- 启用后总步数、初始状态、随机种子、成功判定与 baseline 完全一致，`Overall` / 分类 / 难度统计可直接对比。
- 子任务切换是"按步数预算切"而非"确认做完再切"：LIBERO 没有子任务级成功信号，这是最简且不引入额外模型的方案。
  如果希望每个子任务都跑满原来的 220 步，只需把 `_run_episode()` 中的 `boundaries` 改为按 `episode_steps` 递增。
- 计划表是静态文件：修改 `libero_spatial.json` 后直接重跑即可生效，不需要重新生成。
- 回滚：不设置 `JEPA_DECOMPOSE` 即恢复原始行为，代码无需改动。
