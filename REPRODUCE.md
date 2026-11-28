# 复现实验

每个运行目录包含预登记方案、有效配置、原始结果、记录的环境以及执行时的 Python 源码。analysis/check_records.py 读取元数据并与运行根目录中的源码检查 SHA-256。主实验使用 Python 3.12、PyTorch 2.8.0+cu128、NumPy 2.3.2，两种标准物理任务还需 Gymnasium 1.2.3、MuJoCo 3.3.7 和 imageio 2.37.0。所有数据由模拟产生，种子写入配置。输出应放在未含相同实验 ID 的项目副本中。

按存档版本复现，在含 runs/、configs/ 和 analysis/ 的项目目录执行。支持 --runs 的脚本可以重定向输出。持续训练和部分后续脚本使用固定 ID，应在项目新副本运行。

```bash
python analysis/check_records.py
python runs/B01-baselines/source.py --config configs/baselines.json --runs reproduced --device cuda
python runs/C01-propagation/source.py --runs reproduced --device cuda
python runs/C03-adaptation/adaptation.py --runs reproduced --device cuda
python runs/C04-reacher/reacher.py --runs reproduced --device cuda
python runs/C05-planner-support/planner_support.py --runs reproduced --device cuda
python runs/C06-search-trace-synthetic/search_trace.py --runs reproduced --device cuda
```

精确复现 C01 前，把归档的 simulator.py 同目录另存为 run.py，保留原文件供散列检查。B01 存档预案含一个形容词笔误，当前同名方案已勘正，指标与数值配置保持不变。C04 启动前有环境失败记录，正式结果均在完成原版物理步进核查之后。

使用 src/ 中的相应入口派生新实验。最新迭代在 Gram 空间求解半空间约束。运行 python analysis/check_projection.py 检查与存档实现的数值一致性。

```bash
python analysis/summarize.py baselines runs/B01-baselines --output analysis/baselines.json
python analysis/summarize.py propagation runs/C01-propagation --output analysis/propagation.json
python analysis/summarize.py protection runs/C03-adaptation --output analysis/adaptation.json
python analysis/summarize.py protection runs/C04-reacher --output analysis/reacher.json
python analysis/figures.py
```

闭环图在本地用 Python 和 Matplotlib 渲染。图中的区间是配对种子效应的百分位自助区间。C06 的合成与 Reacher 批次共享部分种子，按环境分别报告。

剩余关键复现入口如下。旧的 C07 宽度 256 批次按实验日志中断。正式汇总使用独立的 Gram 重跑，四个重叠配置数值一致。MuJoCo 和 Gymnasium 可从普通 Python 环境导入时，无需额外 PYTHONPATH。远端使用项目目录内的 env_local 依赖。

    python runs/C10-balance/balance.py --runs reproduced --device cuda
    python runs/C12-cartpole/cartpole.py --runs reproduced --device cuda
    python runs/C07-continual-256-gram/continual.py --width 256 --variant gram
    python runs/C13-continual-viability/continual_viability.py --device cuda
    python runs/C14-false-terminal/false_terminal.py
    python runs/C15-adaptive-H6/adaptive_horizon.py --device cuda
    python analysis/compare_horizons.py
    python analysis/failure_figure.py
    python analysis/terminal_plot.py

后四个固定 ID 的运行命令在项目副本执行。用于轨迹插图的具体历史起点、动作和角度数组在 exports/illustration/terminal_example.json，按 analysis/select_failure_example.py 可重新筛选。图中的红线是继续数值积分会返回边界内的轨迹，按实际环境停止规则它在首次越界时已经失败。

## 视觉与隐藏动力学

将原项目各个 `runs/<实验名>` 下的存档源码复制到工作副本的 `reference/<实验名>`，从含 `configs/` 的工作副本根目录运行。示例的输出写入副本的 `runs/`，不与归档冲突。也可直接复用原始 `runs/V00-visual-pilot/eye.pt`，SHA-256 为 `a0e763a4d24d28d6acc2a3ab52cd5b3d90785d80b882ca79817534033a234a61`。

```bash
python reference/V00-visual-pilot/visual_pilot.py --device cuda
python reference/V02-visual-confirmation/visual_continual.py --profile confirm --id V02-visual-confirmation --eye runs/V00-visual-pilot/eye.pt
python reference/V06-visual-oracle/visual_continual.py --profile confirm --strategy oracle --id V06-visual-oracle --eye runs/V00-visual-pilot/eye.pt
python reference/V03-hidden-identification/visual_identification.py --eye runs/V00-visual-pilot/eye.pt
python reference/V05-visual-response/visual_response.py --eye runs/V00-visual-pilot/eye.pt
python reference/V07-visual-action-gap/visual_action_gap.py
python reference/V08-visual-ftl/visual_ftl.py --eye runs/V00-visual-pilot/eye.pt
python reference/V09-visual-probe-gap/visual_probe_gap.py
python reference/V10-visual-active-probe/visual_active_probe.py --eye runs/V00-visual-pilot/eye.pt
python reference/V11-visual-probe-noise/visual_active_probe.py --noise-study --eye runs/V00-visual-pilot/eye.pt
python reference/V12-visual-adapt-probe/visual_adapt_probe.py --eye runs/V00-visual-pilot/eye.pt
python analysis/summarize_visual.py --output analysis/visual.json
python analysis/visual_figure.py
```

V07、V09 等使用 CPU。V09 依赖 SciPy 1.16.3 的线性规划。原生视觉用 `MUJOCO_GL=egl` 和可导入的 `libEGL.so`。本机 `gl_local` 从 Ubuntu 发布包 libegl1_1.4.0-1_amd64.deb 隔离解包。原生检查点可从 V04 的 `eye.pt` 复用，原始校准指标和检查点均在首次训练完成时写入。 [校准记录](runs/V04-native-rgb/eye_metrics.json)

```bash
MUJOCO_GL=egl python reference/V04d-native-rgb/native_visual.py --id V04d-native-rgb --eye runs/V04-native-rgb/eye.pt --bounded-pilot
MUJOCO_GL=egl python reference/V13b-native-terminated/native_visual.py --id V13b-native-terminated --eye runs/V04-native-rgb/eye.pt --absorbing-pilot --seeds 1171 1181 1187
```

## 闭环接管与精确恢复审计

```bash
python reference/Q00-closed-loop-recovery/audit_recovery.py --eye runs/V00-visual-pilot/eye.pt
python reference/Q01-physical-reachability/audit_reachability.py --eye runs/V00-visual-pilot/eye.pt
python reference/Q02-state-recovery/audit_state.py
python reference/Q03-time-to-irreversibility/audit_irreversibility.py --eye runs/V00-visual-pilot/eye.pt
python reference/Q04-reachability-bounds/audit_bounds.py --eye runs/V00-visual-pilot/eye.pt
python analysis/summarize_recovery.py
python analysis/recovery_figure.py
```

每次 Q00、Q02 仿真验证逐轨迹的分段替换效应加总等于整次更新效应。Q01、Q03、Q04 先验证向量化数值动力学与 Gymnasium 的实际转移。Q03 额外逐轨迹验证在剩余时域内，失去真实可行后续以后不会重新出现。Q04 核查上下界覆盖每个精确标签。
