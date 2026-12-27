# 复现实验

最新五任务训练、关键决策记忆、冻结模型复验及离线演示见 [研究交接](CRITICAL-MEMORY-HANDOFF.md) 和 [R3/R4 命令](CRITICAL-R3-R4-RESULTS.md#8-复现)。从仓库根目录执行以下命令可直接使用现有模型和记录。

~~~bash
python src/summarize_critical_continual.py --out reproduced-r34.json
python src/summarize_critical_memory.py --out reproduced-r5.json
python src/critical_live_demo.py runs/C12-R4-signed/cartpole-757 --method balanced_signed --scene-seed 100013 --trials 32
~~~

CartPole 第二轮自适应搜索、后续分支和实际控制匹配见 [C12-R2 完整实验结果及命令](CARTPOLE-SEARCH-RESULTS.md#7-复现)。

CartPole 临界间隔与闭环遗忘实验（C12 第一个训练分支）可从 [实验报告](CARTPOLE-CRITICAL-RESULTS.md) 查阅算法、结果及逐项复现命令。实验入口为 `src/cartpole_critical.py`，12 步物理边界复核入口为 `src/cartpole_critical_frontier.py`。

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

## 预训练视觉模型与真实轨迹

实验环境为 Linux、PyTorch 2.8.0+cu128、MuJoCo 3.3.7、dm-control 1.0.34、Stable-Worldmodel 0.1.1、Transformers 4.57.1、Pymunk 7.2.0 和 pygame 2.6.1。用 `MUJOCO_GL=egl` 渲染 Reacher，用 `SDL_VIDEODRIVER=dummy` 渲染 PushT。从 LeWM 公开仓库把 `jepa.py` 和 `module.py` 放在 `bench/lewm/official/`，从对应的官方检查点文件夹取得 `config.json` 和 `weights.pt`，分开放在 `bench/lewm/reacher/` 和 `bench/lewm/pusht/`。保留原始文件哈希与归档核对。 [作者实现](https://github.com/lucas-maes/le-wm) · [权重及数据列表](https://huggingface.co/collections/quentinll/lewm)

本地数据处理使用 `pylance` 和 `pyarrow`。PushT 的单个分片名称与校验和见 [S02 协议](runs/S02-pusht-data/plan.md) 和逐种子配置。S03 与 S04 的训练、校准和回访目标按轨迹划分。以下命令在工作副本运行。

```bash
python src/pusht_lance_windows.py <PushT分片> bench/lewm/pusht/lance_windows
python src/pusht_lance_windows.py <PushT分片> bench/lewm/pusht/continual_eval --exclude-evaluation bench/lewm/pusht/lance_windows --seeds 1621 1627 1637 1657 1663 1667 1669 1693
python src/pusht_adaptation_windows.py <PushT分片> bench/lewm/pusht/continual_train
python src/pusht_data_bridge.py
python src/pusht_continual.py
python analysis/summarize_pusht.py
```

Reacher 的 S05 用公开轨迹转换中的四个分片。文件名分别以 `000010100000`、`011101010111`、`000011101001` 和 `100100000100` 开头，位于 `train.lance/data/` 下。片名与实际校验值的完整记录来自数据导出文件及每次运行的输入哈希。解码出的关节角和速度用来恢复模拟器场景，世界模型从 RGB 和动作做预测。 [Reacher Lance 转换](https://huggingface.co/datasets/fracapuano/lewm-reacher) · [作者原始压缩包](https://huggingface.co/datasets/quentinll/lewm-reacher)

```bash
python src/reacher_lance_windows.py bench/lewm/reacher --shards <四个Reacher分片>
python src/visual_recovery_pipeline.py --task reacher --name S05-reacher-qualification --qualification
python src/visual_recovery_pipeline.py --task reacher --name S05-reacher-pipeline
```

PushT 的 S04 和 S05 逐种子目录记录测试轨迹抽样、序列预算、学习率和修正规则。数据处理阶段按协议用 `--exclude-evaluation` 排除已分配给早期组的整条轨迹。报告时采用各条件相同的起点、目标、规划随机数和真实执行步数。

## 恢复 Benchmark 与更新算法

TwoRoom 使用同系列作者权重，在 `bench/lewm/tworoom` 放置 `config.json` 和 `weights.pt`。S20b、S25 的物理资格验证无需权重。CartPole 的 Actor 对照只需 CPU 和同版本 Gymnasium。每次试验自动保存源码、种子和结果。用唯一的 `--name` 运行复现副本。复现表内现有版本时可直接从相应存档目录运行相应脚本。

```bash
python src/tworoom_certificate.py --name R18-timing
python src/recovery_preserving_update.py --name R19-update
python src/tworoom_recovery_suite.py --name R20-suite
python src/actor_recovery_update.py --name R21-actor
python src/actor_recovery_update.py --name R24-memory --seeds 2411 2417 2423 2437 2441 2447 2459 2467 --memory 16 --observation-noise .28 --allocation-test
python src/tworoom_recovery_suite.py --name R25-directed --seeds 2203 2207 2213 2221 --trials 24 --directed
python src/visual_recovery_memory.py --name R26-visual-memory
python analysis/summarize_recovery_suite.py
python analysis/check_records.py
```

S20b 和 S25 保存每个物理配置和期限的初始标签、实际可重复的布局、执行五步反事实分支后的证书、真实成功见证和未知标签。S24 的统计按训练种子配对重采样。公开数据与检查点入口见 [LeWorldModel TwoRoom](https://huggingface.co/collections/quentinll/lewm)，证书与评测约定见 [闭环恢复协议](BENCHMARK-UPDATE.md)。

原始轨迹核查先解包发布的归档，然后在含 h5py 和 hdf5plugin 的环境用 tworoom_official_windows.py 导出动作和对应图像。将导出的 NPZ 移到实验机的 bench/lewm/tworoom/official_windows，再运行 tworoom_official_benchmark.py。验证过程会逐步比较真实模拟状态与数据中的位置。 [作者发布数据](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2d) · [导出脚本](src/tworoom_official_windows.py) · [评测脚本](src/tworoom_official_benchmark.py)
## LeWorldModel 官方入口和视觉持续更新

E00b 使用发布仓库提交 `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`。Linux 环境是 Python 3.12、PyTorch 2.8.0+cu128、stable-worldmodel 0.1.1、stable-pretraining 0.1.7、Transformers 4.57.1、MuJoCo 3.3.7 和 dm-control 1.0.34。评测额外需要 Hydra、scikit-learn、h5py、imageio 和对应任务的原生环境依赖。源 checkpoint 与 `config.json` 放到 `bench/lewm/<task>`，官方发布仓库解包到 `bench/lewm/upstream/le-wm-8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`。数据源及软件配置记录在各次运行的 `config.json`。 [官方代码](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) · [结果](LEWM-EXTERNAL-RESULTS.md)

```bash
python src/prepare_lewm_official_eval.py --task pusht --output bench/lewm/official-lance
SDL_VIDEODRIVER=dummy python src/run_lewm_official.py --name E00-replication-pusht --task pusht --policy frozen --upstream bench/lewm/upstream/le-wm-8edfeb336732b5f3ce7b8b210d0ba370a09e2cac --data bench/lewm/official-lance --checkpoint bench/lewm/pusht/weights.pt
python src/lewm_visual_conditional_replay.py --name E01-replication-pusht-rotation --task pusht --profile rotation_35 --data benchmark/v1
python src/lewm_visual_conditional_replay.py --name E05-replication-pusht-rotation --task pusht --profile rotation_35 --late-correction --paired-proposals --weight .05 --data benchmark/v1
python analysis/summarize_lewm_visual.py runs/E01-replication-pusht-rotation runs/E05-replication-pusht-rotation
```

复跑 Reacher 时把任务以及 checkpoint 路径替换成 `reacher`，设置 `MUJOCO_GL=egl`。用 `--policy random` 跑随机对照。原始归档可由 `src/lewm_native_archive.py` 校验并提取，输出目录单独指定为 `bench/lewm/official-native`。独立留出数据可直接从 `benchmark/lewm-author-v1` 按清单读取。各轮完整命令优先以相应 `metadata.json` 为准。 [数据规格](benchmark/lewm-author-v1/README.md)

## 已访问状态分叉和本机精确标定

E12、E14 和 E15 使用公开全量数据的动作均值和尺度。可按已存的数值重建运行所需的 NPZ。重建文件与原缓存的容器哈希可能不同。实例权重、原生环境和 EGL 配置沿用上一节。复跑 Reacher 时替换任务和统计文件，E15 加 `--wait-blocks 3`。 [全量动作统计](analysis/lewm_action_scalers.json)

```bash
python -c "import json,numpy as np; from pathlib import Path; d=json.loads(Path('analysis/lewm_action_scalers.json').read_bytes()); np.savez('pusht-stats.npz', norm_mean=d['pusht']['official']['mean'], norm_std=d['pusht']['official']['scale'])"
python src/lewm_visited_timing.py --name R12-pusht --task pusht --data benchmark/v1 --published-action-stats pusht-stats.npz
python src/lewm_visited_replay.py --name R14-pusht --task pusht --data benchmark/v1 --published-action-stats pusht-stats.npz
python src/benchmark_v1_witness_budget.py --name R13-witness-budget --data benchmark/v1
```

E13 可在本机 CPU 运行，实测使用 Windows、Python 3.12.10、Gymnasium 1.1.1、MuJoCo 3.3.7、NumPy 2.5.3 与 PyTorch 2.14.0 CPU。它只加载 v1 验证集。 [本机记录](runs/E13-local-witness-budget)

## 独立机制与方法确认

机制复验使用冻结测试集按固定随机数抽出的 48 个场景。共享动力学方法使用互斥的 80 个场景。各任务的回放对照由共同开发种子选定。确认前记录代码、数据、配置及评测预算的指纹。切换任务时同时替换动作统计文件与回放对照。复现需沿用相同作者权重与上一节的环境变量。 [分区与资源冻结](analysis/lewm_feedback_confirmation_selection.json)

```bash
python src/lewm_visited_timing.py --name R18-pusht --task pusht --data benchmark/v1 --published-action-stats pusht-stats.npz --mechanism-holdout --paired-repeats 6 --seeds 5101 --wait-blocks 3
python src/lewm_feedback_conditioned_update.py --name R23-pusht --task pusht --data benchmark/v1 --published-action-stats pusht-stats.npz --method-holdout --match-context-cost --parallel 16 --seeds 6113 6121 6133 6143 6151 --arms slow_er frozen_context adapted_context
python src/lewm_feedback_conditioned_update.py --name R23-reacher --task reacher --data benchmark/v1 --published-action-stats reacher-stats.npz --method-holdout --match-context-cost --parallel 16 --seeds 6113 6121 6133 6143 6151 --arms er frozen_context adapted_context
python analysis/summarize_lewm_feedback_update.py runs/R23-pusht runs/R23-reacher --prespecification analysis/lewm_feedback_confirmation_selection.json
```
