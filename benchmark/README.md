# 闭环恢复 Benchmark 数据

## 冻结版 v1

[正式文件与清单](v1/) 覆盖 CartPole、Acrobot、TwoRoom、PushT、Reacher。共有 2,096 个独立场景，其中训练 800、验证 400、锁定测试 896。共有 31 个任务与物理条件组合，每个有三个截止时间。同一场景的重复评测在统计时按原场景分组。用 `python analysis/freeze_benchmark_v1.py benchmark/v1` 从仓库根目录检查文件哈希和数据完整性。

- TwoRoom、PushT 和 Reacher 验证先走名义控制器资格检查。PushT 完成 42/48，Reacher 38/48，基础 TwoRoom 23/32，通过事先设定的门槛。TwoRoom 水平墙为 0/16，保留为几何压力对照。
- 视觉资料包括可在原环境真正执行的动作后续。PushT 和 Reacher 的源轨迹来自公开 LeWorldModel 发布，冻结的 v1 划分和物理变化由本项目定义。原作者评测和独立 Continual World 另有外部实验计划。

[数据字段与资格](SPEC.md) · [分阶段外部验证](EXTERNAL-VALIDATION.md) · [首次冻结方法结果](../BENCHMARK-UPDATE.md)

独立外部比较另有 47 个作者 PushT 采样场景和 42 个 Reacher 场景，已排除与 v1 和历史训练或评测的 episode 重叠。 [作者评测留出集](lewm-author-v1/)

Continual World 的外部接管数据覆盖 Hammer、Push Wall 和 Faucet Close。固定随机化场景、配对动作噪声、接管时刻和模拟器状态哈希，按 100 与 200 步期限保存首次成功时间。恢复见证来自实际执行的成功分支。Hammer 和 Faucet Close 新增了真正的任务切换前策略，Faucet Close 与 Push Back 另有每任务 128 个场景的策略终局对照。 [外部执行入口](../CW-EXTERNAL-RESULTS.md#复现入口) · [Hammer 接管](../analysis/cw3_before_after_takeover.json) · [Faucet Close 接管](../analysis/cw4_faucet_takeover.json) · [终局场景](../analysis/cw4_terminal_holdout.json)

报告连续任务时同时给出参考起点成功数、固定接管时刻的成功数和当前策略的首次完工时间。超过预算的分支留作未知。短预算新任务接近零时，参照原作者的同预算学习曲线解释任务资格。 [任务能力参考](../analysis/cw_official_archive_reference.json)

### 一条用什么步骤制成

1. **定起点和目标。** CartPole、Acrobot 在各自原生模拟器里抽取状态，覆盖动作还很多的普通位置和可行选择较少的边界位置。TwoRoom 生成两侧房间的起点、目标和门型。PushT、Reacher 从作者的公开轨迹按 episode 取样，每条 episode 取一个窗口，把第 25 步的状态和画面设为目标。先在原模拟器复放筛选，确保名义动力学下有一条已知成功后续。
2. **同一场景复测不同条件。** 保持起点和目标一致，改变相关动作增益、方向、延迟、质量或摩擦，再设三个时间预算。每条记录保留环境条件、成功阈值所需状态和动作序列，支持直接复跑。
3. **标出还来得及的情况。** CartPole 和 Acrobot 有离散动作、很短的时限，可以枚举全部剩余动作，精确知道哪些首动作仍有成功续接。视觉控制的连续动作先记录能真实执行的成功序列。搜索失败的场景标为未知，只有适用的物理上界才能证明不可达。闭环评测逐步查剩余动作还能否实现原目标，记录首次失去恢复机会和最终任务是否成功。
4. **先分数据再跑模型。** 按场景与公开源 episode 分开训练、验证和测试。历史已用 episode 排除出正式验证、测试。冻结脚本检查重叠、动作范围、物理复放见证及文件哈希。普通和压力场景按预定规则保留。

例如，PushT 测试集的作者 episode `13909` 从第 `3` 帧开始。名义环境的成功序列用 `23` 步，加入 `5` 步执行器延迟后，手里这条见证用 `28` 步。它证明了相同目标在 `35` 步内仍能完成，是否存在 `25` 步内完成的另一条序列仍是未知。摩擦档中，当前数据没有找到成功后续。 [该测试记录](v1/pusht/test.npz) · [公开轨迹抽样代码](../src/export_benchmark_official.py) · [原生构建代码](../src/build_benchmark_v1.py)

## 开发用资格数据

`qualification/` 有 100 个新增的原生视觉控制窗口。PushT 以两个分组共 40 条，Reacher 以三个分组共 60 条。每条来自不同源 episode，且与本研究此前用过的评测或训练 episode 不重叠。分组用于资格验证和开发。

每个 `.npz` 中，`episode` 和 `step` 定位源轨迹，`start` 与 `goal` 保存复放所需状态，`commands` 是真实采集的连续动作。`images` 的每一行按同一行 `sizes` 截取为原始目标 RGB 编码。`norm_mean`、`norm_std` 与 `norm_count` 来自各环境的原数据动作标定切分。文件内另有源分片 SHA-256，脚本使用 `numpy.load(..., allow_pickle=False)` 可直接读取。

数据来自以下标注为 MIT 的公开轨迹及转换。此项目保留来源和轨迹编号。 [GalilAI Group PushT](https://huggingface.co/datasets/galilai-group/lewm-pusht) · [LeWM Reacher 原始数据](https://huggingface.co/datasets/quentinll/lewm-reacher) · [Francesco Capuano 的 Lance 转换](https://huggingface.co/datasets/fracapuano/lewm-reacher)

先看 [评测协议](../BENCHMARK-PROTOCOL.md) 和 [场景与数据散列清单](../analysis/benchmark_manifest.json)。各组的真动作见证、随机控制结果与名义冻结模型结果在 [PushT 验收](../runs/S55-pusht-qualification) 和 [Reacher 验收](../runs/S55b-reacher-qualification)。原生控制器复跑时将相应文件放到 `bench/lewm/<task>/qualification_eval/`，调用 [资格验证入口](../src/visual_benchmark_qualification.py)。
