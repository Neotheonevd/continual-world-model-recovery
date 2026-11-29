# 持续学习后，控制器何时失去补救机会？

机器人学会控制换过的电机，再装回原电机时，却可能连原来会推的积木也推不好。我们想找到让机器人失去补救机会的那一步，看看能否在下次训练时保住它。论文从这个推块例子讲起，完整推导放在附录。

## ICML 2027 投稿进度

**`████░░`　4 / 6 项已验收**　　更新于 2026-11-30（北京时间）

研究问题、首版评测、机制与理论、通用方法四项已验收。方法在两项视觉任务、每项 80 个独立场景及五个种子上通过强回放对照。两任务等权的旧任务成功率提高 23.6 个百分点，95% 区间为 +17.1 至 +30.4。两项新任务成功率均提高约 18 个百分点。 [六项验收标准](PUBLICATION.md#投稿进度与验收标准) · [方法确认结果](LEWM-EXTERNAL-RESULTS.md#e23-五种子独立方法确认)

第 5 项正在 Continual World 外部基准实跑。Hammer → Push Wall 的两个训练种子均出现新任务学习加快和旧任务保留下降。第二种子的方向保护在独立终局保留了更多旧任务，同时有新任务代价。Faucet Close 的独立物理分支也支持方向标签。Faucet Close → Push Back 的四组短预算已完成，新任务各组几乎全零。延长预算的训练与 CW10 的首个全预算回放种子继续运行。 [外部检验进度](CW-EXTERNAL-RESULTS.md) · [投稿倒排计划](PUBLICATION.md#倒排计划)

## 最新论文

- [打开中文论文 PDF](paper/paper-zh.pdf) · [LaTeX 源码](paper/paper-zh.tex)
- [打开英文论文 PDF](paper/paper-en.pdf) · [LaTeX 源码](paper/paper-en.tex)

两版采用 ICML 2027 官方 LaTeX 模板，按相同结构报告理论、实验和局限。完整的阶段推导见[研究问题与理论](CLOSED-LOOP-QUESTION.md)，早期研究分支和文字存档见[研究手稿](DRAFT.md)。[编译方法](paper/README.md) · [ICML 2027 作者指南](https://icml.cc/Conferences/2027/AuthorInstructions)

第一次读可以先看摘要和图 1。图 1 用真实重放画面演示同一个目标，只替换前 25 步使用的模型，后半段的原控制器就可能再也补不回来。

[打开英文方法流程图 PDF](analysis/visual_method_paper.pdf) · [图注](analysis/method_replay/CAPTION.md) · [图像来源](analysis/method_replay/PROVENANCE.md)

## 当前证据

- **冻结测试已开始。** Benchmark v1 有 2,096 个独立场景，其中 896 个在锁定测试集。CartPole 和 Acrobot 首轮方法结果没有形成对强回放的稳定优势。PushT、Reacher 和基础 TwoRoom 通过验证集的视觉控制资格。 [数据与开跑状态](benchmark/README.md) · [阶段结果](BENCHMARK-UPDATE.md)
- **失去恢复机会可能早于失败。** 视觉 CartPole 中，普通更新后有 73 个初始可行的试次失败，其中 69 个在物理失败前至少两步就已失去全部成功后续。
- **考虑模型更新的方向有预测价值。** 独立物理边界复验中，完整更新的有害首动作翻转预测在固定候选库中 AUROC 为 0.990，允许更新后重新搜索时为 0.903。
- **视觉反馈的收益依赖动力学条件。** 在结构化动作变化下，两项任务已有五种子对强回放的增益。同样使用反馈时，继续更新共享层的增量仍取决于任务。在真正改动物体或关节质量的开发实验中，Reacher 新质量多完成 6/42 个目标，PushT 多完成 1/47 个。 [视觉独立结果](LEWM-EXTERNAL-RESULTS.md)
- **连续操控的补救时间可以测量。** 在共享更新后失败、更新前能完成的 25 个 Hammer 场景中，原策略在第 25 步接手能救回 23 个，第 150 步接手救回 0 个。在第二训练种子的 100 步期限，动作分叉比等预算的额外接管更能诊断失败。 [逐场景结果](CW-EXTERNAL-RESULTS.md#cw-w9-训练前能完成的目标还有多少可以救回) · [英文结果图](analysis/cw3_recovery_figure.pdf)
- **规划协议会显著改变结论。** PushT 的作者轨迹窗口上，冻结模型每 25 步重规划完成 69/96 个目标，每 5 步重规划完成 24/96 个。当前实验固定协议后再比较训练更新。
- **视觉 PushT 复现了闭环遗忘。** 八个独立种子中，微调在新任务上从 69/192 提升到 105/192，旧任务从 144/192 降到 31/192。配对接管把大部分损失定位到前 25 步。 [结果和方法对照](STANDARD-VISUAL-RESULTS.md)
- **第二次辨识增加了新环境的闭环成功。** 在共享前十步和相同规划预算的实验中，PushT 新域从 53/80 到 60/80，Reacher 从 49/79 到 65/79，旧域分别持平和多完成一个目标。两个结果来自结构化执行器漂移。 [实验矩阵](SCALE-PLAN.md) · [标准视觉实验](STANDARD-VISUAL-RESULTS.md)

![模型互换与首次失去可行后续](analysis/recovery_findings.png)

## 实验与复现

- [闭环与物理可行性实验](RECOVERY-RESULTS.md) · [无提示视觉实验](VISUAL-RESULTS.md) · [标准视觉模型](STANDARD-VISUAL-RESULTS.md)
- [持续更新后的闭环恢复 Benchmark 和算法](BENCHMARK-UPDATE.md) · [分组数据和配对差](analysis/recovery_suite.json)
- [Benchmark 指标与验收规则](BENCHMARK-PROTOCOL.md) · [首批场景数据](benchmark/README.md) · [场景清单](analysis/benchmark_manifest.json)
- [外部数据与基准的分阶段验证计划](benchmark/EXTERNAL-VALIDATION.md)
- [LeWorldModel 官方基线和视觉持续更新结果](LEWM-EXTERNAL-RESULTS.md)
- [11 月 29 日夜间报告](NIGHT-REPORT.md)
- [见证约束方法](WITNESS-METHOD.md) · [新颖性与投稿判断](PUBLICATION.md) · [文献地图](LITERATURE.md) · [当前研究状态](STATE.md) · [实验日志](LOG.md)
- [复现入口](REPRODUCE.md) · [存档完整性](analysis/record_check.json)

各实验存档包含预设协议、逐种子配置、源码快照和结果。精确枚举、模拟器成功见证、按有限候选搜索得到的结果均按各自的定义报告。第三方数据、模型权重和运行环境由复现说明中的来源获取。
