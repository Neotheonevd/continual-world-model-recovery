# LeWorldModel 视觉复现与持续更新

## E00b 作者发布评测

在原作者 `8edfeb3` 的评测入口运行 PushT 和 Reacher。保留官方种子 42、50 个采样窗口、25 步目标偏移、50 步评测时限和 CEM 的 300 候选、30 轮、30 精英。冻结策略读取作者 checkpoint。停止录制视频，继续使用原始 reset、终止规则、图像处理和决策。使用 Python 3.12、stable-worldmodel 0.1.1、stable-pretraining 0.1.7 与 MuJoCo 3.3.7。首次运行缺少 `imageio`，补齐后复跑。四个初次错误和配置都保留。

| 任务 | 冻结 LeWorldModel | 随机策略 | 官方窗口中低于 v1 目标运动幅度门槛 |
| --- | ---: | ---: | ---: |
| PushT | 49/50 | 0/50 | 14/50 |
| Reacher | 43/50 | 5/50 | 6/50 |

从完整公开 Lance 版本采样，保留原始轨迹顺序、动作和状态列。用全部动作统计拟合作者 scaler，按原规则选 50 个窗口。每个窗口物化 26 帧，官方入口逐条核对访问范围与样本顺序。该批像素有 Lance 的 JPEG 转码。作者原始归档另行校验和复跑。PushT 低幅度按物块平移小于 18 且角度差小于 π/7 判定，Reacher 按关节角移动范数小于 .35 判定。两个统计均用于解释训练扩展的数据覆盖。

[官方代码与配置](https://github.com/lucas-maes/le-wm/tree/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac) · [PushT 冻结](runs/E00b-pusht-frozen-lance) · [PushT 随机](runs/E00b-pusht-random-lance) · [Reacher 冻结](runs/E00b-reacher-frozen-lance) · [Reacher 随机](runs/E00b-reacher-random-lance) · [运行计划](configs/lewm_official_baseline.md)

## E01 持续更新开发实验

冻结版 v1 的视觉训练与验证从相同公开轨迹来源分层选取非平凡目标。比较原名义环境保留，与旋转 35°、增益 0.75、延迟 2 步下的新学习。六类方法共享数据、动作序列和 CEM 资源。时刻监督只重新分配有真实成功续接的候选组内概率。对照终局蒸馏和组内时刻蒸馏使用相同候选和前向数。

[对照与通过条件](configs/lewm_visual_conditional_replay.md)

PushT 旋转 35° 的两个种子显示直接加损失未通过门槛。按旧任务／新任务报告，冻结 46／15、微调 15／53、ER 34／31、MIR 41／40、终局蒸馏 24／21、时刻蒸馏 24／13。各格分母均为 96 次执行，同一 48 个场景在两个训练种子下配对执行。40/48 个训练锚点存在不同时间的成功续接，且蒸馏在训练分支上更常选中有见证的候选。训练分支的选择改善没有迁移到验证闭环。组内时刻蒸馏相对 MIR 的旧／新成功差为 −17.7／−28.1 个百分点，按种子和场景重采样的开发区间分别约为 [−33.3, −2.1]、[−42.7, −12.5]。两种子不足以确定跨场景及训练配置的稳定效应。 [PushT 旋转全部原始记录](runs/E01-pusht-rotation_35)

Reacher 旋转时，ER 达到 34／40，MIR 33／35，时刻版 28／25。降增益下，PushT 的 MIR 为 58／75，时刻版为 24／24。Reacher 的 ER 为 62／51，MIR 为 59／49，时刻版为 27／22。保留 ER 作为独立外部实验对照。 [Reacher 旋转](runs/E01-reacher-rotation_35) · [PushT 降增益](runs/E01-pusht-gain_075) · [Reacher 降增益](runs/E01-reacher-gain_075)

执行器延迟 2 步时，PushT 的 MIR 为 52／49，时刻版为 25／27。Reacher 的 MIR 为 61／48，时刻版为 26／30。至此 E01 的两项任务、三类扰动、两个训练种子全部完成。 [PushT 延迟](runs/E01-pusht-delay_2) · [Reacher 延迟](runs/E01-reacher-delay_2)

## 后续方法检验与外部留出集

E03 将训练标注的候选执行长度设为部署的 25 步。先共享 MIR 更新，再只对首选候选丢失或推迟成功见证的位置加低权重修正。E02 在相同初始动作和 CEM 预算下，把过去两次真实观察和动作传入作者已有预测器。比较相同观测条件下的 MIR 和时刻方法，并用单帧条件检验观测历史自身带来的效果。 [晚段修正计划](configs/lewm_visual_late_correction.md) · [闭环反馈计划](configs/lewm_visual_feedback_history.md)

E03 首个 PushT 种子中，仅 2/24 个锚点触发修正。标注耗时约 22 秒，E01 同种子标注约 110 秒，执行长度变化使两者覆盖和用途不同。两个 PushT 种子合计，晚段时刻修正旧／新成功 30／27，对照继续 MIR 为 34／33，终局修正为 31／28，分母各 96。E05 将直接获取冻结与更新模型真正生成的 CEM 均值计划，并按触发锚点比例缩放损失，检验当前候选池是否漏掉决策变化。 [E03 两种子](runs/E03-pusht-rotation_35) · [E05 事前条件](configs/lewm_visual_paired_proposals.md)

E03 Reacher 两种子的继续 MIR 为 39／31，终局修正为 31／30，时刻修正为 32／38。时刻修正的新任务提高伴随旧任务下降。E02 在 PushT 控制器都能每 5 步重规划的情况下，MIR 单帧 67／76，反馈 67／77。时刻版分别 46／57、50／58。反馈历史帮助时刻版改善自身，但仍未追上同等信息的 MIR。E07 预先登记两种首次纠正时点的等预算检验，控制重规划次数之外的潜在解释。 [Reacher 晚段](runs/E03-reacher-rotation_35) · [PushT 反馈对照](runs/E02-pusht-rotation_35) · [同总预算时点计划](configs/lewm_visual_equal_budget_timing.md)

E04 的作者留出集已经冻结。PushT 47 个、Reacher 42 个，无 v1 切分或已记录历史 episode 重叠。在名义、旋转、降增益、延迟四个条件分别保留所有场景和成功见证标记。视为独立评测的模型结果要在开发选择确定后解读。 [留出集数据和见证](benchmark/lewm-author-v1/)

E05 使用实际均值计划后，PushT 触发 8/24、10/24 个锚点，Reacher 触发 16/24、11/24 个。PushT 上继续 MIR 34／33，终局 33／30，时刻 25／28。Reacher 分别 39／31、33／33、26／31。更忠实的候选与按比例缩放的损失仍未获得开发优势。按登记规则以 E05 的 4603 和 4619 两种子运行作者留出集的探索性检查，并加普通 ER 和不重启优化器的 MIR。 [PushT](runs/E05-pusht-rotation_35) · [Reacher](runs/E05-reacher-rotation_35) · [选择记录](analysis/lewm_holdout_selection.json)

E02 的 Reacher 第二种子没有在运行上限内写出指标。保留完成的 4201 种子，该种子中 MIR 的真实历史版本为 16／23，时刻版 27／11。单种子表现出了旧和新的明显取舍。 [运行记录](runs/E02-reacher-rotation_35)

## E04 独立作者场景与 E07 同预算纠正

E04 的 PushT 作者留出集完成两个种子。旧／新成功数中，继续 MIR 22／38、完整 MIR 20／43、ER 18／52、终局版 25／34、时刻版 20／33，分母各 94。作者留出集仍未支持时刻版的净收益。E04 的局部规划实现和 E00 作者入口数字有差距，E08 复用相同训练配置及冻结场景，在官方 CEM 上复验更新前后。 [PushT 留出结果](runs/E04-pusht-author-holdout) · [E08 事前条件](configs/lewm_official_continual_check.md)

E07 的 PushT 两个种子均执行相同的前五步。早纠正在第 5 步使用更新模型规划，晚纠正按冻结模型预先生成的命令执行到第 25 步。之后两边都按五步重规划。旋转条件下实际预测步总量相同，早／晚成功为 80／45，分母各 96。早成功晚失败 40 次，反向 5 次，同场景与训练种子分组的区间估计为 +19.8 至 +52.1 个百分点。名义条件早／晚为 64／66，区间跨零。证据说明在这个视觉控制配置下提前采用反馈大幅提高任务完成率。有限搜索和两个可运行控制器不足以判定晚时点的全动作不可达。 [PushT 原始时点结果](runs/E07-pusht-equal-budget-timing)
