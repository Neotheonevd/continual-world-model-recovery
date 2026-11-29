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
