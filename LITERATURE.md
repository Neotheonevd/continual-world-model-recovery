# 文献地图

2026-12-19 的 C12-R2 补充快速查新核对了 [DCEM (ICML 2020)](https://proceedings.mlr.press/v119/amos20a.html)、[Sample-efficient CEM](https://arxiv.org/abs/2008.06389) 与 [Decision-Metric Alignment in Latent World Models](https://arxiv.org/abs/2608.18746) 的官方摘要和页面。相关工作已分别涉及对规划器求导、采样结构和 CEM 搜索中的排序间隔。本轮研究针对持续更新导致的离散规划搜索分支和任务级可恢复性；更完整的全文对照仍需进行。 [讨论与推导](CARTPOLE-SEARCH-THEORY.md#5-相关方法与查新范围)。

2026-11-29，核对原文摘要和方法。RMA 已从动作和状态历史推断潜在动力学，Adaptive World Models 已把变化条件作为额外的潜在变量。CAWM 用世界模型预测误差检测变化点，并清除过时回放以加快适应。这些工作分别对应本项目的历史条件化与变化检测对照。E20 的动作坐标条件化用于检查同一观测下的动作歧义。时点机制的证据来自固定搜索预算的配对干预及其独立复验。 [RMA](https://arxiv.org/abs/2107.04034) · [Adaptive World Models](https://openreview.net/pdf/29b7d46eda215371cdd94010d36ef41835076cda.pdf) · [CAWM](https://arxiv.org/abs/2609.18950)

核查日期 2026-11-28。范围为类脑选择性回放、固定预算的持续学习、世界模型数据选择，以及预测准确度与规划效用的关系。下表标注核实层次。除列出的可见代码入口外，提交和许可证未核实。本轮不对跨论文指标排序。

| ID | 论文与年份 | 核实层次与证据位置 | 结论、设置与局限 |
|---|---|---|---|
| L1 | [Prioritized memory access explains planning and hippocampal replay](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620/), 2018 | 原文方法，式 3–6。 [作者代码](https://github.com/marcelomattar/PrioritizedReplay) | 以增益乘未来访问需求度排序 Bellman 备份，支持空间导航中的回放解释。对象是动作价值更新。 |
| L2 | [Exploring replay](https://www.nature.com/articles/s41467-025-56731-y), 2025 | 原文方法可访问，式 6 前后 | 在信念 MDP 中，排序兼顾探索与利用。与持续更新神经动力学模型的场景不同。 |
| L3 | [Brain-inspired replay for continual learning](https://www.nature.com/articles/s41467-020-17866-2), 2020 | 原文结果节 | 类脑生成式回放结合内部表征等改动，在分类流中减轻遗忘。 |
| L4 | [Organizing memories for generalization in complementary learning systems](https://www.nature.com/articles/s41593-023-01382-9), 2023 | 出版方索引摘要与节选 | 快慢系统协作，根据关系结构来组织记忆以支持泛化。 |
| L5 | [Maximally Interfered Retrieval](https://arxiv.org/abs/1908.04742), 2019 v3 | arXiv 摘要，方法交叉核对 | 用新批次的虚拟步下旧样本损失增加排序记忆。主要竞争项，本文将其简化为相同候选组上的动力学 MSE 干扰。 |
| L6 | [Gradient based sample selection](https://proceedings.neurips.cc/paper_files/paper/2019/hash/e562cd9c0768d5464b64cf61da7fc6bb-Abstract.html), 2019 | 正式会议摘要 | 用梯度多样性控制写入缓冲区。与只改检索的目标不同。 |
| L7 | [Computationally Budgeted Continual Learning](https://openaccess.thecvf.com/content/CVPR2023/papers/Prabhu_Computationally_Budgeted_Continual_Learning_What_Does_Matter_CVPR_2023_paper.pdf), 2023 | 原文摘要和设置，文中有 [官方代码](https://github.com/drimpossible/BudgetCL) | 在其 ImageNet2K、Continual Google Landmarks 预算设置中，均匀回放很强。必须报告评分开销。 |
| L8 | [Prioritizing Samples in RL with Reducible Loss](https://proceedings.neurips.cc/paper_files/paper/2023/file/48726631f87322012c6be38e00c72a47-Paper-Conference.pdf), 2023 | 原文摘要与 [项目页](https://shivakanthsujit.github.io/reducible-loss/) | ReLo 依近期模型和目标模型损失估计可学习性，缓解高 TD 误差被随机噪声占用。 |
| L9 | [Coreset Selection via Reducible Loss](https://proceedings.iclr.cc/paper_files/paper/2025/hash/24a8d40f6656e542f3fd43bac678e71b-Abstract-Conference.html), 2025 | 正式会议摘要 | 减少含噪持续分类 coreset 中高损失且低收益的样本。已覆盖广义“可学的新奇度”。 |
| L10 | [SuRe](https://arxiv.org/abs/2511.22367), 2025 | arXiv 摘要 | 惊讶度优先的持续语言模型回放，排除“用惊讶分配回放”作为贡献。 |
| L11 | [Surprise as a Signal for Plasticity and Metacognition](https://arxiv.org/abs/2606.31495), 2026 | arXiv 摘要 | 高惊讶写入、离线巩固到慢线性读出。作者在冻结视觉特征的持续分类给出单种子结果。 |
| L12 | [SPHERE](https://arxiv.org/html/2609.33725v1), 2026 v1 | 原文方法节与摘要 | 用相关记忆的局部聚合和传输估计平滑损失干扰，覆盖噪声视觉类别流与语言学习。候选方法仍需在后续比较分组或平滑是否解释结果。 |
| L13 | [CARES](https://arxiv.org/abs/2610.32799), 2026 | arXiv 摘要 | 写入阶段的覆盖式选样，覆盖类不平衡与标签噪声。 |
| L14 | [ARROW](https://openreview.net/pdf?id=3FK2tFwNwK), TMLR 2026 | 原文 §3 与 [arXiv 摘要](https://arxiv.org/abs/2603.11395) | DreamerV3 用近期和分布匹配的长期缓冲区减轻持续控制遗忘。首轮可用近期/长期混合策略做简化比较。 |
| L15 | [Prioritized Model Experience Replay](https://proceedings.mlr.press/v306/tao26c.html), ICML 2026 | PMLR 摘要 | 针对模型训练数据来自历史行为、查询来自当前策略的分布错配。旧目标诊断保持与当前策略分布分开。 |
| L16 | [VaGraM](https://arxiv.org/abs/2204.01464), ICLR 2022 | arXiv 摘要与 [算法附录](https://openreview.net/references/pdf?id=rMMVM4T0Z5) | 按价值梯度修改模型损失，在干扰维度与小容量条件较强。首轮所有检索方法保持训练损失相同。 |
| L17 | [Value-Aware Loss Function](https://proceedings.mlr.press/v54/farahmand17a.html), 2017 | 正式论文摘要 | 形式化动力学误差中与价值函数相关的部分。 |
| L18 | [Value Equivalence](https://arxiv.org/abs/2011.03506), 2020 | arXiv 摘要 | 按规划所需 Bellman 作用定义等价模型，已有广义任务相关模型理论。 |
| L19 | [What Must a World Model Distinguish for Planning?](https://arxiv.org/abs/2609.33030), 2026 | 本地已有原文导读，§5–6 与附录 | 固定候选动作排序与自适应搜索的信息需求不同。首轮固定候选的证据不能外推到自适应搜索。 |
| L20 | [Measuring the Value of World-Model Updates](https://arxiv.org/html/2609.10954v1), 2026 | 已核查正文 §3–5 与附录 A | 在同一部署检查点对更新和保留当前参数配对，以闭环回报差衡量一次更新的效用。对照包含同频随机触发。该协议已覆盖模型更新的反事实效用。这里的新增检验需要给定训练更新之后，沿真实轨迹对动作和接管时刻做更细归因。 |
| L21 | [RIFAR](https://arxiv.org/abs/2610.03079), 2026 | arXiv 摘要 | 按遗忘与可靠度选择世界动作模型生成回放，测试机器人持续学习。与本文真实双分支轨迹及其动作排序变化互补。 |

首轮比较 ER、近期混合 ER、损失优先、动力学版 MIR；三者之外加入只看现有决策误差的对照，以拆开评分目标和虚拟步。直接比较 VaGraM 风格损失有助于判断是否一定要改检索。ARROW 与 SPHERE 的完整方法仍需核对代码和正式任务后方可作性能比较。

用户推荐 COLA 后补充核查的文献：

| ID | 来源 | 研究差异与核实层级 |
|---|---|---|
| L22 | [Global Credit Assignment via Dynamical Criticality](https://proceedings.mlr.press/v306/wang26be.html), ICML 2026 | 已读原文 §3 和附录 B 的两项假设、有限时 Lyapunov 估计、闭式递推的发散条件。原目标是 RNN 训练中的误差信用分配。公开 [代码入口](https://github.com/Criticality-Cognitive-Computation-Lab/COLA) 已打开。 |
| L23 | [Certified World Models](https://arxiv.org/abs/2606.13092), 2026 v3 | 已读摘要和定理概要。用物理模型切空间谱认证轨迹预测范围。未比较新学习步引起的旧决策翻转。 |
| L24 | [Input-Side Variance Suppression under Non-Normal Transient Amplification](https://arxiv.org/abs/2604.17744), 2026 v1 | 已读摘要。固定特征值变动特征向量的鉴别实验与本项目反例类似。作者研究的是执行输入方差与控制抖动。 |
| L25 | [AD-WM](https://arxiv.org/abs/2609.30264), 2026 | 一手 arXiv 摘要。固定候选排序可能与闭环表现不一致。研究通过正则改善动作可辨性，报告 CEM 精英后悔。 |
| L26 | [Does Your World Model Know Actions Have Consequences?](https://borowiecki.dev/pdf/2611.15048), 2026 | 作者原文节选。用动作扰动衡量模型对干预的响应。与这里改变模型参数但保持动作相同的鉴别互补。 |
| L27 | [Investigating Compounding Prediction Errors in Learned Dynamics Models](https://arxiv.org/abs/2203.09637), 2022 | arXiv 摘要。动力学对长期预测误差形态影响大，要求跨不同动力学机制验证。 |
| L28 | [Finite Time Lyapunov Exponent Analysis of Model Predictive Control and Reinforcement Learning](https://arxiv.org/abs/2304.03326), 2023 | arXiv 摘要。受控系统的流场结构与到达目标的输运成本相关。提供无方向放大基线。 |
| L29 | [pico-WAM](https://arxiv.org/abs/2611.01039), 2026 | 一手 arXiv 摘要。将反事实分支与搜索重启分开诊断，提示本项目固定候选结果需用独立闭环核对。 |
| L30 | [What Will My Model Forget?](https://proceedings.mlr.press/v235/jin24d.html), ICML 2024 | 正式摘要。已有语言模型更新后样本遗忘预测。这里的特定问题是把世界模型的更新方向、递归传播和动作间隔连接起来，并测量对闭环决策的影响。 |
| L31 | [Predicting the Susceptibility of Examples to Catastrophic Forgetting](https://proceedings.mlr.press/v267/hacohen25a.html), ICML 2025 | 正式摘要。用样本学习速度解释后续遗忘，研究缓冲组成。用可学习性或置信度补充简单旧决策基线。 |
| L32 | [Beyond Myopic Alignment](https://openaccess.thecvf.com/content/CVPR2026/html/Lai_Beyond_Myopic_Alignment_Lookahead_Optimization_for_Online_Class-Incremental_Learning_CVPR_2026_paper.html), CVPR 2026 | 正式摘要。在分类任务中用损失曲率做更新前瞻。世界模型两类时间尺度需分开，参数优化步和同一参数下的物理时间展开。 |
| L33 | [Orthogonal Gradient Descent](https://proceedings.mlr.press/v108/farajtabar20a.html), AISTATS 2020 | 正式摘要。投影更新以保护旧输出已属既有范式。C02 的差异在于允许对决策无影响的变化，只限制预测到可能跌破的轨迹间隔，并用相同求解器比较 MSE 约束。 |
| L34 | [Safe Continual Learning in Model Predictive Control With Prescribed Bounds on the Tracking Error](https://onlinelibrary.wiley.com/doi/10.1002/rnc.8001), 2025 | 正式期刊摘要。通过鲁棒 funnel MPC 保证误差限定下的在线学习。C10 的对象是模型参数更新后是否遗忘旧场景上的约束边界，未提供鲁棒保证。 |
| L35 | [A predictive safety filter for learning-based control](https://www.sciencedirect.com/science/article/pii/S0005109821001175), 2021 | 一手论文摘要。使用概率动力学过滤执行动作。本项目控制变量是学习步，比较同一规划器部署后是否减少失败。 |
| L36 | [Signal Temporal Logic Neural Predictive Control](https://mit-realm.github.io/stl_mpc/), 2021 | 作者项目页与 [论文](https://proceedings.mlr.press/v155/li21b/li21b.pdf)。对整条轨迹使用可微规范鲁棒性已有先例。C10 只将对该信号的方向变化作为持续训练护栏。 |
| L37 | [What Should World Models Forget?](https://arxiv.org/html/2610.03713v1), 2026 | 已读原文 §2–5。提出按不变量持续时间组织保留，区分遗忘与旧事实过时。本研究只保护会再次出现且仍然有效的旧环境。 |
| L38 | [STABLE](https://arxiv.org/html/2611.10655v1), 2026 | 已读 §2、§3 和 §5.2。将分类间隔侵蚀与参数漂移相连，并用原始–对偶训练控制参数球。原文覆盖广义“用间隔理解遗忘”。本研究差异是参数方向经物理预测传播后的整段绝对间隔，以及学新动力学后的真实闭环失败。下一阶段应加入这类漂移预算的直接对照。 |
| L39 | [Safe Policy Learning for Continuous Control](https://proceedings.mlr.press/v155/chow21a.html), CoRL 2020 | 出版方摘要。Lyapunov 线性约束上的策略或动作投影已有直接控制先例。本项目在固定模型预测控制器下约束世界模型的学习更新，随后验证旧环境回访。 |
| L40 | [Continual Reinforcement Learning by Planning with Online World Models](https://proceedings.mlr.press/v267/liu25p.html), ICML 2025 | PMLR 摘要。用 Follow-The-Leader 浅动力学模型和 MPC 跨任务复用，有模型遗憾界并对照持续深度模型。 |
| L41 | [Benchmarking World Models for Continual Learning on Compositional Tasks](https://arxiv.org/abs/2609.22055), 2026 | arXiv 摘要。拆开学习新组成和保留复用成分。更复杂控制的覆盖目标及数据拆分参考该工作，未复现。 |

查新路径包括“虚拟更新与历史干扰”“动作反事实与候选排序”“动力学瞬态放大”“连续控制中的世界模型参数更新”。当前缺口是预测哪些已正确的旧选择会在下一阶段受损，并分离误差信号的来源、时间传播和候选比较三者。适用性与新颖性都需随着方法收窄复查。

2026-11-28 补充核查视觉及隐藏动力学的最近邻。

| ID | 一手来源 | 已核对内容与差异 |
| --- | --- | --- |
| L42 | [Continual Visual Reinforcement Learning with A Life-Long World Model](https://arxiv.org/abs/2303.06572) | v2 摘要，ECML 2025。视觉持续控制和遗忘已有跨任务实验，方法用混合潜在动力学与生成式回放。本文当前差异是对同一个学习步测预测稳定、排序稳定与路径稳定，并控制未来观察能否分辨模式。尚未比较论文的官方学习器。 |
| L43 | [Smart Forgetting for Safe Online Learning with Gaussian Processes](https://proceedings.mlr.press/v120/umlauft20a.html) | 会议摘要。已有基于闭环轨迹选择何时忘掉旧数据以保住稳定性的控制先例。本文实测神经世界模型在线更新后回访旧动力学的失败。 |
| L44 | [Dual Stochastic MPC for Systems with Parametric and Structural Uncertainty](https://proceedings.mlr.press/v120/arcari20a) | 会议摘要。按未来信息分支的 MPC 和主动区分模式有直接先例。这里使用该思想鉴别持续视觉世界模型问题中预测／决策损坏与信息不足，V10–V11 的分支规划不能单独作为新方法。 |
| L45 | [Perception-aware model predictive control for constrained control in unknown environments](https://www.sciencedirect.com/science/article/pii/S000510982300585X) | 出版商摘要。控制动作改变感知信息，已有明确研究。需要比较现有感知规划或双重控制方法，才能突出与持续学习结合的价值。 |
| L46 | [DINO-WM](https://proceedings.mlr.press/v267/zhou25t.html) | 会议摘要及模型设定。冻结视觉特征做动力学预测是经过验证的架构，本文还没有复现它的环境或大规模特征。 |

| ID | 闭环可恢复性最接近工作 | 核对内容 |
| --- | --- | --- |
| L47 | [Search or Scoring? Diagnosing Why Visual World-Model Planners Fail](https://arxiv.org/abs/2611.25347) | v1 正式摘要。已在多个视觉模型对照执行候选、知道候选后的评分和搜索预算。本文不主张首创搜索与评分分解。此处在实际连续更新前后互换，并测试接管与物理可行集合。 |
| L48 | [World-Model Gradient Refinement in CEM](https://arxiv.org/abs/2610.00921) | v2 正式摘要。通过替换早期精英集给 CEM 的提案因果归因，包含大任务矩阵。本文的搜索归因只是辅助。 |
| L49 | [When Does Test-Time Search Help World Action Models?](https://arxiv.org/abs/2610.41970) | v2 正式摘要和搜索索引所引原文段落。用共同后续和候选结果审核选择余量，已有按参考后续执行的方案。本文检验该标签与穷举最优可恢复性何时背离，并把接管用于世界模型更新前后的时间归因。 |
| L50 | [Approximately Optimal Approximate Reinforcement Learning](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/KakadeLangford-icml2002.pdf) | 论文条目和摘要。Q00 的闭环时间归因是经典性能差分的有限时域应用。 |
| L51 | [On reachability and minimum cost optimal control](https://www.sciencedirect.com/science/article/pii/S0005109804000263) | 正式摘要。可达性和可行核是控制理论的既有概念。本项目用真实可行性来拆分学习步导致的能力损失。 |
| L52 | [PROWL](https://arxiv.org/abs/2605.18803) | arXiv v2 摘要。用主动寻找难轨迹和按误差、动作保真度及学习进度选样，在 MineRL 中改善世界模型。此处使用旧环境回放见证评估新训练对具体成功后续的损害。 |

2026-11-29 核查旧动力学回访与辨识延迟的直接先例。

| 一手来源 | 已经覆盖 | 当前实验的具体差异 |
| --- | --- | --- |
| [Continual Predictive Learning From Videos](https://openaccess.thecvf.com/content/CVPR2022/papers/Chen_Continual_Predictive_Learning_From_Videos_CVPR_2022_paper.pdf) | 非平稳物理的视觉世界模型遗忘，混合动力学、回放和测试时任务推断。§4 用 RoboNet/KTH 的 PSNR 和 SSIM | S03、S10 观察同一目标的真实控制并配对干预预测器。视频迁移时应复用该论文的预测指标 |
| [Life-Long World Model](https://arxiv.org/html/2303.06572v2) | 深度世界模型保留旧视觉控制，在 DMC 改变坡度和执行器，在 Meta-World 切换任务。§4.1 的测试有任务标签 | 这里不输入动力学标签，用相同动作前缀和时限比较不同介入时刻。当前适配器与 LLWM 并无正面对比 |
| [Minimum-Delay Adaptation](https://www.ifaamas.org/Proceedings/aamas2021/pdfs/p97.pdf) | 似然序列检测、延迟与误报分析。§5 的旧模式再次出现时能够复用旧模型 | S14 在相同已获得辨识证据下操纵切换时机，分离识别是否正确和改变后续动作是否还来得及。S15 加入 CUSUM 式直接对照 |
| [Diagnose, Recover, Certify](https://arxiv.org/html/2609.20304v1) | 隐藏故障、有限诊断与恢复预算、按实际控制表现量化任务准备度。§5.1 测诊断机会和任务揭晓截止 | 该协议先诊断再揭晓任务。S14 的同一个视觉目标全程已知，且以同一模型选择生效的时点作为干预 |
| [Changepoint-Aware World Models](https://arxiv.org/abs/2609.18950) | 摘要描述 DreamerV3 预测误差 CUSUM 和舍弃过时回放加速突变后的恢复 | 对于可回访的旧条件保留相应模式，比较何时重新启用 |

这些先例覆盖遗忘、条件模型、回访复用、检测延迟和恢复预算。可检验的区别是世界模型更新后，同一目标还剩多少可以执行的补救机会，以及在相同辨识信息下改变干预时点的闭环后果。是否形成完整的方法贡献，还取决于是否在更强先例下保持优势。

2026-11-29 核查 Actor 归因、学习恢复策略和持续评测的边界。

| 一手来源 | 已核对范围 | 对本文的要求 |
| --- | --- | --- |
| [The World Model Remembers, the Actor Forgets](https://arxiv.org/html/2607.19749v1) | 引言、§3–6。17M Dreamer 类模型，MiniGrid 链，3 个种子。在保留完整回放的条件下，测得奖励、价值和终止知识保留，Actor 行为退化。用物理隔离和共享想象轨迹对比训练通道 | 本文将学习更新作为干预单位。对有 Actor 的系统分别冻结组件，对视觉 MPC 记录搜索和评分的变化。S21 检验只动 Actor 的短时机制，尚未复现 Dreamer 的 Actor/世界模型交叉实验 |
| [Towards Safe World Models](https://arxiv.org/html/2610.13372v1) | §4 及总结表。更新后行为回归和训练代理与实际安全的证据存在缺口。综述口径限于作者选取的文献 | 可支持持续安全评测的动机。本文的有截止目标可达性只测所选目标和动力学，不推断人身或设备安全 |
| [Rethinking World Models for Safety-Critical Embodied Systems](https://arxiv.org/abs/2609.03774) | 摘要。把干预、后果、认识不确定性和可恢复性作为决策模型的重要维度。属于概念框架 | 用组件级持续更新、明确截止和证据区间补充实测。仍需检索做过同类评测的工作 |
| [Recovery RL](https://arxiv.org/abs/2010.15920) · [Reachability Constrained RL](https://proceedings.mlr.press/v162/yu22d.html) | 正式摘要。学习可恢复区域和保护策略，以及用可达性刻画可行集，均已有直接先例 | 贡献候选集中于持续更新前后的配对改变、失去最后一条可执行后续的时刻以及按已验证决策分配回放位，不以引入可达性的概念作创新 |
| [The Effectiveness of World Models for Continual Reinforcement Learning](https://proceedings.mlr.press/v232/kessler23a.html) | 正式摘要。已经系统比较不同的选择性回放策略和持续世界模型遗忘 | 选样的增量必须来自有行动后果的恢复证据，与同存储、同输入且只依据误差、干扰和旧 Actor 分数的强基线比较 |
| [CLEAR](https://proceedings.neurips.cc/paper_files/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html) · [RECALL](https://arxiv.org/abs/2311.11557) | 两者都有旧策略保留机制，CLEAR 结合回放与行为克隆，RECALL 通过旧策略蒸馏和目标尺度适配改善折中 | S32 和 S39 比较同记忆预算下的简化蒸馏对照，需要与完整算法逐项比较才能宣称持续强化学习优势 |

2026-11-29 查新补充。 [SafeAdapt §4](https://arxiv.org/html/2604.09452v1) 已用不安全状态动作标签和参数集合投影约束持续更新。在现有声明范围内，区别应落在有截止的目标恢复、预览策略访问分布和多步物理证据，而非更新约束本身。 [Safe Continual RL §6.1](https://arxiv.org/html/2604.19737v1) 已给出三类任务的安全与持续学习基准，评价包括任务回报、累计代价、遗忘和成功率。 [DAgger 摘要](https://proceedings.mlr.press/v15/ross11a.html)、[AggreVaTe 摘要](https://arxiv.org/abs/1406.5979) 和 [LOLS 摘要](https://proceedings.mlr.press/v37/changb15.html) 已给出学习者访问分布或动作后续代价的重要先例。 [相关对照方案](RECOVERY-UPDATE-DESIGN.md)

2026-11-29 核对了回到真实转移训练的近邻。VAML 已按任务价值改变动力学损失。TOM 已以策略的真实／想象转移分布匹配得到加权模型学习。S60/S62 的增量假设来自终局相同的配对动作之间、可验证的关闭时刻差。优越性要由同样的视觉状态、采样预算和预测目标上的终局加权对照来说明。 [VAML](https://proceedings.mlr.press/v54/farahmand17a.html) · [TOM](https://proceedings.mlr.press/v211/ma23a.html)

## 动力学反馈上下文

- Nagabandi 等使用近期经验快速适应模型，并在模拟和实机上验证动力学变化下的控制。E02 把真实历史作为有针对性的对照，与其适应动机相关。本文检验恢复监督在同样能看见反馈时是否有增量。 [原文](https://arxiv.org/abs/1803.11347)
- Lee 等用最近历史推断动力学上下文以提升泛化。E02 复用 LeWorldModel 原有预测器的历史窗口。闭环上下文属于已知路线。 [CaDM 原文](https://arxiv.org/abs/2005.06800)
- 11 月 17 日的 ACTUS 直接处理冻结 LeWorldModel 的执行器偏移。它用潜变量残差的导数估计旋转、增益等动作变化，在 PushT、TwoRoom 与 Cube 测试，并通过推迟报警后的补偿量化时间代价。E24 的局部校准实验与其方法重叠，作为执行器适配对照使用。可继续检验的是同一物理条件下学习前后的行动改变、确证的首次无法续接，以及用这些证据指导共享权重更新的闭环收益。 [ACTUS §4、§5.3](https://arxiv.org/html/2611.23620v1)
- Vasilev 与 Nayak 的原生模拟器核对显示，LeWorldModel 预测的局部动作敏感方向会随环境与扰动尺度偏移。E24 将校准误差及真实任务成功分别报告，由真实执行提供效果证据。 [Local Action Geometry](https://arxiv.org/abs/2610.31716)
- Xing 等在复现的隐含动力学下，用历史动作与状态同时条件化模型和策略，并在真实飞行控制上检验重复扰动。循环反馈、旧条件复认和持续机器人策略更新已有完整先例。 [Variational Neural Dynamics](https://arxiv.org/abs/2606.27353)
- 有限候选动力学下，差分可达性已用于安全主动辨识。B70 使用目标截止可行集来测量信息尚未到达的不可避免损失，以及用同一动作预算改善辨识与成功的空间。 [Safe Active Model Discrimination](https://mornik.web.illinois.edu/wp-content/uploads/NOCC26.pdf)

## CW10 外部检验的近邻与比较范围

2026-11-29 核对作者资料。CW10 外部实验有两层问题。第一层是反馈能否帮助跨任务学习。第二层是给定相同反馈后，允许共享参数更新能否继续提高旧任务保留和新任务适应。两层需要不同的对照。

- 3RL 已把循环历史与经验回放结合，在 Meta-World 持续任务中研究前向迁移。作者提供任务不显式标注的 Meta-World v2 CW10 配置。我们的 CW10 保留官方 v1 协议和任务头，短动作反馈是较小的干预。CW10 中加入历史的效果本身已有直接先例。 [论文](https://openreview.net/pdf?id=osvYzEsa9L) · [作者代码](https://github.com/amazon-science/replay-based-recurrent-rl)
- ClonEx-SAC 已在 Continual World 系统分离 Actor、Critic、探索和旧数据的作用，用旧策略行为克隆与基于旧策略的探索改善迁移。外部主表应把新任务学习曲线和旧任务保留同时报出，并保留适配目标尺度与旧策略蒸馏的 RECALL 对照。 [ClonEx-SAC](https://papers.nips.cc/paper/2022/hash/2938ad0434a6506b125d8adaff084a4a-Abstract-Conference.html) · [RECALL](https://arxiv.org/abs/2311.11557)
- WAVE 在 Meta-World v1 通过语义任务描述分配子网络，并调整历史冻结参数在推理中的影响。它是共享参数冻结的相邻先例。协议比较需记录任务描述这一额外输入。 [作者论文](https://doi.org/10.1016/j.knosys.2026.117000) · [作者代码](https://github.com/ggtz/WAVE)
- HERD 已将加快适应和保留旧能力同时作为持续世界模型的目标，并在 Continual World、Continual Bench 和 DM Control 评测。作者摘要列出环境变化后的奖励不确定性、滚动预测误差和按轨迹质量回放这三个干预点。我们的区别要由配对闭环接管证明，包括在相同辨识证据下推迟纠正何时失去成功后续，以及参数更新在同反馈冻结对照上的独立增量。已核对会议摘要，等协议比较还需核对论文细节和发布实现。 [NeurIPS 官方摘要](https://neurips.cc/virtual/2026/poster/150468)
- ACCRUE 已在视觉机器人连续学习中用缓存的旧策略输出做小内存蒸馏，只用当前任务的转移训练价值网络。CW-A1 的核心检验应是物理分支挑出的决策，对比同预算与同时间分布的旧样本选择。普通小内存蒸馏以及缓存输出已有先例。 [ACCRUE §4.3、§5.4](https://arxiv.org/html/2610.18596v1)
- Li、Liu 和 Zhao 的人体控制工作通过新技能入口与整段成功轨迹重放保留历史行为，并报告了精确复现的代价。它给出了持续加入补救功能及冻结控制器仍可能因路由改变而退化的先例。本文主要检验可训练共享策略的更新对有期限的成功机会和接管时机的影响。 [Sequential Recovery Updates](https://arxiv.org/html/2611.02555v1)

### 2026-11-30 选择性蒸馏再查新

- CIDER 已在六项实物操控中把旧 Actor 教师蒸馏与新任务强化学习交错执行，还对视觉适配器做梯度路由，并消融任务平衡采样及分布距离。CW-A3 的等内存对照只识别按物理动作敏感度选状态的增量。持续旧策略蒸馏本身已有直接先例。 [CIDER §4–5、附录 E](https://arxiv.org/html/2608.21899v1)
- Jiang 等在推理模型的 on-policy distillation 上用等预算的教师续写和退回分支给学生前缀贴可恢复性标签，按标签决定保留或回退。RE-0 在具身代码策略上沿学生历史分叉执行，用局部工具调用带来的后续成功差筛选蒸馏；附录分解了访问分布与局部教师优势。物理控制中，相邻接管时刻的作用、不能把姿态退回再执行的部署约束、正式旧任务保留与新任务适应是否同时通过，才是本项目需要回答的实证增量。 [Jiang 等 §3–5](https://arxiv.org/html/2608.04408v1) · [RE-0 §3–4、附录 B](https://arxiv.org/html/2609.32416v1)

- A-GEM 早已把持续学习写为旧记忆损失的一阶约束。近期 SST 直接投影 Adam 提出的参数位移，在语言模型中比较了投影输入梯度、实际位移及累计权重差。另有工作分析了梯度修改与 Adam 二阶矩之间的相互作用。CW-A9 的增量需要来自物理动作分支给出的完工方向、对真实闭环恢复的解释及其对旧新任务表现的作用。采用同状态完整 KL 的实际位移投影作控制，可以分清投影惯例与恢复目标的贡献。 [A-GEM](https://arxiv.org/abs/1812.00420) · [SST §2.2](https://arxiv.org/html/2610.22293v1#S2.SS2) · [Adam 诊断 §3–4](https://arxiv.org/html/2604.22407v1)
