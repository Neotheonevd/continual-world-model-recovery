# Continual World 独立外部检验

**`████░░`　4 / 6 项已验收。** 第 5 项在跑。正式结论读 CW10 全序列的旧任务保留、新任务学习曲线和同反馈冻结对照。 [第 5 项标准](PUBLICATION.md#投稿进度与验收标准) · [预设协议](configs/cw10_external_validation.md)

## 上游基线与参考曲线

固定 Continual World 和其 `setup.py` 所锁定的 MetaWorld 提交。Python 3.10.22、MuJoCo 2.0、`mujoco-py` 2.0.2.13、Gym 0.23.1、NumPy 1.23.5、Cython 0.29.37、TensorFlow 2.15.1。仅将 TensorFlow 的 Adam 接口指向 `legacy.Adam`，保留作者在多个参数集合间复用同一优化器的行为。作者的评测任务、奖励、随机化和成功判据沿用原代码。 [CW 固定提交](https://github.com/awarelab/continual_world/tree/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa) · [运行入口](src/cw_official.py)

从作者公开归档复算 995 条完整单任务学习曲线，用于后续 CW10 前向迁移评分。也复算了作者 CW20 的末五点评测。微调、Perfect Memory、EWC、PackNet 的最终平均成功率分别为 5.45%、12.14%、60.34%、80.32%，分别来自 20、19、20、19 个完整种子。这些数字来自作者 CW20 归档。它们表明在论文对照中，保留全部数据的回放也可能明显弱于其他持续学习方法，因而保留 RECALL 强回放对照和 PackNet 参考。 [归档下载页](https://e.pcloud.link/publink/show?code=XZXgkuZfJQeQRtMMSpHiSCmWIgV8VhnkkKX) · [复算 JSON 与校验值](analysis/cw_official_archive_reference.json) · [复算代码](src/cw_archive_reference.py)

## CW0 兼容性与冻结干预

用种子 97 验证官方 CW10 任务序列。每任务 2,000 环境步，每 2,000 步运行一次全任务官方评测。正式预算是每任务 1,000,000 步。由作者归档可见，hammer 的单任务平均成功率到约 260,000 步才达到 50%。

官方微调和 Perfect Memory 短测都完成十任务顺序、20,000 训练步和 220,000 评测步。SAC 内记录的墙钟分别为 863.2 秒和 1,235.5 秒，包含高频全任务评测。训练结束后，负责写结束标记的 Bash 脚本因部署时被原地更新而报错。两次训练的完整 TSV、逐任务步数、非空训练损失及最终模型检查点已单独核验。 [CW0 配置、曲线和哈希](analysis/cw0_smoke_evidence.json)

同反馈更新和冻结组在 hammer 到 push-wall 的短测完成了各 4,000 训练步。共同初始化与任务 1 末尾的共享层哈希逐字节一致。任务 2 训练后，冻结组保持任务 1 末尾的哈希，更新组发生改变。可训练 Actor 参数在更新组为 207,120，在冻结组为 4,112。两组随机策略的成功率均为 0。这组数据核验了作用于共享层的干预，正式闭环结果依赖已学会的旧任务。

RECALL 原作者入口也完成 4,000 训练步。本项目沿用 CW 固定的 MetaWorld 环境和 RECALL 作者 CW6 配置。审计发现，作者用评测环境额外选择一个旧策略头，成功计数会保留在第一次正式评测里。接入层为探测单列步数和局数，并在正式评测前清空这部分累积计数。修正接入后的双任务短测达到 4,000 训练步，另记录 2,000 探测步和 10 局。主要比较统一用随机策略评测。 [作者实现](https://github.com/Sweety-dm/RECALL/blob/55770cc2d711353d78c8b476a32acf0298570d7c/myrecall/methods/recall.py) · [接入与计数](src/cw_official.py)

## GPU 吞吐与跨租期执行

固定网络和反馈方式的 CWX1 双任务短测使用种子 107 和相同的 8,000 训练步。显式随机数流的 TensorFlow 图用时 187 秒，XLA 编译的更新组用时 131 秒。两次均在 GPU 上运行，与其他实验共享显卡。编译的更新和冻结组在任务 1 结束时共享层哈希一致，任务 2 后冻结组哈希保持。CW2 用同一编译模式运行反馈更新、同反馈冻结与 Perfect Memory。每组每任务 300,000 步，从第 1 项保留早期学习曲线。 [编译入口](src/cw_accelerated.py)

正式主比较至少有 1.5 亿训练环境步，另计全任务评测和强对照。续跑模式在回合边界保存 Actor、Critic、目标网络、优化器、回放和随机数状态。CWR1 与 CWR2 恢复了进度，重编译后的参数仍有数值漂移。CWR3 审计把差异定位到恢复后的第一次更新。同一批数据和更新前状态逐值一致，更新后的损失出现浮点差异。CWR4 将优化器变量的创建移到统一位置，并在两条路径使用相同的编译设置和时机。6,000 步中断后恢复到 8,000 步，与一次跑完的对照相比，评测日志除计时外一致，Actor、两套 Critic、两套目标网络共 63 个张量逐值一致。CWR5 把中断点延后到 26,000 步，此时正在用已学策略采集训练数据。恢复到 28,000 步后，14 个评测点除墙钟外一致，同样的 63 个张量逐值一致。 [审计数据](analysis/cw_runtime_validation.json) · [续跑代码](src/cw_resumable.py) · [OpenXLA GPU 确定性说明](https://openxla.org/xla/determinism)

CW10r 的 Perfect Memory 首个正式种子已按每任务 100 万步、每 2 万步评测启动。2026-11-29 21:17，完成并保存 40,000 步后暂停 GPU 进程，随后暂停其他完整 CW10 进程和另一种子的 RECALL 开发运行。续跑版本在保存检查点时把下个回合的 reset 移到评测后，保持中断和不中断的顺序一致。后续确认矩阵的 SAC 各组统一编译选项和保存间隔。

CWB2 把原本连续的 50 次小批次训练合为一次 GPU 调用。优化器仍按原顺序依次更新。配对 24,000 步短测中，原 XLA 入口 349.6 秒，分组入口 221.6 秒，速度比 1.58。GPU 同时有其他训练。两组最终检查的 63 个权重张量逐值一致，记录的差别限于学习温度统计。分组入口在 18,000 步切断后续跑与连续组逐值一致。从原入口的 18,000 步状态切换到分组入口也复现了最终权重和所有成功率。用该入口从 CW10r 的 140,000 步起另存并继续首个正式种子，旧入口和检查点均可恢复。 [速度、权重和恢复审计](analysis/cw_grouped_runtime_validation.json) · [分组实现](src/cw_grouped_updates.py)

## CW2 双任务开发结果

三组均完成 Hammer → Push Wall 的 600,000 训练步及 132,000 评测步。每项任务训练 300,000 步，训练种子为 107。每个评测点每任务评测十个随机回合和一个确定性回合，下表读取随机回合。反馈组切换时共享 Actor 权重哈希相同，冻结组直到结束维持该哈希。两反馈组都更新任务输出头、Critic 和温度。

| 方法 | 切换前 Hammer | 切换后全段 Hammer | 末五点 Hammer | Push Wall AUC | 末五点 Push Wall |
|---|---:|---:|---:|---:|---:|
| 反馈及更新 | 100.0% | 93.3% | 88.0% | 40.7% | 78.0% |
| 同反馈冻结 | 100.0% | 99.3% | 100.0% | 0.7% | 0.0% |
| Perfect Memory | 90.0% | 93.3% | 94.0% | 40.0% | 72.0% |

切换前取 Hammer 的末五点评测。更新共享层在这个种子上带来明显的新任务学习收益，同时比同反馈冻结少保留 12.0 个百分点的末段 Hammer 成功率。相比 Perfect Memory，新任务 AUC 仅相差 0.7 个百分点，末段旧任务成功率低 6.0 个百分点。本轮已有 30 个评测点的完整曲线、运行配置与散列。外部确认仍按预设任务序列、种子和汇总规则，CW2 的成功率也没有给出动作级恢复标签。 [CW2 数据与核验](analysis/cw2_development_result.json)

## CW3 共享更新的第二训练种子

种子 113 的两组从同一个 Hammer 检查点开始，使用相同反馈、回放和任务切换规则。各组都完成 600,000 步和 30 次官方评测。切换前末五点 Hammer 均为 94%。

| 第二任务期间的共享 Actor | Hammer 末五点 | Push Wall AUC | Push Wall 末五点 |
|---|---:|---:|---:|
| 更新 | 50.0% | 61.3% | 96.0% |
| 同反馈冻结 | 98.0% | 35.3% | 42.0% |

共享层更新的适应增益及旧域代价在两个训练种子都出现。其大小随种子变化。CW3 的独立 Perfect Memory、步长缩放和保护组继续按相同截止训练。 [同检查点对照](analysis/cw3_update_freeze_result.json)

## CW-W1 同一场景下的早晚接管

在 96 个独立 Hammer 起点上复用累计动作采样噪声，并用模拟器状态哈希验证重放前缀。终止时间为 200 步时，反馈更新与 Perfect Memory 均成功 83/96，冻结参考成功 95/96。将两组的同一执行轨迹截到 100 步时，两组成功分别为 58/96 和 40/96，36 个样本只有更新组成功，18 个样本只有 Perfect Memory 成功。这反映这一对训练完成的策略的完成速度差异。

在 200 步的同一批场景中，两种被测策略各有 13 条参考成功、该策略失败的轨迹。让同一个参考控制器在第 25 或 50 步接管，各救回 13 条。第 100 步接管各救回 9 和 10 条，第 150 步各救回 2 和 1 条，第 175 步两组都是 0。旧任务的最终成功率相同，接管时机仍能决定具体轨迹是否完成。这里的未知包括参考控制器没救成的分支。比较依赖一组训练种子和一个可用参考策略。包含基准与所有重放的总环境步数为 91,602。 [96 场景及逐条见证](analysis/cw_hammer_witness.json) · [评测代码](src/cw_witness.py)

## CW-W2 两项任务的完整接管曲线

在两组各 128 个新场景上，对满足条件的初态逐个复跑所有预设接管时刻。已在接管前成功的前缀继续计为成功。表中 `起点` 表示参考策略从头执行，`不接管` 表示被测策略执行到底。Hammer 用已训练的同反馈冻结策略作参考，Push Wall 用更新策略作参考。评测时限为官方 200 步。

| 任务与先执行的策略 | 起点 | 25 步 | 50 步 | 100 步 | 150 步 | 175 步 | 不接管 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hammer，反馈更新 | 128 | 128 | 125 | 115 | 108 | 108 | 108 |
| Hammer，Perfect Memory | 128 | 122 | 127 | 121 | 114 | 111 | 111 |
| Push Wall，同反馈冻结 | 115 | 107 | 88 | 36 | 8 | 1 | 0 |
| Push Wall，Perfect Memory | 115 | 110 | 107 | 101 | 91 | 88 | 88 |

Hammer 上复现了早期接管可以救回一部分落后的策略，后期空间缩小。Perfect Memory 前缀在 50 步接管比 25 步成功更多，说明同一参考的接管曲线可以不单调。100 步短期限两组分别完成 63/128 和 59/128，CW-W1 的短期限差在新场景减弱。两次试验复用同一训练种子的三个完整策略。Push Wall 的对照检查新任务适应不足的轨迹。没有出现成功后续的状态仍列为未知。 [Hammer 逐条记录](analysis/cw_hammer_witness_replication.json) · [Push Wall 逐条记录](analysis/cw_push_wall_witness.json) · [接管曲线推导](RECOVERY-TIMING.md#接管曲线与参数更新约束)

## CW-W3 一个动作怎样改变之后的成功

在新一批 128 个 Hammer 初态，用实访前缀产生第 25、50、100 步的比较状态。立即换回参考与多执行更新策略一或五步以后换回，随后由同一个参考控制器在相同随机流中完成。在第 25 步时，增加一步更新动作使 48 条在 100 步期限内更晚，33 条更早。14 条只有立即接管成功，9 条只有多执行这一步成功。将时限放宽到 200 步，增加一步只有 1 次由成功改成失败，更多变化体现在完工时间。观察到的方向包括改善和损害。

用场景隔离的五折比较基线。基线已有时点、两策略的动作分布 KL、执行动作距离和立即接管的截断完工时间。加入一、五步的反事实完工差，在 100 步期限上 AUC 从 .843 到 .884，Brier 从 .154 到 .132。200 步期限对应 AUC 从 .680 到 .718，Brier 从 .1050 到 .1045。这是给定一个训练种子和额外两次仿真分支的核心诊断证据，预测表现应随后与等预算的重复接管核对。 [逐状态数据](analysis/cw_action_swap_raw.json) · [预测和分组结果](analysis/cw_action_swap_diagnostic.json) · [诊断协议](configs/cw10_external_validation.md#cw-w1-连续操控的恢复见证开发)

### CW-W4 匹配额外接管预算

同一个训练种子，192 个新初态和 533,600 次环境步。动作替换与重复接管在每个支点都增加两条执行到 200 步的分支，按预算严格匹配。短期限上，动作替换比重复接管提高 AUC .016，场景区间 [.001, .033]。Brier 降 .011，区间 [.0015, .0207]。在官方 200 步期限，AUC 增 .031，但区间 [−.008, .077] 含零。Brier 由 .109 到 .112，差异区间含零。等预算复验支持短期限的诊断价值。这个版本中诊断分支还与部署结果共享未来动作采样流，CW-W5 专门检验换成独立随机流后的表现。 [逐场景记录](analysis/cw_action_swap_equal_budget_raw.json) · [预算匹配的区间](analysis/cw_action_swap_equal_budget_diagnostic.json)

### CW-W5 独立未来采样的诊断检验

192 个新初态、549,000 步，诊断分支与部署成败使用独立的未来动作噪声。100 步期限上，与同样预算的重复接管相比，AUC 从 .824 到 .837，差值区间 [−.014, .041]。Brier 从 .168 到 .158，降幅区间 [−.002, .021]。200 步期限上，AUC 从 .705 到 .708，Brier 从 .1152 到 .1144，差值区间仍含零。相比只执行一次接管的低预算基线，100 步 Brier 仍改善。等预算配对在两个期限都缺少足够证据，因而将 CW-W4 的诊断增益限定在其共享未来噪声的协议下。 [逐场景记录](analysis/cw_action_swap_independent_raw.json) · [独立噪声分组结果](analysis/cw_action_swap_independent_diagnostic.json)

## CW-A1 至 CW-A3 如何挑选需要保护的旧状态

在真实 Hammer 动力学中，从同一个经成功见证的状态分别扰动每个动作坐标，接下来交给同一参考策略。预定的对照在相同探测步以及相近参考完工时刻匹配。对单步的扰动，98 个可评状态只找到 1 对高敏感和稳定对照。连续 5 步的扰动在 184 个状态找到 5 对。两次均未达到 24 对的训练前筛选门槛。用同样的五步干预改看平均完工延迟，在新场景的 192 个合格状态找到 25 对，敏感组延迟平均 6.47 步，对照延迟 0.72 步。这个开发结果检查了数据支持。训练数据仍需从 CW3 的训练前缀重新独立生成。蒸馏入口已通过独立的合成输入梯度和断点恢复检查。 [单步硬失败](analysis/cw_anchor_single_action_support.json) · [五步硬失败](analysis/cw_anchor_block_failure_support.json) · [五步完工延迟](analysis/cw_anchor_delay_support.json) · [开发协议](configs/cw10_external_validation.md#cw-a1-识别动作敏感的旧决策)

从 CW3 第一个任务训练 30 万步的实际 Actor 生成了两组锚点。128 个训练专用场景中，87 个有参考成功见证。343 个合格状态中取出 56 对，每组由 47 个独立起点贡献。敏感组和匹配组的干预平均多耗费 8.42 和 2.72 步。两组蒸馏已从同一切换点启动。选择锚点共消耗 271,142 次旧域环境模拟，其中 136,000 步是各干预支对前缀的重复执行。蒸馏组共用同一建库成本。与未经建库的 Perfect Memory 比较时单独报告这个额外预算。 [原始方向与配对](analysis/cw_anchor_cw3_training.json) · [可复用锚点](analysis/cw_anchor_cw3_training.npz)

## CW-A4 动作偏移的方向能否指导保护

在 96 个新的 Hammer 场景，从单坐标的五步干预估计完工时间的变化方向，再预测同状态一组不同幅度的多轴反向干预哪边更快。1,140 组配对中有 249 组真实时间相同，47 组预测方向持平。剩余 877 对来自 93 个场景，方向答对 91.0%。按预测方向在两条分支中选择，相对均匀选择在全部配对中平均少 0.75 步，场景区间 [0.59, 0.93] 步。计入 337,030 次环境步。该结果通过事前设定的方向标签门槛。它测量的是在给定参考和几何扰动范围内，能否辨认局部动作效果的正负。已启动 CW-A5，用 CW3 旧 Actor 的实际训练锚点比较单侧更新和方向乱序。 [全量干预记录](analysis/cw_directional_probe_results.json) · [训练锚点摘要](analysis/cw_directional_anchors.json) · [预设协议](configs/cw10_external_validation.md#cw-a1-识别动作敏感的旧决策)

CW-A4b 用 96 个新场景，把用于估计方向的单轴干预和验证方向的多轴干预分开使用未来动作噪声。846 个有明确方向且完工时间不同的配对来自 92 个场景，方向命中 92.0%。全部 1,136 对平均少 0.63 步，区间 [0.52, 0.76]。这项局部方向信号在更严格的噪声控制下保留。 [独立噪声复验](analysis/cw_directional_probe_independent.json)

CW-A4c 在独立的 Push Wall 场景沿用同样设置和随机噪声隔离。625 个可辨对来自 59 个场景，方向命中 66.6%。按方向选择在全部 724 对平均少 1.37 步，区间 [0.87, 1.87]。两种任务都通过预设标签门槛，方向的可靠程度随任务变化。 [Push Wall 干预](analysis/cw_directional_probe_push_wall.json)

## 跨进程重放与快照开销

CW-A6 首次跨进程重建触发了摘要差异。旧版直接取 MuJoCo 可空字段的 NumPy 字节串。该字段为 `None` 时会使用进程特有的对象地址，先前的摘要核验因而只在同一进程内有效。从 `cw_physics_v2` 起，编码对空字段显式写标记，数值字段附类型和形状。已有分支的进程内配对、训练预算与成功计数仍按原记录使用。CW-A6 用新编码复跑原配对，再核对结果与旧锚点。

在两个独立 Python 进程从同一 Hammer 种子初始化。旧式的空字段字节有差异，新摘要逐字节一致。CW-A3 至 CW-A5 已训练的检查点和选定张量继续按原始归档散列追溯。

模拟器快照的首版在 Hammer 和 Push Wall 分别有 12 和 18 对分支出现摘要差异，每项 96 对。修复后重跑原场景逐步全部一致。 [首版快照](analysis/cw_snapshot_first_attempt.json) · [重新测试](analysis/cw_snapshot_repaired_replay.json)

CWB4 的独立样本上，两项任务各 384 对原始重放和快照生成的轨迹逐步一致。每项少执行 19,600 步重复前缀，相当于完整分支预算的 25.5%。分叉全程墙钟从 Hammer 的 290.9 秒降到 284.3 秒，Push Wall 从 295.8 秒降到 285.7 秒。策略推理和剩余仿真仍是主要延迟。仅 Hammer、Push Wall 可选用这版快照。 [独立审计](analysis/cw_snapshot_independent_validation.json)

CWB5 在实际锚点生成中验证了可选快照。两种模式的 343 个状态、全部干预结束时刻、56 对索引和最终 `.npz` 逐字节相同。旧任务模拟由 271,142 步降至 135,142 步，减少 50.2%。这是环境交互开销。 [完整建库预算](analysis/cw_anchor_snapshot_validation.json)

## CW-A6 没有做分支的状态能否使用同一方向规则

用新摘要重建 343 个状态，蒸馏保存的观察与教师输出、配对索引及全部已有干预结果与原归档一致。重建参考观察用 7,414 步，无需再收集对应的干预枝。用这批数据按 87 个场景分五折。在未用于拟合的场景里，把观察和 Actor 分布参数加入已有时刻特征，方向余弦从 .51 到 .76。在八个已测的动作偏移中依估计选一个，截断完工时间比仅用时刻特征少 0.97 步，区间 [0.74, 1.22]。选择的结果距事后挑到的最佳结果约 0.99 步。该开发测试说明在同一训练种子与任务里可以部分迁移方向标签。闭环训练的替代标签是否有效仍待测。 [预测与分组结果](analysis/cw_directional_generalization.json)

CW-A7 把 CW-A6 的两个回归模型直接用于另一训练种子的 57 个新场景。方向余弦加入状态后由 −.02 到 .47，但按方向选实际候选比只用时刻慢 1.57 步，配对区间 [0.77, 2.45]。作为动作选择的收益没有跨策略转移。物理分支的标签生成继续针对当前策略。 [跨策略检验](analysis/cw_directional_seed_transfer.json)

## CW-A8 固定权重是否足以影响更新

在 CW3 原更新 460,000 步的检查点，从真实回放抽样 16 批，对着相同的旧锚点测共享 Actor 参数梯度。完整 KL 的梯度范数比 SAC 的中位数为 2.35%，物理方向项为 0.38%，方向打乱为 1.04%。9 批的主梯度单独走一步会增加物理方向代理风险。这是 Adam 前的局部量。CW-A9 保留原 Adam 并对其实际提出的位移施加 25% 范数上限的投影，比较真实和乱序标签。 [实际梯度审计](analysis/cw_gradient_audit_first.json) · [投影推导](RECOVERY-TIMING.md#直接控制-adam-的实际参数位移)

520,000 步用相同审计，三个比例分别为 12.07%、5.03% 和 2.86%，16 批中有 3 批的主梯度会增加物理方向代理损失。固定权重的相对影响和冲突频率随训练进度变化。 [第二次梯度审计](analysis/cw_gradient_audit_late.json)

## 复现入口

把固定代码、MuJoCo 2.0 和作者免费运行密钥放入 `bench/continual-world/upstream/`，解包目录名沿用官方归档。依赖装入独立 Python 3.10 环境。Linux 使用 OSMesa 编译 `mujoco-py`。先安装 NumPy、Cython、构建工具和其运行依赖，再加载 `src/cw_runtime.sh` 并以 `--no-build-isolation` 安装 `mujoco-py==2.0.2.13`。以 `CW_ENV` 指向目标环境。GPU 运行需要 TensorFlow 2.15.1 对应的 CUDA 动态库和 cuDNN 8，可通过 `CW_CUDA_SITE_PACKAGES` 加载已有 CUDA 库目录。 [作者安装说明](https://github.com/awarelab/continual_world#installation) · [MuJoCo 免费许可证](https://www.roboti.us/license.html)

```bash
bash src/cw_run.sh CW0-ft-s97 finetuning --tasks CW10 --seed 97 \
  --steps_per_task 2000 --log_every 2000 --group_id cw0
bash src/cw_run.sh CW0-pm-s97 perfect-memory --tasks CW10 --seed 97 \
  --steps_per_task 2000 --log_every 2000 --replay_size 20000 --group_id cw0
bash src/cw_run.sh CW10-perfect-memory-s0 perfect-memory --tasks CW10 --seed 0 \
  --replay_size 10000000 --group_id cw10
python src/cw_archive_reference.py bench/continual-world/upstream/cw-logs.zip \
  analysis/cw_official_archive_reference.json
```

正式训练启用续跑时，保持同一命令和编译环境。中断后加 `CW_RESUME=1` 继续最近的完整检查点。

```bash
CW_LEARNER=xla CW_CHECKPOINT_EVERY=20000 bash src/cw_run.sh \
  CW10r-perfect-memory-s0 perfect-memory --tasks CW10 --seed 0 \
  --replay_size 10000000 --group_id cw10r
```

完整结果的审计会检查每种子 500 个评测点、正式任务顺序和同反馈分组的参数哈希，并计算配对区间。 [审计代码](src/cw_metrics.py)
