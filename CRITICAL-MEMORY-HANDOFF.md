# 持续学习中的关键决策记忆

**交接目标**是检验一个任务能否用少量决策点来代表。学新任务时，如果更新会让旧模型在这些点改选动作，就修正更新。关键问题是，这些点能否代表其他未保存的决策，并且在后续任务到来时仍然有效。

目前最有把握的是 CartPole 的五任务双向校正。每任务只存 8 个决策对的实验已在 Point 上看到保留旧成功回合的效果，最终成功率仍与随机选点相近。下一步先在 CPU 上做方向覆盖检验，再决定是否做完整的持续学习对照。

[五任务动图](demo/critical-five-task-demo.gif) · [CartPole 对比图](demo/critical-cartpole-demo.png) · [Point 对比图](demo/critical-point-demo.png) · [交互演示](demo/critical-cl-demo.html) · [数学推导](CRITICAL-CONTINUAL-DESIGN.md) · [R3 和 R4 完整结果](CRITICAL-R3-R4-RESULTS.md) · [R5 原始方案](configs/critical_memory_probe.md)

## 先复核结果

从仓库根目录执行。已有逐种子结果的汇总只需 Python 和 NumPy。实际运行控制器需要 CPU 版 PyTorch、SciPy 和 Gymnasium。实验环境为 Python 3.12.10、NumPy 2.5.3、SciPy 1.18.1、PyTorch 2.14.0+cpu、Gymnasium 1.2.3。重新渲染图片另需 Pillow。

~~~bash
python -m pip install numpy scipy torch "gymnasium==1.2.3"
python src/summarize_critical_continual.py --out reproduced-r34.json
python src/summarize_critical_memory.py --out reproduced-r5.json
python src/critical_live_demo.py runs/C12-R4-signed/cartpole-757 --method balanced_signed --scene-seed 100013 --trials 32
~~~

前两条汇总命令对应 [R3/R4 汇总](analysis/critical-r3-r4-summary.json) 和 [R5 汇总](analysis/critical-memory-summary.json)。最后一条用同一个共享模型和五组新起点执行五次任务，参考成功数依次为 30、31、32、31、30，每项 32 次。仓库包含 12 份 R4 最终检查点，各自覆盖四种方法。场景提示和目标已知。各检查点的 SHA-256 见 [冻结复验记录](runs/C12-R4-live-check)。

动图选用 CartPole 种子 769 的固定首个测试回合，双向校正、回放、均衡缩步分别完成 5、3、1 项。可下载交互演示 HTML 后离线打开，查看两个环境、两轮实验的 24 条训练轨迹。各格成功率按 64 个测试起点统计。另可从记录重建页面。

~~~bash
python src/build_critical_demo.py --out reproduced-demo.html
~~~

## 已经验证到哪一步

[第一轮](CARTPOLE-CRITICAL-RESULTS.md) 在固定候选下研究更新如何改变动作选择。[第二轮](CARTPOLE-SEARCH-RESULTS.md) 发现自适应 CEM 搜索中，完整更新的 261 次有害翻转有 161 次落在旧末轮候选覆盖之外。[搜索边界推导](CARTPOLE-SEARCH-THEORY.md) 给出了保持搜索路径的一组充分条件。局部线性预测在小步更新时更可靠。

R3 用 12 个新种子复验单次校正。相对真实新任务成功率匹配的缩步，旧技能退化差为 −0.35 个百分点，95% 区间 [−1.10, 0.31]。五任务训练中，Point 的硬门槛让三种保护方法各自冻结了 59/60 个更新块。这个失败促成了 R4 的双向校正和任务均衡选择。

### R4 的五任务累积训练

每个环境 6 个训练种子，依次学习任务 1、2、3、4、5，再回访任务 1。每种方法沿同一条参数轨迹继续训练，每个已学任务保留 48 组转移数据作回放。CartPole 改变动力学，目标都是维持平衡 32 步。Point 改变动力学和导航目标，要求在 32 步内到达目标。两者均使用真实状态、已知任务提示和覆盖全部离散首动作的有限候选规划。

双向校正保护旧成功轨迹上换动作后无法挽救的决定，同时从新任务失败轨迹中找出能救回的替代动作。对每个候选更新，在独立验证集计算 $U=(2\,\mathrm{mean}(p_j)+\min_j p_j)/3$，其中 $p_j$ 是已见任务 $j$ 的成功率。选择得分最高的更新。均衡缩步和旧校正也用这个选择器。双向校正需要额外的模拟接管。

| 环境 | 直接回放 | 均衡缩步 | 只校正旧任务 | 双向校正 | 双向校正五项均达 80% |
|---|---:|---:|---:|---:|---:|
| CartPole | 79.38% | 72.40% | 81.56% | **91.20%** | 4/6 种子 |
| Point | 35.89% | 35.36% | 45.62% | **46.46%** | 0/6 种子 |

每项使用 64 个测试起点，表中为最终五任务均值。CartPole 双向相对均衡缩步提高 18.80 个百分点，种子配对 95% 区间 [9.58, 28.07]。相对直接回放提高 11.82 个百分点 [2.03, 20.73]。Point 相对只校正旧任务提高 0.83 个百分点 [−6.04, 6.77]，首次习得成功率相对直接回放下降 10.47 个百分点。

把最终参数冻结，再用每任务 96 个新起点复验，CartPole 双向平均 91.25%，5/6 种子五项均达 80%。Point 平均 47.88%，仍为 0/6。复验沿用同一批训练种子。[R4 方案](configs/critical_r4.md) · [逐种子数据及模型](runs/C12-R4-signed)

### R5 的小记忆检验

从 R4 双向校正的最终模型出发，每个旧任务先用 32 个开发起点收集成功轨迹，随机抽取至多 160 个时间点。所有选点方式共享同一候选池，在未来更新出现之前选好记忆。对每个种子，在同一份模型上分别提出 5 个独立的 24 步新任务 SGD 更新。每次更新均从原模型重新开始，用每个旧任务和当前新任务各 64 个留出起点配对测试。

一个关键点包含任务提示、目标、时刻、状态、旧动作和最佳竞争动作各自的计划、原始代价差和接管标签。令 $m_i=C_{\rm rival}-C_{\rm old}>0$，$g_i=\nabla_\theta m_i$，$B_i=1$ 表示强制执行竞争动作一步后，原控制器无法完成任务。对位移 $x$，固定这两条计划时，一阶近似为

$$
m_i(\theta+x)\simeq m_i+g_i^\top x,\qquad
\rho_i=\frac{m_i}{\lVert g_i\rVert_2}.
$$

$\rho_i$ 是当前参数坐标下到线性决策边界的最短距离。实际提案 $d$ 能否触发切换还取决于方向。若 $g_i^\top d<0$，沿该方向的预测临界步幅为 $m_i/(-g_i^\top d)$。若导数非负，沿正方向的一阶模型没有过零点。

四种策略各保存 8 对/任务，共 40 对。随机选点为 random，$\rho_i$ 最小优先为 near，$B_i=1$ 优先且同类随机为 harm，$B_i=1$ 优先且同类按 $\rho_i$ 排序为 critical。所有已选点使用相同的间隔惩罚。给定提案 $d$，$N$ 为开发集旧成功回合数，$[u]_+=\max(0,u)$，校正为

$$
x^*=\arg\min_x\ \tfrac12\lVert x-d\rVert^2+
\frac{0.1}{N}\sum_{i\in M}
\frac{[-0.75m_i-g_i^\top x]_+}{0.25\max(m_i,10^{-4})}.
$$

**旧退化率**是原本成功的回合中更新后变失败的比例。**旧成功率**统计全部旧起点，包含从失败变成功的回合。以下为先在种子内平均五次提案，再跨六个种子等权平均。

| 环境与策略 | 旧退化率 ↓ | 旧成功率 ↑ | 新成功率 ↑ |
|---|---:|---:|---:|
| CartPole 原提案 | 5.71% | 88.50% | 92.71% |
| CartPole random | 2.07% | 90.04% | 91.25% |
| CartPole near | **1.36%** | 90.27% | 91.51% |
| CartPole harm | 1.90% | 90.66% | 91.20% |
| CartPole critical | 2.20% | 90.00% | 91.15% |
| Point 原提案 | 41.83% | 41.67% | 40.57% |
| Point random | 16.80% | 48.25% | 38.28% |
| Point near | **7.89%** | 48.12% | 37.71% |
| Point harm | 16.64% | 48.65% | 38.02% |
| Point critical | 10.60% | 48.35% | 36.88% |

主比较是 critical 相对 random。Point 旧退化差 −6.20 个百分点 [−7.60, −4.30]，新成功差 −1.41 个百分点 [−3.02, 0.00]，通过预设的平均差判据。CartPole 旧退化差 +0.14 个百分点 [−0.73, 1.13]，未通过。区间均以训练种子为配对单位做 20,000 次 bootstrap。

探索性对照中，Point 的 near 相对 random 旧退化差为 −8.91 个百分点 [−11.14, −6.33]，但原本失败后来成功的回合占全部旧起点的比例从 9.03% 降到 4.48%。两种变化抵消，旧成功率差 −0.12 个百分点 [−1.93, 1.53]。CartPole 的 near 旧退化差为 −0.70 个百分点 [−1.46, 0.10]。下一轮要同时监测这三种变化。

选点和风险排序也有区别。CartPole 的 near 在六个种子合计 240 个槽位中只选到 1 个 $B_i=1$，以有害过零次数给五次提案排序时，六个种子都得到常数分数。Point 的 critical 用每任务 8 个点排序时，六种子平均 Spearman 相关为 0.34，增至 32 个点时为 0.78。每个种子仅有五次提案，排序结果只作线索。

**成本和范围。** 每个槽位按紧凑表示估算为 CartPole 50 字节、Point 44 字节。40 个槽位分别约 2,000 和 1,760 字节。模型、临时梯度、候选池、JSON 开销和获取标签的模拟成本另计。所有选择共享接管标签，六种子共用的标签采集分别耗费 78,457 和 40,891 次物理转移。日志保留最多 32 个点/任务供排序复核，实际校正只取前 8 个。R5 依赖冻结模型和模拟器，尚未检验替代回放或跨阶段记忆老化。

[Point 记录](runs/C12-R5-memory) · [CartPole 记录](runs/C12-R5-cartpole) · [种子 787 重试](runs/C12-R5-cartpole-retry) · [数值求解与重试说明](configs/critical_memory_probe.md#执行补记)

## 下一轮先做什么

**先测一个点能代表多少其他点。** 设 $a_i=-g_i/m_i$，则 $m_i(\theta+x)/m_i=1-a_i^\top x+e_i(x)/m_i$。如果保留的点 $j$ 满足 $a_j^\top x\le 1-\kappa$，且 $\lVert x\rVert\le r$、$|e_i(x)|\le \eta m_i$，那么

$$
\frac{m_i(\theta+x)}{m_i}\ge
\kappa-r\lVert a_i-a_j\rVert-\eta .
$$

所以在 $0\le\eta<\kappa$ 时，若 $\lVert a_i-a_j\rVert<(\kappa-\eta)/r$，点 $i$ 的这对计划也会保持原顺序。这里用到的是固定计划、局部余项界和实际保留的间隔。软惩罚可能违反间隔，其他竞争计划也可能胜出。需要测真实覆盖率和闭环结果。

### 第一步，单种子验证方向覆盖

用 Point 757 作为开发种子。下面的命令只重跑一个模型的五次独立更新，输出写入新目录。完整训练可以等到选点机制验证后再做。

~~~bash
python src/critical_memory_probe.py --family point --seeds 757 --runs scratch-r6
~~~

1. 从 [记忆探针](src/critical_memory_probe.py) 的 archive 函数开始，复用共同候选池。先按完整回合划分选点集和留出集，避免同一轨迹的相邻状态泄漏。保留 random、near、critical 三组。
2. 新增方向覆盖组。每任务先取 $\rho$ 最小的点，之后在最靠近边界的前 $4K$ 个候选里，贪心选与已选集合最近距离最大的 $a_i$，直到选满 $K$。当候选不足就取全部可用点。用 $a_i=-g_i/\max(m_i,10^{-4})$ 防止极小分母，理论检验另用未截断的 $a_i$。只在选点时计算梯度，持久化原始决策对。
3. 对同一批新提案测留出点的真实两计划过零率、被保留点预警的比例、误报率，以及重新规划后的首动作翻转。分开报告 $B_i=1$ 的点。比较 $K=2,8,32$，在每个容量下各组都实际执行校正。先确认 $K=8$ 是否比 near 覆盖更多未保存的危险点，再做多种子。
4. 用 [双向校正](src/critical_signed_continual.py) 的 row_gradients 和 [规划器](src/critical_continual.py) 的 Scene.costs 复算梯度与代价。每次从记忆恢复状态和两条计划，在当前参数重新计算间隔。若原顺序已反转，单独计入失效记忆，用原间隔作尺度并记录修复率。直接剔除会低估遗忘。

### 第二步，五任务累积验证

沿用 R4 的五任务加回访协议。每个任务首次学完就建档，后续阶段只读已存的决策对。把 signed_update 的旧约束采集替换为记忆读取，新任务救回分支、选择器和训练数据保持一致。先固定 48 组普通回放，隔离选点效果，再做去掉普通回放的消融。所有方法共用验证和测试起点。记录额外旧环境调用，尤其是候选选择器仍会执行的旧任务验证。

先用开发种子跑通一条轨迹，再冻结方法和判据，用每环境至少 6 个新训练种子做配对。按相同槽位比较 random、near、方向覆盖，另列完整 R4 双向校正作为成本参照。记录每阶段成功率矩阵、旧退化、新增成功、首次习得、最终五任务均值、五项均达 80% 的种子数、每个任务的记忆字节数和模拟步数。

建议把以下三个判据写入下一轮配置。相对同容量 random，旧退化平均至少降低 1 个百分点且配对区间上限低于零，首次习得平均下降不超过 3 个百分点，最终五任务均值提高且配对区间下限高于零。若只改善旧退化，就把结论限定为保留已成功的行为。若还想主张少量决策对可以替代回放，再单独检验去回放后相对完整 R4 的最终成功率差，预先设定可接受损失。

### 复核 R5 原始记录

复用仓库中的 R4 权重，从各运行目录加载当时的源码。输出放到新目录，避免覆盖已保存的数据。下列命令按原数值求解版本复核成功记录。

~~~bash
python runs/C12-R5-memory/critical_memory_probe.py --family point --runs reproduced-r5/C12-R5-memory
python runs/C12-R5-cartpole/critical_memory_probe.py --family cartpole --seeds 751 757 761 769 773 --runs reproduced-r5/C12-R5-cartpole
python runs/C12-R5-cartpole-retry/critical_memory_probe.py --family cartpole --seeds 787 --runs reproduced-r5/C12-R5-cartpole-retry
python src/summarize_critical_memory.py --runs reproduced-r5 --out reproduced-r5/summary.json
~~~

R1 至 R4 的训练和复验命令分别在 [R1](CARTPOLE-CRITICAL-RESULTS.md#5-复现)、[R2](CARTPOLE-SEARCH-RESULTS.md#7-复现)、[R3/R4](CRITICAL-R3-R4-RESULTS.md#8-复现)。下一轮只需要上述 CPU 检验。视觉输入、未知任务提示、连续动作以及真实机器人都需要另外验证。
