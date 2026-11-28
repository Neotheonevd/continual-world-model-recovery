# S16 三维单立方体的原始模型资格核查

用发布的 Visual OGBench Cube 权重和 swm/OGBCube-v0 仿真，观测只用 RGB。用 OGBench 的原生脚本策略产生可复现的 25 步窗口。按整轨迹分估计五维动作归一化和测试，要求立方体位置改变至少 0.055 米。重放检查起始状态以及目标可执行。

冻结模型和均匀随机共用 50 步时限。冻结每 25 步重规划，300 样本、30 轮。使用环境原生立方体距离门槛。脚本的状态在生成及评分时访问。两个种子各 12 个窗口。先要求冻结达到 40% 且比随机高至少 20 个百分点。该测试用重新生成的脚本数据。最长运行 15 分钟。
S16c replays by restoring MuJoCo integration state within the same task instance. The original sampled geometry is retained during witness verification, random control, and frozen-model control. Record the maximum object-coordinate error over all 25 replayed steps and reject any stored witness that differs by more than 1e-5. Every model still reads only the RGB start and target plus its own candidate actions. Reproduce the deployed model's task budget before attempting continual drift.

S16d uses a full native MjData copy, including derived quantities consumed by the Cartesian controller, because serializing only the integration state did not pass S16c. First measure two seeds and four scenes per seed at 160 candidates and 16 iterations. This is a plumbing qualification and variance remains high. The later performance gate still requires a larger batch and the original planner budget.
