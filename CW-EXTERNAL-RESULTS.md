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

完整结果的审计会检查每种子 500 个评测点、正式任务顺序和同反馈分组的参数哈希，并计算配对区间。 [审计代码](src/cw_metrics.py)
