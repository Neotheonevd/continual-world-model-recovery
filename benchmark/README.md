# 闭环恢复 Benchmark 数据

`qualification/` 有 100 个新增的原生视觉控制窗口。PushT 以两个分组共 40 条，Reacher 以三个分组共 60 条。每条来自不同源 episode，且与本研究此前用过的评测或训练 episode 不重叠。分组用于资格验证和开发。

每个 `.npz` 中，`episode` 和 `step` 定位源轨迹，`start` 与 `goal` 保存复放所需状态，`commands` 是真实采集的连续动作。`images` 的每一行按同一行 `sizes` 截取为原始目标 RGB 编码。`norm_mean`、`norm_std` 与 `norm_count` 来自各环境的原数据动作标定切分。文件内另有源分片 SHA-256，脚本使用 `numpy.load(..., allow_pickle=False)` 可直接读取。

数据来自以下标注为 MIT 的公开轨迹及转换。此项目保留来源和轨迹编号。 [GalilAI Group PushT](https://huggingface.co/datasets/galilai-group/lewm-pusht) · [LeWM Reacher 原始数据](https://huggingface.co/datasets/quentinll/lewm-reacher) · [Francesco Capuano 的 Lance 转换](https://huggingface.co/datasets/fracapuano/lewm-reacher)

先看 [评测协议](../BENCHMARK-PROTOCOL.md) 和 [场景与数据散列清单](../analysis/benchmark_manifest.json)。各组的真动作见证、随机控制结果与名义冻结模型结果在 [PushT 验收](../runs/S55-pusht-qualification) 和 [Reacher 验收](../runs/S55b-reacher-qualification)。原生控制器复跑时将相应文件放到 `bench/lewm/<task>/qualification_eval/`，调用 [资格验证入口](../src/visual_benchmark_qualification.py)。
