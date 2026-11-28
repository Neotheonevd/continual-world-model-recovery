# 持续学习的世界模型在闭环控制中遗忘了什么？

当世界模型学会新的动力学，再把它用于一个原本能完成的任务时，哪一步可能让系统彻底失去恢复机会？本项目在配对的物理初态中比较开环预测、固定策略接管和真实可恢复性，并检验能否在学习之前预测有害的动作改变。

## 最新论文

- [打开中文论文 PDF](paper/paper-zh.pdf) · [LaTeX 源码](paper/paper-zh.tex)
- [打开英文论文 PDF](paper/paper-en.pdf) · [LaTeX 源码](paper/paper-en.tex)

两版采用 ICML 2027 官方 LaTeX 模板，按相同结构报告理论、实验和局限。完整的阶段推导见[研究问题与理论](CLOSED-LOOP-QUESTION.md)，早期研究分支和文字存档见[研究手稿](DRAFT.md)。[编译方法](paper/README.md) · [ICML 2027 作者指南](https://icml.cc/Conferences/2027/AuthorInstructions)

## 当前证据

- **失去恢复机会可能早于失败。** 视觉 CartPole 中，普通更新后有 73 个初始可行的试次失败，其中 69 个在物理失败前至少两步就已失去全部成功后续。
- **考虑模型更新的方向有预测价值。** 独立物理边界复验中，完整更新的有害首动作翻转预测在固定候选库中 AUROC 为 0.990，允许更新后重新搜索时为 0.903。
- **无动力学提示时的算法优势仍待验证。** 预训练视觉 Reacher 经过三段未知动力学的微调后，新动力学的预测误差下降。旧目标成功数从冻结模型的 35/80 变为 37/80，其中 17 个原本成功的目标变为失败，19 个原本失败的目标变为成功。

![模型互换与首次失去可行后续](analysis/recovery_findings.png)

## 实验与复现

- [闭环与物理可行性实验](RECOVERY-RESULTS.md) · [无提示视觉实验](VISUAL-RESULTS.md) · [标准视觉模型](STANDARD-VISUAL-RESULTS.md)
- [文献地图](LITERATURE.md) · [当前研究状态](STATE.md) · [实验日志](LOG.md)
- [复现入口](REPRODUCE.md) · [存档完整性](analysis/record_check.json)

各实验存档包含预设协议、逐种子配置、源码快照和结果。精确枚举、模拟器成功见证、按有限候选搜索得到的结果均按各自的定义报告。第三方数据、模型权重和运行环境由复现说明中的来源获取。
