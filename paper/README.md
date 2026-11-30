# 双语研究初稿

两版共享参考文献、模板和图表数据。当前采用 ICML 工作版式，投稿会议待定。中文版使用 XeLaTeX、CTeX 和 Fandol 字体。

两版正文按可恢复性基准与恢复约束更新算法展开。图 1 用五类冻结场景、配对接管、参数修正和独立 Hammer 结果介绍两部分贡献。附录提供推导、复现细节和探索性适配器标定图。

- [中文 PDF](paper-zh.pdf) · [LaTeX](paper-zh.tex)
- [English PDF](paper-en.pdf) · [LaTeX](paper-en.tex)

## 编译

在此目录下运行以下命令。Tectonic 会执行交叉引用和 BibTeX 所需的编译轮次。也可用 `latexmk -xelatex` 编译。

```sh
tectonic --outdir . paper-en.tex
tectonic --outdir . paper-zh.tex
```

主图是从实验存档绘制的矢量图。在仓库根目录运行 `python analysis/summarize_recovery.py` 更新图的输入，再运行 `python analysis/recovery_figure.py --paper-font <支持简体中文的字体文件>`。

PushT 的矢量图使用 `python analysis/pusht_figure.py --chinese-font <支持简体中文的字体文件>` 生成。

安装 MuJoCo 和 Matplotlib 后运行 `python analysis/pusht_story_figure.py` 生成总览与终局对照图。总览上方由 `analysis/benchmark_overview_scenes.py` 对 `benchmark/v1/` 中每类任务的冻结状态作示意渲染。PushT 接管结果来自 `analysis/pusht_story/record.json`，Hammer 接管计数及终局区间来自 `analysis/cw3_before_after_takeover.json` 与 `analysis/cw3_late_projection_holdout.json`。

持续 PushT 先运行 `python analysis/summarize_pusht.py`，再用 `python analysis/pusht_continual_figure.py --chinese-font <字体文件>` 生成配对接管和保持图。

`icml2027.sty` 和 `icml2027.bst` 来自会议官方样式包。英文稿按主会匿名评审版式排版，中文稿供内部审阅。两版均保留影响声明与 AI 使用声明。 [官方格式示例](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf)
