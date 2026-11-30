# 双语研究初稿

两版共享参考文献、模板和图表数据。当前采用 ICML 工作版式，投稿会议待定。中文版使用 XeLaTeX、CTeX 和 Fandol 字体。

两版正文采用相同的结构和主要实验数据。图 1 将同一 PushT 试次的配对接管和独立 Hammer 接管曲线并列。附录提供推导、复现细节和适配器标定的算法图。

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

运行 `python analysis/pusht_story_figure.py` 生成两版共用的图 1。画面来自 `analysis/pusht_story/`，可根据该目录的 `record.json` 用 `src/pusht_story.py` 重放。右侧曲线读取 `analysis/cw3_before_after_takeover.json` 中的配对成功计数。

持续 PushT 先运行 `python analysis/summarize_pusht.py`，再用 `python analysis/pusht_continual_figure.py --chinese-font <字体文件>` 生成配对接管和保持图。

`icml2027.sty` 和 `icml2027.bst` 来自会议官方样式包。英文稿按主会匿名评审版式排版，中文稿供内部审阅。两版均保留影响声明与 AI 使用声明。 [官方格式示例](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf)
