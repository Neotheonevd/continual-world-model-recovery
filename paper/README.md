# 双语研究初稿

两版共享参考文献、模板和图表数据。当前采用 ICML 工作版式，投稿会议待定。中文版使用 XeLaTeX、CTeX 和 Fandol 字体。

正文从同一个推块例子说明研究问题，完整定义、推导与复现细节放在附录。改写时参考了 CCFA-Skills 对主线、段落和读者路径的检查。会议格式以 ICML 官方模板与当年作者指南为准。 [CCFA-Skills 写作主线](https://github.com/mikubaka88/CCFA-Skills/blob/main/ccf-paper-writer/references/storyline-blueprint.md)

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

图 1 的真实画面在 `analysis/pusht_story/`。可用 `python analysis/pusht_story_figure.py --chinese-font <字体文件>` 重绘版式，并按该目录的 `record.json` 用 `src/pusht_story.py` 重放模拟器。

持续 PushT 先运行 `python analysis/summarize_pusht.py`，再用 `python analysis/pusht_continual_figure.py --chinese-font <字体文件>` 生成配对接管和保持图。

`icml2027.sty` 和 `icml2027.bst` 来自会议官方样式包。两份工作稿使用匿名版式，页脚说明为私密研究稿。 [作者指南](https://icml.cc/Conferences/2027/AuthorInstructions) · [样式包](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)
