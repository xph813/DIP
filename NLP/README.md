<h1 align="center">
  课程大作业 LaTeX 模板
</h1>

<p align="center">
  Latex Template for Course Report
</p>

## 介绍

- 用于课程大作业/结课汇报的通用简易 LaTeX 模板
- 在[国科大模板](https://github.com/jweihe/UCAS_Latex_Template)的基础上进行了修改

## 模板文件

默认模板文件由以下部分组成：

- `main.tex` 主文件，包含报告正文
- `reference.bib` 参考文献列表
- `Report.cls` 文档格式控制
- `figures` 放置图片的文件夹（可选）

使用时只需要修改 `main.tex` 和 `reference.bib` 即可，论文插图可以放在 `figures` 文件夹下，模板可以自动识别常见的插图文件夹，如 `figures`、`image`、`img` 等。

## 编译方式

使用 XeLaTeX 编译：`xelatex -> bibtex -> xelatex*2`

## 参考

+ [国科大通用课程大作业模板](https://github.com/jweihe/UCAS_Latex_Template)
+ [GBT7714-2015标准下的BibTex样式](https://github.com/zepinglee/gbt7714-bibtex-style)
+ [国科大学位论文LaTeX模板](https://github.com/mohuangrui/ucasthesis)
+ [北京大学课程论文模板](https://www.overleaf.com/latex/templates/bei-jing-da-xue-ke-cheng-lun-wen-mo-ban/yntmqcktrzfh)
