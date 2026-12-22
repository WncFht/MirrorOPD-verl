# OPD 平台论文

[三页中文导读](transfer-study/brief.pdf) · [英文主稿](transfer-study/plateaus.pdf) · [两页中文推导](../theory/outcome-response/budget-theory-cn.pdf)

## 当前主稿

[What Plateaus in On-Policy Distillation?](transfer-study/plateaus.pdf) 研究同一个学生跟随不同教师训练后，为什么增加推理时间有时能缩小准确率差距，有时却会扩大差距。正文 8 页，完整 PDF 共 47 页。附录包含消融、反例和证明。[研究导读与证据索引](transfer-study/README.md)按问题列出原始实验和复算表。

- 修改论文从 [plateaus.tex](transfer-study/plateaus.tex) 开始。第 3 节给出教师和来源的交互，第 4 至 5 节分别检验同前缀续写和停笔上界，第 6 节解释训练含义。另见[实验方案与投稿规范](transfer-study/experiments.md)。
- [理论补充](../theory/outcome-response/budget-theory.pdf)单独推导状态访问、训练预算和短时限准确率的关系，附 [LaTeX 源码](../theory/outcome-response/budget-theory.tex)。
- 在 transfer-study 目录分别运行以下命令可重建主稿和中文导读。已有矢量图，编译无需训练或生成回答。

    pdflatex plateaus.tex
    bibtex plateaus
    pdflatex plateaus.tex
    pdflatex plateaus.tex
    tectonic brief.tex

## 早期稿与复算数据

[When Both KLs Fall but Accuracy Stalls in On-Policy Distillation](kl-diagnostics/opd-plateaus.pdf) 是 20 页的 ICML 模板稿，保留同题双向 KL、切换采样来源后再切回、等熵概率交换三组检验。复查这些结果时可查看[复算说明](kl-diagnostics/README.md)、[逐题数据来源](kl-diagnostics/data/inputs.csv)和[论文源码](kl-diagnostics/opd-plateaus.tex)。两份稿件使用的部分训练窗口和评测面板不同，引用数值时请核对对应实验条件。
