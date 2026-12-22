# 论文写作与投稿指南

本文档整理两部分内容：第一部分为个人 Introduction 写作模板与审稿视角，第二部分为 Zhuang Liu Lab @ Princeton University 的论文写作与投稿指南。

> [!NOTE]
> 两部分在 Related Work 的位置上存在差异：第一部分倾向放在 Introduction 之后、Preliminary 之前（偏向 IEEE Trans.、CCF 会议及 SIAM Journal 的 CS 写法）；第二部分（S.1）默认放在 Conclusion 之前，以保持从 Introduction 到 Method 的叙事连贯。实际写作时按目标刊物与论文叙事需要取舍。

## 目录

- [一、个人经验：Introduction 写作与审稿视角](#一个人经验introduction-写作与审稿视角)
    - [适用范围与章节组织](#适用范围与章节组织)
    - [Introduction 二十句写作模板](#introduction-二十句写作模板)
    - [写作与审稿判断标准](#写作与审稿判断标准)
- [二、Zhuang Liu Lab 论文写作指南（Princeton University）](#二zhuang-liu-lab-论文写作指南princeton-university)
    - [核心原则：读者、核心贡献与证据](#核心原则读者核心贡献与证据)
    - [结构与行文](#结构与行文)
    - [引用与 Related Work](#引用与-related-work)
    - [语言风格与语气](#语言风格与语气)
    - [图表](#图表)
    - [数值与精度](#数值与精度)
    - [术语、缩写与一致性](#术语缩写与一致性)
    - [项目规范、工具与模板](#项目规范工具与模板)
    - [Appendix](#appendix)
    - [LLM 使用](#llm-使用)
    - [会议投稿](#会议投稿)
    - [arXiv 投稿](#arxiv-投稿)
    - [代码发布](#代码发布)
    - [传播（Dissemination）](#传播dissemination)
    - [实用 LaTeX 命令](#实用-latex-命令)

---

## 一、个人经验：Introduction 写作与审稿视角

### 适用范围与章节组织

这一风格面向 IEEE Trans.、CCF 会议及 SIAM Journal，整体偏向 CS 写法。即使研究方向为优化与控制，也将 Introduction、Related work 与 Preliminary 拆分为独立章节（近期五篇论文均采用该结构）。

### Introduction 二十句写作模板

1. **研究对象与作用**：说明研究对象 `xxx is widely used in xxx`，交代其应用价值。
2. **通用问题形式**：给出问题的抽象数学模型，`which is commonly formulated as xxxx`。
3. **模型解释**：说明该模型中各要素的含义。
4. **通用求解方法**：介绍该模型的常见求解方式（例如优化模型的一阶算法或二阶算法，通常可概括为一个迭代式）。
5. **代表分支（一阶）**：一阶算法利用梯度信息确定下降方向。
6. **代表分支（二阶）**：二阶算法利用曲率信息。
7. **代表分支（非光滑）**：针对非光滑问题，一阶有近端梯度法，二阶有半光滑牛顿法。
8. **代表分支（零阶）**：此外还有 gradient-free 的零阶方法。
9. **总结共性**：概括现有方法的共同特征。
10. **痛点分析（共 4 句，第 10–13 句）**：以 `However` 转折，逐句分析现有分支的局限（例如一阶方法慢且易震荡，二阶方法快但曲率难求）。
11. **痛点展开**：继续剖析关键瓶颈。
12. **痛点展开**：补充其余代表性分支的代价或限制。
13. **痛点收束**：点明亟待解决的核心矛盾。
14. **核心 Insight**：提出突破思路（例如以 BB 方法为例：如果能用一阶的迭代速度搭配二阶的收敛速度，就能兼顾效率与收敛性）。
15. **核心方法总结**：用 `Thus we present xxx for xxx which combined xxx with xxx achieve xxx.` 概括提出的方法及其效果。
16. **具体思路（共 3 句，第 16–18 句）**：交代关键技术步骤（例如如何估计牛顿步），说明先做什么、后做什么。
17. **步骤展开**：继续说明核心模块之间的衔接。
18. **理论结果概述**：交代最终证明了什么性质。
19. **主要贡献**：用 `The main contribution of this work are as follows` 分点列出，一般只写两条（即使三四十页的论文，核心贡献通常也就两条）：
    - 提出了什么方法，解决了什么问题；
    - 证明了什么理论性质，提供了什么保障。
20. **全文组织结构**：概述各章节安排（一般为 Sec. 2 梳理相关工作，Sec. 3 介绍预备知识，Sec. 4 方法设计，Sec. 5 理论分析，Sec. 6 数值实验，Sec. 7 总结与展望）。

### 写作与审稿判断标准

从作者与读者的角度判断一篇论文的 Introduction 水平，主要看以下五个维度：

- **问题定义与边界（第 2 句）**：定义是否清晰，是否限定了研究边界。研究凸优化时，不能在第 2 句把问题定义成非凸形式。
- **发展脉络与切入视角**：体现对本领域的了解程度。从 optimization 角度切入还是从 machine learning 角度切入，脉络组织会有明显差异。
- **问题抽象程度**：避免“报菜名”式的罗列（如“xxx 从 xx 角度研究了 xxx，xx 又用另一个方法研究了 xx”），这种写法会拉低审稿印象；应“快、准、狠、全”地概括研究范式并梳理脉络。
- **方法 Insight 与启发价值**：是否清晰体现了核心 insight，以及是否具有推广启发价值。以 BB 方法为例，其核心价值在于“用一阶信息估计二阶信息以提高收敛速率”，由此可以启发一大批下游估计方法。
- **技术路线与 Claim 尺度**：检查后续具体做法是否合理，贡献是否 overclaim（例如仅在特定 assumption 下证明收敛，却直接写成证明了一般意义下的收敛）。

---

## 二、Zhuang Liu Lab 论文写作指南（Princeton University）

好的写作能让论文的贡献更清晰地传达给学术社区，对成果传播的效果差异往往很大。项目已投入数月心血，花时间按本指南打磨写作质量是值得的。

1. 请在开始写作前通读本指南，争取一次做对。
2. 即使已有完整初稿，根据以往学生经验，达到所有要求至少需要 **5 天的全职工作量**。请逐条对照，尽早开始。

### 核心原则：读者、核心贡献与证据

- **G.1 始终记住你是在为读者写作，不是为自己写。** 这是总指导原则：让读者感到舒适，尽可能轻松地理解论文内容。后续大部分要求都服务于这一目标。直接推论：
    - 不要使用专业术语或引入新术语，除非*绝对*必要。新术语会迫使读者反复解码；大多数好论文只引入一个新术语（如 Transformer、ResNet）。
- **G.2 务必非常清楚地说明你最重要的贡献是什么。** 明确、简洁地表达，不要让读者猜测或自行解析。核心贡献通常应能用 2–3 句话说清。不一定需要在 Introduction 末尾列贡献清单，但要在 Abstract 和 Introduction 中以明确、有结构的方式讨论，并在文中其他位置多次重述或换述。
- **G.3 确保大部分实验用于支撑核心贡献，而非其他“有趣”的分析或现象。** 实验必须足够有力，足以支撑核心 claims，通常需要覆盖多种数据集或设置，并与所有关键 baseline 对比。
- **G.4 不要 overclaim。** 学术界接受“较小”的贡献，但不接受夸大的 claims。不确定时倾向严谨，必要时为结论加上适当的限定条件。
- **G.5 为核心贡献部分留足篇幅和细节。** 无论核心贡献是方法、benchmark 构建过程还是实验分析，对应 section/subsection 都应有充分的篇幅与细节——除非你想强调的是“做得很少”（简洁性）。

### 结构与行文

- **S.1 默认把 Related Work 放在 Conclusion 之前**，而不是 Introduction 之后。这样能保留从 Introduction 到 Method 的 motivation flow，不打断叙事。只有确实需要 Related Work 来交代读者必须先了解的背景时，才把它放在 Introduction 之后（且这类背景通常可以直接放进 Introduction）。示例参考 [ConvNeXt](https://arxiv.org/abs/2201.03545)。
- **S.2 控制段落长度。** 大多数段落应为 5–8 行（不含引用），9 行接近上限。每段围绕一个要点，读者应能轻松用一句话概括；做不到则拆分。少于 3 行的段落合并到其他段落。
- **S.3 Abstract 不要太长。** 单栏格式最多 15–17 行。[参考论文](https://arxiv.org/pdf/2403.08632) 的 Abstract 只有 10 行。
- **S.4 简短标题与层级限制。** Section/subsection 标题控制在 1–4 个词，不要使用 subsubsection。如果需要总结性句子，写在正文开头（可加粗），不要放在标题里。
- **S.5 现阶段不要过度压缩。** 在最后 _24_ 小时之前不要担心 9 页限制，先确保版面美观、不拥挤、阅读无压力。
- **S.6 不要在 Introduction 中放方法层面的细节。** Introduction 应传达高层次的问题、动机和贡献。具体使用的数据版本、工具和超参数属于方法部分。如果读者需要后文才介绍的背景才能理解 Introduction 中的某个表述，将其移到后面。
- **S.7 使用具体、有吸引力的 section 标题，避免笼统的单词标签。** “Analysis”“Applications”“Interpretability”等标题模糊且不好记。如果一个 section 有核心问题或发现，直接用它作标题（例如用“Where Is the Signal?”代替“Interpretability”，用“Grounding Agent Reviews”代替“Applications”）。问句式标题对分析 section 尤其有效。
- **S.8 Conclusion 必须超越 Abstract。** 可以简要重述关键结果，但必须包含 Abstract 中没有的 implications、interpretation 或前瞻性讨论；仅复述 Abstract 是浪费空间。可考虑使用“Conclusion and Discussion”作为标题，自然引导更深入的思考。
- **S.9 避免孤行溢出（widow）。** 不要让上一节的单独一行文字溢出到下一页；通过改写收回来，或把更多文字推过去。
- **S.10 多展示 failure cases**，尤其是 VLM、VQA 和 generation 类工作。可放在 Appendix，空间允许时也可放正文。展示失败案例能提高论文可信度，方便读者了解模型的真实表现；只展示成功案例反而显得不可信。
- **S.11 不要有只包含一个 subsection 的 section。** 单个 subsection 没有划分意义；要么去掉该 subsection 标题直接合并进 section，要么至少再增加一个 subsection。

### 引用与 Related Work

- **C.1 确保引用精准，正确区分 `\citet` 与 `\citep`。** 所引文献应与当前陈述直接相关，且比未引用的文献更相关。
    - `\citep`：引用不是句子成分。例如 `...as shown in prior work \citep{tong2024}` 渲染为 `...as shown in prior work (Tong et al., 2024)`。
    - `\citet`：引用是句子成分。例如 `\citet{tong2024} show that...` 渲染为 `Tong et al. (2024) show that...`。
    - 简单测试：去掉引用后句子语法仍完整，用 `\citep`；去掉后句子不通，用 `\citet`。
    - 多篇引用按时间顺序排列（如 `A et al. 2023; B et al. 2025`）。
- **C.2** Related Work 用 `\paragraph{}` 设置话题标题，不要用 subsection。
- **C.3** 保持健康的引用密度，不要过多或过少，也不要局部过密、局部过疏。
- **C.4 引用格式参考[这篇论文](https://arxiv.org/pdf/2403.08632)：**
    - CVPR、ICML 等会议只用 4 字母缩写，不写全称。
    - 所有条目删除 page/volume 等信息。
    - 会议论文用 `@inproceedings`，arXiv 用 `@article`。
    - 检查是否有正式发表版本；若有，`.bib` 中使用正式发表版本而非 arXiv 版本。
    - 优先从 Google Scholar 获取 BibTeX entry（最接近目标格式），再按上述规则修改；避免直接从 arXiv 或 Semantic Scholar 复制（格式不统一）。
- **C.5** 格式不确定时参考[这篇论文](https://arxiv.org/pdf/2403.08632)。引用颜色使用柔和色调（不要红色、粉色或浅绿色），可直接从该论文的 arXiv LaTeX 源文件取蓝色配色。
- **C.6** 确保引用和正文之间有空格（即使留意过也容易遗漏）。
- **C.7** Related Work 不要太长。通常 2–3 个扎实的段落（每段 6–8 行，不含引用）即可，4 个段落基本是上限。
- **C.8** 设置合适的段落间距，不要太远也不要太近。
- **C.9** 确保 `\textbf{}` 段落标题的大小写格式全文一致。
- **C.10** 确保参考文献有 60+ 条；视研究话题而定，主流领域 90+ 条很常见。
- **C.11 不要有重复的参考文献条目**（比想象中更容易出现）。
- **C.12** 确保引用了正确的论文（同名论文如 XXGPT 可能是完全不同的工作）。
- **C.13 确保每条引用的参考文献都真实存在。** `.bib` 中的每个条目必须对应真实、已发表或公开可用的论文，核实标题、作者和年份，不要未经核实直接使用 LLM 生成的 BibTeX。错误作者、虚构标题或不存在的论文属于严重错误，会损害可信度。

### 语言风格与语气

- **L.1 精简不损失含义的冗余表达。** 例如：`xx is a method that does ...` 改为 `xx does ...`。
- **L.2** 避免 AI 味重的套话词汇（如 `delve`），改用平实、具体的词。
- **L.3** 长短句混合使用。不要过度使用 `which`、`that`、`and` 以及 `xxing`（如 `highlighting`、`demonstrating`），必要时另起一句。
- **L.4** 每个 section 内统一使用一般现在时。Related Work 可用过去时（也可用一般现在时）。
- **L.5** 不要用主观褒义词自夸贡献（如 `novel`、`critical`、`great`），这些词不会提升读者评价；适用时可用 `new`、`comprehensive` 等中性词。
- **L.6** 避免不必要的加粗和首字母大写，过多大写字母会显得杂乱。例如 `-` 或 `:` 后面通常不需要大写。
- **L.7** 不要使用缩写形式（如 `isn't` 改为 `is not`，`don't` 改为 `do not`）。
- **L.8** 在浏览器安装 Grammarly 扩展，确保它在 Overleaf 上正常检查语法与拼写。
- **L.9 控制破折号数量。** 除非绝对必要，论文中不要出现超过少量的破折号（`---`、`--`、`-`）；如果 AI 生成了破折号，务必删除。
- **L.10 不要在没有引用的情况下声称“commonly assumed”或“widely believed”。** Reviewer 随时可能追问是谁 assumed。要么补充确立该假设的引用，要么改写说法（例如不写 `substantially more than commonly assumed`，而写 `a substantial portion of X is recoverable`）。

### 图表

图表单独成篇，请参考 [Figure & Table Guide](https://github.com/zlab-princeton-internal/figure-guide)，涵盖字体、格式、视觉风格、排版和 plot 规范。

### 数值与精度

- **N.1** 使用合适的精度。绝大多数情况下 `81.23%` 没必要，写 `81.2%` 即可。
- **N.2** 数字放在数学环境中（`$82.8$`）或不放（`82.8`），择一并保持全文一致。

### 术语、缩写与一致性

- **T.1** 缩写首次出现时必须写出全称，不要假设读者已知（除非该缩写紧跟对特定前作的引用）。
- **T.2** 正确使用 `i.e.` 和 `e.g.`。
- **T.3 保持全文写法一致：**
    - `e.g.` 是否斜体，全文统一。
    - 不要交替使用短破折号和长破折号。
    - 不要一处写 `GPT-5-thinking`，另一处写 `GPT-5 (thinking)`。

### 项目规范、工具与模板

- **P.1** 使用[该 Colab 模板](https://colab.research.google.com/drive/1qNRjVUKKWr_9oKR1StkBW4ojTWewuq2W?usp=sharing)制作图表，注意其刻度、字号、网格与图例方式；颜色可按需更改。
- **P.2** 使用 Dropbox 桌面版将 Overleaf 与 Dropbox 同步，便于更新图片并在 Overleaf 宕机时作为备份。
- **P.3** 使用单个 `.tex` 文件（不要拆分为 `abstract.tex`、`intro.tex` 等），以便 Overleaf 搜索覆盖全文；删除所有旧的、未使用的 `.tex` 文件，避免混淆协作者。
- **P.4** 方法名和缩写名定义成 LaTeX command，便于后续统一修改。
- **P.5 根目录只保留一个 `.tex` 文件，命名为 `main.tex`。** 不要散放多个版本（如 `paper_v2.tex`、`submission_icml.tex`、`old_draft.tex`）。针对不同会议的版本，只保留当前活跃版本作为 `main.tex`，旧版本本地备份后从 Overleaf 删除。
- **P.6 清理过时文件。** 旧图片、未使用的 `.bib` 文件、历史投稿版本、`rebuttal.tex` 等应在分享或投稿前从 Overleaf 项目移除；需要保留的先本地备份再删除。

### Appendix

- **AP.1 对 Appendix 采用与正文相同的写作和排版标准。** 本指南中关于排版、图表、格式和段落结构的所有规则同样适用。
- **AP.2 如果 Appendix 较长（> 5 页），在开头添加目录。** 使用 `\minitoc` 或配合 `\hyperref` 的手动列表链接到各 appendix section。
- **AP.3** 不要出现一页只有一个小图、上下大片空白的情况；与其他图合并、补充文字，或调整尺寸以填充空间。
- **AP.4** 不要在图周围留出过多空白，合理调整大小和位置以自然填充页面。
- **AP.5** 统一段落格式。在“加粗标题后另起一行”与“加粗标题接在同一行”之间选一种，全程保持一致。
- **AP.6 Appendix 的段落不能全是 1–3 行。** 将相关内容合并为实质性段落（可以比正文略短，但仍应成段）。
- **AP.7 考虑在 section 边界使用 `\newpage` 隔离排版影响。** 图表密集的 Appendix 中移动一张图常引发后续页面连锁位移，`\newpage` 可隔离影响；但若会导致前一页超过一半空白，则不要使用。

### LLM 使用

> _本节原始编号为 `G.0–G.5`，与“核心原则”中的 `G.1–G.5` 各自独立。_

- **G.0** 不要直接复制粘贴 LLM 输出的整段文字，只采纳合理建议。
- **G.1** 采纳 LLM 建议时保持判断力和鉴别力。
- **G.2** 将 PDF 和 `.tex` 文件同时发给 GPT，至少使用以下 prompt：`"Please find all grammar/punctuation errors, typos, and inconsistencies. Go through the paper very carefully."` Claude Code 和 Codex 同样擅长此任务。
- **G.3** 交叉使用多个 LLM（GPT-Pro、GPT-Thinking、GPT-instant、Gemini-Pro、Gemini-Thinking、Gemini-Fast、Claude 等）。对于 GPT-Pro 等强模型，可开新对话迭代运行——第 2、3 次检查常会发现新问题。
- **G.4** 逐段发送（包括所有 caption 和 Appendix），至少使用以下 prompt：`"Please propose revision suggestions minimally/only when very necessary"`。
- **G.5** 将 PDF 和 `.tex` 文件同时发给 GPT，并附上本写作指南全文，要求模型：`"check the paper carefully with this requirement document, item by item"`。

### 会议投稿

- **SUB.1** 杜绝任何语法、拼写错误与 typo，**尤其包括 caption**（caption 对读者非常重要，且常有最后时刻修改，编辑后须再次检查）。时间允许时分别用 Grammarly、ChatGPT 和 Gemini 各检查一遍。
- **SUB.2** 消除段落末尾只有 1–3 个词的短行，通过略微压缩段落调整。
- **SUB.3** 将每张图/表放在最易阅读的位置，结合描述它的正文位置摆放，通常紧接在对应实验设置的文字下方。
- **SUB.4** 检查 Appendix 是否遗漏；任何 section/subsection 都不能只有一个图表而没有文字描述。
- **SUB.5** 正文长度*恰好*为会议要求的 8/9 页，不多一行也不少一行。
- **SUB.6** 确保 OpenReview 上的 abstract 为最新版本，而非注册论文时的旧版。
- **SUB.7** 清除 OpenReview abstract 中的 LaTeX 命令（如 `\citet{}`、`\emph{}`、`\methodname{}`）。
- **SUB.8** 清除 PDF 上作者的所有批注。
- **SUB.9** 确保在截止时间前 30 分钟提交一个 8/9 页的版本到 OpenReview。

### arXiv 投稿

- **A.1** 与合作者/PI 确认最适合作为 arXiv 主类别和交叉类别的分类（如 `cs.CV`、`cs.LG`、`cs.CL`）。
- **A.2** 确保 arXiv abstract 页面与 PDF abstract 同步（后者常有最后时刻改动），并检查数学符号、引用和链接是否正常显示。
- **A.3** 若论文已被会议录用/接收，在 arXiv abstract 页面的 comment 中注明。
- **A.4** 使用 Overleaf 的“submit to arXiv”功能。若首次提交 arXiv，先向合作者咨询；确实不确定时，请合作者代为提交。
- **A.5** 注意 arXiv 每日提交截止时间为美东时间下午 2 点，论文约在美东时间晚上 9 点上线并生成链接。
- **A.6 注意论文上 arXiv 后完整 LaTeX 源码将公开可见。** 提交前从 Overleaf 移除所有不必要文件和未使用的图片/PDF（如 `rebuttal.tex`），并删除 `main.tex` 中的所有 LaTeX 注释。
- **A.7** 大多数论文会在实验室 GitHub 和 HuggingFace 账号下发布代码和模型，详情联系 PI。
- **A.8** Appendix 开头使用 `\section*{\Large Appendix}`，不要称之为“supplementary materials”。

### 代码发布

> _本节原始编号为 `C.1–C.6`，与“引用与 Related Work”中的 `C.1–C.13` 各自独立。_

- **C.1** 确保仓库链接可点击，README 使用正确的 Markdown 格式。
- **C.2** 论文接收后补充会议信息。
- **C.3** 包含论文标题、机构、作者、arXiv 链接、license、致谢和 BibTeX 引用。
- **C.4** 在 README 主页给出最重要代码的运行命令。
- **C.5** 使用 Claude Code 优化代码文件组织、命名和 repo 命名。
- **C.6** 使用 Claude Code 优化 README 结构。

### 传播（Dissemination）

这一环节非常重要：越来越多人先读论文之外的材料，而不是论文本身。论文公开时（arXiv 发布 / 录用），准备好以下材料以触达更多读者。_（example 待补充。）_

- **D.1 GitHub 代码发布**：在实验室账号下发布代码和模型（详见上方“代码发布”）。
- **D.2 Twitter/X thread**：用 [Typefully](https://typefully.com/) 起草；发布前请**合作者**（及 PI）审核；第一条配论文截图（如首页）。
- **D.3 LinkedIn post**：发布一条介绍工作的 post；若没有 LinkedIn 账号，发给 PI 代为 repost。
- **D.4 Project website 或 blog**：制作 project website、blog，或两者兼做；如果只做一个，通常 **blog** 效果更好。
- **D.5 Presentation video**：用 PowerPoint 录制约 5 分钟的 slides 讲解并上传 YouTube，普遍适合大多数论文。视项目类型也可制作广告级、高质量的 **marketing video**。
- **D.6 Talks**：接受 invited talks，并主动争取在 seminar、reading group 等场合介绍工作。

### 实用 LaTeX 命令

```latex
% 设置段落缩进（注：原文此处末尾缺少闭合 }，使用前请按需补齐完整定义）
\renewcommand{\paragraph}[1]{\vspace{1.25mm}

% 设置链接与引用颜色
\definecolor{citecolor}{HTML}{0071BC} % 引用链接
\definecolor{linkcolor}{HTML}{ED1C24} % 内部链接（ref、TOC 等）
\usepackage[pagebackref=false, breaklinks=true, colorlinks,
            citecolor=citecolor, linkcolor=linkcolor, bookmarks=false]{hyperref}

% URL 自动换行
\usepackage{url}
\def\UrlBreaks{\do\/\do-}

% 作者批注示例
\newcommand{\ab}[1]{{\color{orange}[AB: #1]}}
```
