# KGC：面向可信知识图谱构建的 OpenIE 与事实校验框架

## 3 Methods

### 3.1 Problem Formulation

本文研究的目标不是构建一个单独的 OpenIE 抽取器，而是构建一个能够面向可信知识图谱写回的开放信息抽取与事实校验框架。给定输入语料 \(\mathcal{D}=\{x_i\}_{i=1}^{N}\)，系统需要从每个句子或文本片段 \(x_i\) 中产生候选事实三元组 \(c=(s,r,o)\)，其中 \(s\)、\(r\)、\(o\) 分别表示 subject、relation 和 object 的词面跨度或规范化表示。与只输出 ranked tuple list 的传统 OpenIE 系统不同，KGC 进一步为每个候选事实估计多证据置信度，并将候选划分为 `accept`、`correct/revise`、`abstain` 和 `reject` 四类决策。只有高置信 `accept` 事实会写入 trusted KG；需要修正的候选进入二次复核；证据不足或存在明显反驳信号的候选不会直接进入可信图谱。

这一设定服务于两个互相关联的目标。第一，系统需要在 CaRB、OIE2016 和 Re-OIE2016 等 OpenIE benchmark 上保持可比的词面抽取能力，因此输出必须能够被官方 scorer 按原始 surface triple 评测。第二，系统需要在下游问答和事实验证任务中提供稳定、可追溯的结构化证据，因此写入 KG 的事实需要经过更严格的校准、风险控制和规范化。KGC 将这两个目标显式分离：OpenIE 官方导出优先保留复核前的 surface triple，而 KG 内部写回使用复核后的规范化 triple。这样既避免 schema 化关系损伤官方词面匹配，又能在 trusted KG 内部保持实体和关系表达的一致性。

### 3.2 Overall Architecture

KGC 默认方法由四个阶段组成。Stage 1 负责候选生成，当前主实验使用 `StructuredTupleExtractor` 作为稳定主干抽取器，并使用 `LLMExtractor` 作为 one-shot 辅助候选源。Stage 2 将每个候选映射为统一的 `EvidenceVector`，综合原句支持、类型合理性、抽取器一致性、tuple 边界质量、precision risk 和图一致性等证据，得到 raw score。Stage 3 对 raw score 做校准和风险控制；落入 `correct/revise` 桶的候选会进一步进入 `CorrectDecisionReviewer`，由真实 LLM API 进行二次判断和可能的三元组规范化。Stage 4 将 accepted facts 写入 `KnowledgeGraphBuilder`，并针对官方 OpenIE scorer 生成 benchmark-aware export。

主三数据集的默认 profile 刻意关闭 clause decomposition、coreference rewriting、fallback LLM、grounded LLM、entity enrichment 和 relation canonicalization。这样做的目的不是穷尽所有可能增强模块，而是让主实验集中比较三个核心因素：结构化主干抽取、one-shot LLM 辅助候选，以及统一 trusted-KG 后端。对于 CaRB，系统使用 `carb_balanced_v1` structured mode 和 `carb_core_oneshot_v1` prompt variant，并将单样本候选上限设为 5；对于 OIE2016 和 Re-OIE2016，系统使用 `oie_coverage_v1` structured mode 和 `generic_oneshot_v1` prompt variant，并将候选上限设为 4。该设置在 precision 与 recall 之间采取保守平衡，避免 LLM 候选过量进入后端造成官方 PR 曲线噪声上升。

### 3.3 Candidate Generation

`StructuredTupleExtractor` 是默认 pipeline 的主抽取器。它通过规则化谓词窗口、显式边界控制和句法启发式生成候选三元组。对于每个输入句子，抽取器先定位可能的关系谓词，再向左右扩展 subject 和 object 的词面边界；边界扩展过程中会控制介词短语、从句、并列结构和标点片段对 argument span 的影响。与纯 LLM 抽取相比，这一路径的优势是输出格式稳定、候选数量可控，并且对官方 OpenIE scorer 需要的 surface span 更友好。其不足是面对开放域长尾关系、隐式谓词或复杂修饰结构时容易漏掉事实。

为弥补结构化规则的 recall 缺口，KGC 引入 `LLMExtractor` 作为 one-shot 辅助候选源。LLM 并不替代结构化主干，而是作为补充前端，与结构化抽取结果一起进入后端评分。one-shot prompt 用一个少量示例约束输出形态，使模型返回接近 OpenIE 格式的 subject-relation-object 候选。由于 LLM 候选可能包含过度概括、关系 schema 化或 argument 边界漂移，后续 Stage 2/3 不直接信任其输出，而是将来源、抽取置信度和风险特征一起编码到 evidence vector 中。

来自不同前端的候选会通过近似三元组 key 合并。系统优先保留词面边界质量更高、抽取置信度更高且来源更可靠的候选，同时记录抽取器一致性。若结构化抽取器和 LLM 辅助源生成高度重合的三元组，则该候选会获得更强的一致性证据；若 LLM 单独产生候选，则候选仍可被保留，但会在后续评分中受到 source risk 和 precision risk 的约束。该设计使 KGC 能够吸收不同抽取前端，同时避免将前端分数直接等同于可信事实概率。

### 3.4 Multi-Evidence Scoring

Stage 2 的核心是将候选 \(c\) 表示为 `EvidenceVector`。该向量覆盖六类主要证据。第一类是原句词面支持与反驳信号，衡量候选 subject、relation 和 object 是否能在输入句中找到足够的 lexical support，以及候选是否引入原句没有表达的事实。第二类是类型、domain/range 合理性，例如人物、地点、组织、时间表达是否与关系预期一致。第三类是抽取器一致性，包括候选是否来自结构化主干、是否得到 LLM 辅助源支持、以及不同前端是否产生相近三元组。第四类是 tuple style 与边界质量，主要惩罚过长 object、空泛关系、关系边界包含 argument 内容、或 argument span 包含明显多余修饰语的情况。第五类是 precision risk 特征，用于识别 LLM hallucination、generic relation、低信息谓词和过度规范化风险。第六类是图一致性与功能关系冲突，例如 `birth_place`、`capital_of`、`ceo_of` 等关系在 KG 中可能具有功能性约束，若新候选与已有高置信事实冲突，则会触发 contradiction signal。

证据融合模块输出 raw score，用作后续校准和决策的统一输入。可以将其抽象为

\[
p_{\mathrm{raw}}(c)=\sigma(\mathbf{w}^{\top}\mathbf{e}(c)+b),
\]

其中 \(\mathbf{e}(c)\) 是候选的 evidence vector，\(\mathbf{w}\) 是证据权重，\(b\) 是偏置项，\(\sigma\) 是 sigmoid 函数。当前实验中，权重体现了一个面向可信写回的先验：原句支持、边界质量和抽取器一致性提升候选分数；反驳信号、功能关系冲突、generic relation 和低质量 LLM 来源降低候选分数。由于 Stage 2 不依赖某一个具体抽取器，它既可以处理 KGC 默认的 structured + LLM-aux 候选，也可以处理外部前端或消融实验中的候选输出。

### 3.5 Calibration, Review, and Risk Control

Stage 3 将 raw score 转换为风险可控的决策。系统采用双阈值机制：高于上阈值的候选进入 `accept`，可写入 trusted KG；位于上下阈值之间的候选进入 `correct/revise`，表示候选可能成立但需要边界、关系或事实层面的复核；低于下阈值且没有强支持的候选进入 `abstain`；具有明显反驳、冲突或不可信模式的候选进入 `reject`。与单阈值过滤相比，双阈值机制保留了中间不确定区域，使系统能够在召回潜在正确事实和控制 KG 污染之间取得更稳定的平衡。

最新实现进一步启用了真实 API 的 `CorrectDecisionReviewer`。Reviewer 对 `correct/revise` 候选批量返回 `decision`、规范化后的 `subject`、`relation`、`object`、`confidence` 和 `reason`。当 reviewer 判断候选可接受，且返回的规范化三元组与原句或原候选具有足够词面重合时，系统会更新候选并提升其 confidence；若规范化结果过度偏离原句，系统会保留原 surface triple，并记录 `normalization_skipped`。这一安全检查非常关键，因为 LLM reviewer 有能力将关系改写为更规范的 schema 形式，例如将 `were_charged_with` 简化为 `charged_with`，但这种改写虽然有利于 KG 归一化，却可能损伤 OpenIE scorer 的词面匹配。

因此，KGC 在输出层采用双口径策略。trusted KG 写回使用二审后的规范化事实，以获得更一致的图结构；CaRB、OIE2016 和 Re-OIE2016 的官方导出使用复核前的 surface triple，以保持与 benchmark 标注风格的一致性。未被提升为 `accept` 的 `correct/revise` 候选不会直接写入 trusted KG，而是保留在低置信输出中，供错误分析、人工复核或后续模型改进使用。

## 4 Experiments

### 4.1 Experimental Setup

主实验集中在三个全量 OpenIE 数据集：CaRB、OIE2016 和 Re-OIE2016。CaRB 包含 628 个样本，使用官方 CaRB scorer；OIE2016 包含 591 个样本，使用 Span-OIE official scorer 和 old gold；Re-OIE2016 包含 580 个样本，使用 Span-OIE official scorer 和 new gold。LSOIE `wiki_test` 包含 2208 个样本，但它采用 exact tuple matching，指标严格程度与 CaRB/OIE2016/Re-OIE2016 的 PR scorer 不同，因此本文仅将其作为补充实验，不与主三数据集横向混排。

所有主结果均基于真实 API 二审设置。KGC Default 的完整配置为 `StructuredTupleExtractor` 主干、`LLMExtractor` one-shot 辅助候选、Stage 2/3/4 trusted-KG 后端，以及 `CorrectDecisionReviewer` 二次复核。为了区分端到端框架收益与单一前端收益，实验还报告五个同口径对比方法。`StructuredTupleExtractor only` 仅运行结构化规则和谓词窗口抽取器，关闭 LLM 辅助、fallback、预处理和 trusted-KG 后端。`LLMExtractor zero-shot only` 仅运行 `default` prompt，不接结构化抽取器和 trusted-KG 后端。`LLMExtractor one-shot only` 仅运行 `generic_oneshot_v1` prompt。`EDC-style extractor only` 和 `CoDe-KG-style extractor only` 是仓库内根据相应风格复现的抽取前端，用于工程对比；它们不应被表述为原论文官方模型结果。

官方导出口径随数据集略有差异。CaRB 使用 `accept_correct` decision filter、raw confidence、top-k=5 和 surface review export。OIE2016 使用 `all` decision filter、raw confidence、无 top-k 上限和 surface review export。Re-OIE2016 使用 `all` decision filter、extraction confidence、top-k=3 和 surface review export。这里的 `surface` 只影响二审规范化过的候选：官方 scorer 读取复核前的原始 subject/relation/object，而 trusted KG 仍使用复核后的规范化 triple。

### 4.2 Main OpenIE Results

表 1 给出主三数据集上的官方 OpenIE precision、recall 和 F1。总体来看，KGC Default 在两个 Span-OIE 数据集上取得同口径最优 F1，在 CaRB 上接近最强 one-shot LLM 前端，但仍略低于该前端。该结果说明 trusted-KG 后端和二次复核并不是简单提高所有 benchmark 的通用后处理器；它们更明显地提升了需要平衡 precision、recall 和事实一致性的设置，尤其在 OIE2016 与 Re-OIE2016 上带来了稳定收益。

| 数据集 | 方法 | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| CaRB | KGC Default | 0.7136 | 0.3807 | 0.4965 |
| CaRB | StructuredTupleExtractor only | 0.3481 | 0.2402 | 0.2842 |
| CaRB | LLMExtractor zero-shot only | 0.6391 | 0.3978 | 0.4903 |
| CaRB | LLMExtractor one-shot only | 0.7382 | 0.3943 | 0.5141 |
| CaRB | EDC-style extractor only | 0.2507 | 0.0862 | 0.1283 |
| CaRB | CoDe-KG-style extractor only | 0.6149 | 0.0953 | 0.1651 |
| OIE2016 | KGC Default | 0.6338 | 0.6138 | 0.6236 |
| OIE2016 | StructuredTupleExtractor only | 0.5783 | 0.5534 | 0.5656 |
| OIE2016 | LLMExtractor zero-shot only | 0.5794 | 0.4655 | 0.5163 |
| OIE2016 | LLMExtractor one-shot only | 0.7179 | 0.4695 | 0.5678 |
| OIE2016 | EDC-style extractor only | 0.0345 | 0.0013 | 0.0025 |
| OIE2016 | CoDe-KG-style extractor only | 0.4517 | 0.0492 | 0.0887 |
| Re-OIE2016 | KGC Default | 0.6720 | 0.6149 | 0.6422 |
| Re-OIE2016 | StructuredTupleExtractor only | 0.6495 | 0.5929 | 0.6199 |
| Re-OIE2016 | LLMExtractor zero-shot only | 0.6510 | 0.5269 | 0.5824 |
| Re-OIE2016 | LLMExtractor one-shot only | 0.7728 | 0.5393 | 0.6353 |
| Re-OIE2016 | EDC-style extractor only | 0.0465 | 0.0020 | 0.0038 |
| Re-OIE2016 | CoDe-KG-style extractor only | 0.5583 | 0.0494 | 0.0908 |

在 OIE2016 上，KGC Default 的 F1 为 0.6236，高于最强 baseline `LLMExtractor one-shot only` 的 0.5678，绝对提升 0.0558。该提升来自 recall 的显著恢复：one-shot LLM 的 precision 较高，为 0.7179，但 recall 只有 0.4695；KGC Default 将 recall 提高到 0.6138，同时 precision 保持在 0.6338。Re-OIE2016 上也呈现类似趋势，KGC Default 以 0.6422 F1 略高于 one-shot LLM 的 0.6353，并明显高于 structured-only 的 0.6199 和 zero-shot LLM 的 0.5824。说明在 Span-OIE 评测中，结构化主干与 LLM 辅助候选的结合能够在 recall 与 precision 之间形成更好的折中。

CaRB 结果需要更谨慎解读。KGC Default 的 F1 为 0.4965，高于 structured-only、zero-shot LLM、EDC-style 和 CoDe-KG-style，但低于 one-shot LLM 的 0.5141。其主要原因是 KGC Default 的 precision 较高但 recall 偏低：0.7136 precision 与 0.3807 recall 的组合说明后端风险控制较保守，过滤了一部分 CaRB scorer 能够接受的 surface tuple。CaRB 更偏好词面覆盖和多样表达，因此过强的 trusted-KG 风险控制可能牺牲 recall。这个结果不支持“所有数据集上超过所有方法”的表述，更准确的结论是：KGC Default 在 OIE2016 和 Re-OIE2016 上成为同口径最优方法；在 CaRB 上接近但仍低于 one-shot LLM；整体稳定超过 structured-only、zero-shot LLM、EDC-style 和 CoDe-KG-style 前端。

### 4.3 Internal KG and Calibration Metrics

除官方 OpenIE scorer 外，仓库还保留 KGC Default 的内部指标，包括 approximate OpenIE F1、AUC-PR、ECE 和 KG MRR。内部 OpenIE F1 使用仓库内 approximate triple matching，不等同于官方 scorer，因此不能替代第 4.2 节的官方结论。但这些指标可以反映 evidence scoring、校准质量和 KG 写回质量。

| 数据集 | OpenIE F1 | AUC-PR | ECE | KG MRR |
| --- | ---: | ---: | ---: | ---: |
| CaRB | 0.4727 | 0.8523 | 0.1026 | 0.7219 |
| OIE2016 | 0.4469 | 0.7534 | 0.1802 | 0.7864 |
| Re-OIE2016 | 0.5108 | 0.8455 | 0.1751 | 0.8125 |

从 AUC-PR 看，CaRB 和 Re-OIE2016 的候选排序质量较高，分别达到 0.8523 和 0.8455；OIE2016 为 0.7534，说明该数据集上的正负候选排序更难。ECE 分别为 0.1026、0.1802 和 0.1751，表明当前校准仍有改进空间，尤其在 OIE2016 和 Re-OIE2016 上置信度与经验正确率之间还存在偏差。KG MRR 在三个数据集上均超过 0.72，Re-OIE2016 达到 0.8125，说明经过 accept 决策写回的 KG edges 在内部链接排序任务上具有较好的可用性。

### 4.4 Effect of CorrectDecisionReviewer

`CorrectDecisionReviewer` 的作用是处理处于不确定区域的 `correct/revise` 候选。表 3 汇总 reviewer 在主三数据集上的处理结果。

| 数据集 | reviewed | promoted_to_accept | rejected | normalized | normalized_promoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| CaRB | 420 | 99 | 274 | 149 | 95 |
| OIE2016 | 850 | 309 | 457 | 346 | 251 |
| Re-OIE2016 | 1639 | 995 | 509 | 833 | 715 |

二审显著改变了 KG 写回分布。CaRB 中 420 个候选进入复核，其中 99 个被提升为 accepted，274 个被拒绝，说明该数据集上 reviewer 更多起到 precision filter 的作用。OIE2016 中 850 个候选被复核，309 个被提升，457 个被拒绝，normalized 候选达到 346 个。Re-OIE2016 的变化最明显：1639 个候选进入复核，995 个被提升为 accepted，833 个发生规范化，其中 715 个规范化候选被提升。这表明二审机制不仅能过滤错误候选，也能把原本处于中间置信区间的事实转化为可写入 KG 的 accepted facts。

不过，二审带来的收益与风险同时存在。Reviewer 往往会将关系从自然语言 surface form 改为更稳定的 schema-like form，这有利于 KG 查询、聚合和去重，但官方 OpenIE scorer 主要基于词面匹配，可能因此降低匹配分数。KGC 的 surface export 策略正是为了解决这一冲突：在 KG 内部使用规范化收益，在官方评测中保留原始 surface triple。实验结果也说明，若不区分这两个输出目标，系统会把 KG 一致性和 benchmark 词面匹配混为一谈，导致评测结论不稳定。

### 4.5 Supplementary LSOIE and Downstream Reliability Results

LSOIE 使用 exact tuple matching，因此其数值不能与 CaRB/OIE2016/Re-OIE2016 官方 PR scorer 横向比较。当前保留两个 LSOIE 设置：explicit profile 和 locked profile。explicit profile 的 precision、recall 和 F1 分别为 0.1833、0.3105 和 0.2305，AUC-PR 为 0.0784；locked profile 的 precision、recall 和 F1 分别为 0.1873、0.3096 和 0.2334，AUC-PR 为 0.0790。locked profile 略高于 explicit profile，但整体 exact-match F1 仍较低，说明 LSOIE 对 predicate 与 argument span 的完全一致性要求明显更严格。该结果适合作为补充诊断，而不适合作为主 OpenIE 结论。

下游可靠性实验使用 WebNLG 和 KELM 上已有 API 结果，主要比较 `text_rag` 与 `rag_kg_trusted`。在 factoid QA 中，WebNLG 上 `rag_kg_trusted` 将 accuracy 从 0.8167 提升到 0.9000，并将 hallucination 从 0.7627 降低到 0.3051，supported traceability 从 0.2373 提升到 0.6949。KELM 上两个系统 accuracy 均为 0.9400，但 `rag_kg_trusted` 将 hallucination 从 0.9082 降至 0.7959，并将 supported traceability 从 0.0918 提高到 0.2041。

| 数据集 | 系统 | Accuracy | Hallucination | Supported Traceability |
| --- | --- | ---: | ---: | ---: |
| WebNLG | text_rag | 0.8167 | 0.7627 | 0.2373 |
| WebNLG | rag_kg_trusted | 0.9000 | 0.3051 | 0.6949 |
| KELM | text_rag | 0.9400 | 0.9082 | 0.0918 |
| KELM | rag_kg_trusted | 0.9400 | 0.7959 | 0.2041 |

在 claim verification 中，WebNLG 上 `rag_kg_trusted` 将 accuracy 从 0.9556 提升到 0.9667，Macro-F1 从 0.9482 提升到 0.9617，同时将 hallucination 从 0.8235 降至 0.4423，prediction traceability 从 0.1765 提升到 0.5577。KELM 上，accuracy 从 0.8333 提升到 0.8500，Macro-F1 从 0.8317 提升到 0.8503，hallucination 从 0.9138 降至 0.8333，traceability 从 0.0862 提升到 0.1667。这些结果说明 trusted KG 的主要价值不是替代文本检索，而是作为 RAG 的高精度约束层，减少无证据回答并提高预测可追溯性。

| 数据集 | 系统 | Accuracy | Macro-F1 | Hallucination | Prediction Traceability |
| --- | --- | ---: | ---: | ---: | ---: |
| WebNLG | text_rag | 0.9556 | 0.9482 | 0.8235 | 0.1765 |
| WebNLG | rag_kg_trusted | 0.9667 | 0.9617 | 0.4423 | 0.5577 |
| KELM | text_rag | 0.8333 | 0.8317 | 0.9138 | 0.0862 |
| KELM | rag_kg_trusted | 0.8500 | 0.8503 | 0.8333 | 0.1667 |

### 4.6 External Baseline Scope and Reproducibility

本轮还核查了 ReGen 作为潜在外部基线的适配性。用户给定的 `yueyu1030/ReGen` 仓库实际任务是 zero-shot text classification via training data generation with progressive dense retrieval，不是 text-to-graph 或 OpenIE；因此不能作为 CaRB、OIE2016 或 Re-OIE2016 的外部 OpenIE baseline。论文标题对应的 IBM `regen` 仓库覆盖 WebNLG/TekGen 的 text-to-graph 与 graph-to-text 生成任务，官方脚本只接受 `webnlg`/`tekgen` 和 `testA/testB/valA/valB`，不支持主三 OpenIE 数据集。当前环境中相关脚本还依赖旧版 `configargparse`、Python 3.8、PyTorch 1.7.1、transformers 4.2.2 和训练 checkpoint。即使补齐依赖，它也无法直接产生 CaRB/OIE2016/Re-OIE2016 官方 scorer 可比输出。

因此，ReGen 不应被写入第 4.2 节的同口径排序表，也不能表述为“已在主三 OpenIE 数据集上跑通并被 KGC 超过”。更严谨的写法是：ReGen 与当前主三 OpenIE 评测不构成直接可比基线；在当前实验口径下，KGC Default 有有效官方 scorer 结果，而 ReGen 在这些数据集上的可比分数为 N/A。IBM ReGen 文档中 WebNLG T2G 的 CE F1=0.7011 和 SCST F1=0.7091 属于 WebNLG 2020 text-to-graph 图生成评测，不使用 CaRB/OIE2016/Re-OIE2016 的官方 OpenIE scorer，因此不能与本文主表横向比较。

主实验产物位于 `results/main_method_benchmark/main_three_kgc_default_api_review_v2/` 和 `results/main_method_benchmark/main_three_api_review_comparison_v1/`。真实 API KGC Default 主三数据集可通过如下命令复现：

```powershell
py -3 run_main_method_benchmark.py `
  --datasets carb oie2016 re_oie2016 `
  --methods kgc_default `
  --full `
  --llm-mode api `
  --output-dir results/main_method_benchmark `
  --run-name main_three_kgc_default_api_review_v2 `
  --seed 42
```

## 5 Conclusion

本文将 KGC 定位为面向可信知识图谱构建的 OpenIE 与事实校验框架，而不是单一抽取器。系统使用 `StructuredTupleExtractor` 生成稳定、边界受控的主干候选，用 `LLMExtractor` 提供 one-shot 辅助召回，再通过多证据评分、校准、风险控制和真实 API 二次复核决定候选是否写入 trusted KG。核心设计是把 OpenIE benchmark 的 surface export 与 KG 内部的 normalized write-back 分离：前者服务于官方 scorer 的词面匹配，后者服务于下游查询、聚合和可信推理。

在最新真实 API 二审实验中，KGC Default 在 OIE2016 上取得 0.6236 F1，在 Re-OIE2016 上取得 0.6422 F1，均为当前同口径比较中的最好结果；在 CaRB 上取得 0.4965 F1，超过 structured-only、zero-shot LLM、EDC-style 和 CoDe-KG-style 前端，但低于 one-shot LLM 的 0.5141。因此，本文结论应表述为：KGC 在两个 Span-OIE 数据集上超过所有同口径对比方法，在 CaRB 上接近最强 one-shot LLM 但尚未超过。二次复核实验显示，`CorrectDecisionReviewer` 能将大量 `correct/revise` 候选提升为 accepted facts，尤其在 Re-OIE2016 上提升 995 个候选，并规范化 833 个候选。这证明复核机制对 trusted KG 写回具有实质作用，但也要求官方评测导出保留 surface triple，避免规范化关系损伤词面 scorer。

补充实验表明，LSOIE exact matching 对 span 和 predicate 完全一致性要求更高，当前结果应作为诊断而非主结论。WebNLG/KELM 下游结果则显示，trusted KG 作为 RAG 约束层可以显著降低 hallucination 并提高 traceability，尤其在 WebNLG factoid QA 和 claim verification 上收益明显。当前局限主要包括：CaRB recall 仍受保守风险控制影响；校准误差在 OIE2016 和 Re-OIE2016 上仍有下降空间；EDC-style 与 CoDe-KG-style 只是仓库内复现前端，不能等同原论文官方模型；ReGen 与主三 OpenIE 数据集不构成直接可比基线。后续工作应优先改进 CaRB-specific 候选生成、校准策略和 surface/normalized 双口径协同机制，而不是仅依赖后处理阈值调参。
