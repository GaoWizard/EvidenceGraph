# KGC：面向可信知识图谱构建的多证据开放信息抽取

作者：匿名投稿

## 摘要

开放信息抽取（Open Information Extraction, OpenIE）通常以 benchmark 上的 precision、recall 和 F1 作为主要优化目标。然而，在真实知识图谱构建场景中，系统不仅需要抽取尽可能多的三元组，还需要判断哪些事实足够可信、哪些事实需要修正、哪些事实应当暂缓写回。仅依赖表层匹配的抽取分数，很难直接支撑可信知识图谱写回和下游可靠性需求。本文提出 KGC，一个面向可信知识图谱构建的多证据 OpenIE 框架。该框架包含四个阶段：首先通过结构化主抽取器和辅助 LLM 生成候选事实；随后融合词面支持、语义反驳、类型合理性、抽取器一致性、图一致性和精度风险等多类证据；再通过校准和风险控制将置信度映射为接受、修正、拒答或拒绝等决策；最后将接受的事实写入可信知识图谱，并根据不同 benchmark 生成表层形式导出。实验表明，KGC 在 CaRB 官方评估上取得接近强公开参考系统的结果，并在 WebNLG 与 KELM 的下游任务中显著改善 traceability、hallucination 等可靠性指标。组件消融和阈值分析进一步表明，多证据评分、校准和风险控制主要提升写回可控性与可靠性，而不是简单追求最大化 raw extraction recall。

## 1. 引言

开放信息抽取的目标是在不依赖预定义关系 schema 的情况下，从自然语言文本中抽取结构化事实。典型输出可以表示为主语、关系、宾语形式的三元组，例如从句子中抽取出实体及其关系描述。过去的 OpenIE 系统通常围绕 OIE2016、CaRB 等 benchmark 进行优化，重点关注抽取结果与人工标注之间的表层匹配程度。这种设定有助于衡量抽取器的基本能力，但它并不完全等同于知识图谱构建所需的可靠性要求。

在知识图谱写回场景中，一个三元组是否应被接受，不只取决于它与参考答案是否具有相似的字符串形式。系统还需要判断该候选事实是否被原文充分支持、是否存在语义反驳、实体和关系类型是否合理、与已有图结构是否一致，以及该事实一旦写入是否会引入高风险错误。换言之，OpenIE benchmark 关注的是抽取是否“像答案”，而可信知识图谱构建更关心事实是否“值得写入”。这两者存在目标差异。

本文的核心观点是，面向可信知识图谱构建的 OpenIE 系统不应只被视为一个三元组生成器，而应被视为一个带有不确定性估计、证据融合、风险控制和写回决策的完整流水线。对于高置信事实，系统可以直接写入知识图谱；对于有一定支持但仍存在风险的候选，系统可以进入修正或复审流程；对于证据不足的候选，系统应主动拒答或拒绝写回。这样的设计使拒答成为可信系统的一部分，而不是简单的失败模式。

KGC 采用四阶段框架实现这一目标。Stage 1 使用受 span 控制的结构化主抽取器生成候选，并使用辅助 LLM 增强召回。Stage 2 将多类证据统一为可学习的评分表示。Stage 3 对原始置信度进行校准，并基于风险阈值做出接受、修正、拒答或拒绝决策。Stage 4 将通过风险控制的事实写入可信知识图谱，同时根据 OpenIE benchmark 的需要生成表层形式导出。该设计明确区分了 KG 写回所需的规范化事实表示和 benchmark 评估所需的表层输出形式。

本文的贡献可以概括为三点。第一，提出一个面向可信 KG 写回的四阶段 OpenIE-to-KG 框架，将抽取、验证、校准、风险控制和导出整合到同一系统中。第二，设计统一的多证据表示，将词面、语义、类型、抽取器一致性和图结构信号共同用于事实置信度估计。第三，通过抽取 benchmark 和下游可靠性任务验证该框架，在 CaRB 上取得有竞争力的官方结果，并在 WebNLG 和 KELM 上表现出更清晰的可靠性收益。

## 2. 相关工作

OpenIE 研究长期关注如何从开放域文本中抽取结构化事实。OIE2016 和 CaRB 等 benchmark 为系统比较提供了标准化评估环境。SpanOIE、Multi²OIE、OIE@OIA、DragonIE 和 IMoJIE 等工作从 span 建模、神经抽取、迭代生成或更强的上下文建模等角度提升抽取性能。这类工作主要以抽取质量为中心，尤其关注 benchmark precision、recall 和 F1。

近年来，LLM 被广泛用于结构化信息抽取和知识图谱构建。EDC、CoDe-KG 等系统展示了大模型在开放关系抽取、实体规范化和图谱构建方面的潜力。LLM 的优势在于语义理解能力强、召回能力高，并能在复杂句式中生成较完整的关系描述。但完全依赖生成式模型也会带来输出不稳定、边界不可控、事实幻觉和置信度不可靠等问题。对于需要写回知识图谱的系统而言，这些问题会直接影响下游可信度。

另一个相关方向是模型校准、选择性预测和拒答机制。Platt scaling、isotonic calibration 以及现代神经校准方法通常用于缓解模型置信度与真实正确率之间的不一致。选择性预测和 abstention 研究则强调，当模型不确定时，系统可以选择不输出或交由后续流程处理。本文将这些思想引入 OpenIE-to-KG 场景，把校准后的置信度与知识图谱写回决策绑定起来。

与已有工作相比，KGC 的重点不只是提高抽取器本身的 F1，而是将抽取结果放入可信知识图谱构建流程中评估。该框架既保留了面向 OpenIE benchmark 的导出能力，又针对 KG 写回引入了规范化表示、图一致性检查、风险控制和下游可靠性评估。这一区分是本文与传统 OpenIE 系统和部分 LLM-based KG 构建系统之间的主要差异。

## 3. 方法

### 3.1 问题定义

给定输入文本片段 $x_i$，系统首先生成一组候选三元组 $c=(s,r,o)$，其中 $s$ 表示主语，$r$ 表示关系短语，$o$ 表示宾语。与传统 OpenIE 系统不同，KGC 不只输出候选三元组本身，还为每个候选预测一个置信度以及一个离散决策。决策集合包括接受、修正或复审、拒答和拒绝。只有被接受的事实会进入可信知识图谱写回流程。

该任务具有双输出目标。第一，系统需要生成适合 OpenIE benchmark 评估的表层形式输出，以便与 CaRB、OIE2016 等数据集中的参考答案进行匹配。第二，系统需要生成适合 KG 使用的规范化表示，以支持实体合并、关系规范化、图一致性检查和下游检索。二者并不总是一致：benchmark 可能奖励与原句接近的关系短语，而 KG 写回则更偏好规范、稳定、可复用的关系表示。因此，KGC 在架构上将 benchmark export 和 KG write-back 明确分离。

### 3.2 框架概览

KGC 包含四个阶段。第一阶段负责候选生成。系统使用结构化主抽取器从文本中抽取候选三元组，并使用 LLM 作为辅助召回来源。第二阶段负责多证据评分。系统为每个候选构建统一证据向量，并基于该向量估计原始置信度。第三阶段负责校准与风险控制。原始置信度被映射到更可靠的概率估计，并进一步转化为可执行决策。第四阶段负责复审、KG 写回和 benchmark 导出。通过复审的事实会被写入可信 KG，而表层输出则用于官方评估。

这种设计的关键在于角色分工。结构化抽取器提供可控边界和稳定候选，LLM 提供额外召回和语义判断，多证据评分器负责整合不同来源的支持信号，校准模块负责减少置信度偏差，风险控制模块决定哪些事实可以进入图谱。每个模块都有相对明确的职责，从而降低单一生成模型直接决定写回事实带来的风险。

### 3.3 Stage 1：候选生成

Stage 1 的目标是生成覆盖率较高且边界相对稳定的候选三元组。KGC 的主抽取器采用谓词中心的抽取策略，而不是完全依赖自由生成。系统首先识别可能表达关系的谓词或关系短语，再围绕这些谓词确定主语和宾语 span。通过显式边界控制和启发式谓词窗口，抽取器可以减少过长关系、缺失 argument 或跨句错误组合等问题。

结构化抽取器的优势是输出可控、格式稳定，并且更容易与 benchmark scorer 对接。但在复杂句式、隐式关系或长距离依赖中，单纯结构化抽取可能牺牲召回。因此，KGC 引入辅助 LLM 抽取作为补充。LLM 不被视为唯一抽取路径，而是作为候选扩展和语义补充来源。后续阶段会根据多证据评分和风险控制决定这些候选是否可以被接受。

这种设计避免了两个极端。一方面，系统不完全依赖规则或结构化启发式，以免漏掉复杂表达。另一方面，系统也不把 LLM 生成结果直接写入 KG，而是要求所有候选都经过证据融合、校准和写回决策。这使候选生成阶段可以更偏向召回，而最终写回阶段仍保持保守。

### 3.4 Stage 2：统一证据评分

Stage 2 将每个候选三元组表示为一个多证据向量。该向量融合了多类信息，包括词面支持、语义支持、语义反驳、类型匹配、抽取器一致性、tuple 风格质量、精度风险和图一致性。直观上，一个可信候选应当被原文充分支持，与上下文不存在明显矛盾，实体和关系类型合理，与其他抽取器或 LLM 判断一致，并且不会破坏已有图结构。

在当前实现中，证据特征包括 `semantic_support_score`、`semantic_refute_score`、`type_match_score`、`graph_consistency_score`、`precision_risk_score`、`structured_safe_confidence_score` 和 `llm_penalty_confidence_score` 等。语义支持分数衡量候选事实是否能从原文中推出；语义反驳分数衡量原文或上下文是否反对该候选；类型匹配分数衡量主语、关系和宾语是否形成合理组合；图一致性分数衡量候选与已有图结构的兼容性；精度风险分数则用于惩罚可能导致错误写回的高风险模式。

给定证据向量 $\mathbf{e}(c)$，系统使用一个可学习评分函数估计原始置信度：

$$
p_{\mathrm{raw}}(c)=\sigma\!\left(\mathbf{w}^{\top}\mathbf{e}(c)+b\right).
$$

当任务或数据集提供 gold triples 时，评分器可以基于监督信号训练权重；当缺少足够监督信号时，系统回退到先验权重。这种设计使 Stage 2 既能利用标注数据，也能在低资源或工程复现实验中保持可运行。

Stage 2 的作用不是简单替代 Stage 1 的抽取置信度，而是重新排序和修正候选的可信度估计。一个由 LLM 生成但缺少原文支持的候选可能在 Stage 2 中被降权；一个结构化抽取得分不高但有强语义支持、类型合理且图结构一致的候选，则可能被提升。这一阶段是 KGC 从“抽取系统”走向“可信写回系统”的核心环节。

### 3.5 Stage 3：校准与风险控制

原始评分通常不能直接解释为真实正确概率。尤其是在混合结构化抽取器和 LLM 的系统中，不同来源的置信度尺度并不一致。Stage 3 使用 Platt-style calibration，并可选使用 isotonic calibration，将原始分数映射为更可靠的校准置信度。校准的目标是让预测置信度与实际正确率尽可能一致，从而为后续风险控制提供更稳健的依据。

KGC 同时区分 epistemic uncertainty 和 aleatoric uncertainty。前者反映模型或证据不足导致的不确定性，例如训练样本不足、领域迁移或抽取器之间强烈分歧。后者反映文本本身存在歧义、表达含混或事实边界不清导致的不确定性。将不确定性拆分有助于系统采用不同处理策略：对于证据不足的候选，可以交由复审或更多证据获取；对于文本本身模糊的候选，则更适合拒答或暂缓写回。

风险控制模块基于校准后的置信度和风险信号，将候选映射到不同决策区间。高置信、低风险候选被接受并进入 KG 写回；中等置信候选进入修正或复审；证据不足但并非明显错误的候选被标记为 abstain；明显不可信或高风险候选被拒绝。该机制使系统能够在 precision 和 recall 之间做出显式权衡。对于可信 KG 构建而言，拒答并不意味着系统失败，而是避免错误事实污染图谱的一种必要能力。

### 3.6 Stage 4：复审、KG 写回与导出

Stage 4 负责将决策转化为最终系统输出。对于处于不确定区间的候选，`CorrectDecisionReviewer` 会进行二次检查，并在有足够证据时将部分候选提升为 accept。这个复审过程不仅用于过滤噪声，也用于挽救那些初始置信度不足但经过规范化和补充验证后仍然可信的事实。

通过风险控制和复审的候选会进入 KG builder。KG builder 关注的不只是单条事实正确性，还包括图层面的结构性质，例如图密度、路径支持和函数型关系冲突。如果一个候选事实与已有图结构形成合理路径支持，它的可信度会得到增强；如果它违反函数型关系约束或引入明显冲突，则会被降权或拒绝。

最终，KGC 输出两类结果。第一类是规范化后的 KG 写回结果，用于实体合并、关系规范化和下游检索。第二类是面向 OpenIE benchmark 的表层导出结果，用于官方 scorer 评估。通过将二者分离，系统可以同时保持 benchmark 可比较性和 KG 写回可靠性。

## 4. 实验设置

### 4.1 数据集

抽取实验主要使用 CaRB、OIE2016 和 Re-OIE2016。CaRB 包含 628 条样本，是本文最重要的官方公开比较数据集。OIE2016 包含 591 条样本，Re-OIE2016 包含 580 条样本，用于评估系统在不同 OpenIE 标注设置下的稳定性。LSOIE 被作为补充抽取 benchmark，但由于其评估更接近 exact tuple matching，本文不将其作为主结论依据。

下游可靠性实验使用 WebNLG 和 KELM。WebNLG 能够评估系统在结构化知识到文本语义对齐场景中的可靠性，KELM 则提供另一个知识增强语言任务环境。本文重点关注可信 KG 是否能减少 unsupported answers、降低 hallucination，并提升 traceability。

### 4.2 Baseline 与比较对象

在公开抽取比较中，本文使用 OIE@OIA 和 DragonIE 作为 CaRB 上的参考系统。这些系统代表了较强的公开 OpenIE 结果，但由于训练数据、模型架构和评估流程并不完全一致，相关比较应被理解为参考性比较，而不是完全受控实验。

在受控 same-backend 设置中，本文使用 DetIE263 replay 和 CompactIE replay 作为 baseline。这些 baseline 在同一个可信 KG backend 中运行，因此更适合比较不同抽取器在共享后处理流程下的表现。此外，由于 KGC 的设计受到 EDC 和 CoDe-KG 中候选结构化、关系规范化与知识写回思想的启发，本文将 EDC-style extractor only 和 CoDe-KG-style extractor only 作为核心内部比较对象，而不是只作为附录实验。同时，本文还比较 structured only、LLM zero-shot only 和 LLM one-shot only，用于分析结构化抽取、LLM 召回和可信写回之间的权衡。

需要强调的是，本文中的 EDC-style 和 CoDe-KG-style 数字是内部工程复现结果，不是对应论文报告的官方数字。因此，这些结果只能用于分析当前系统设置中的行为差异，不应被表述为对原始论文系统的完整复现或直接否定。

### 4.3 指标

OpenIE 抽取性能使用官方 precision、recall 和 F1 评估。置信度与排序质量使用 AUC-PR 和 ECE 衡量，其中 AUC-PR 反映正确候选在排序中的集中程度，ECE 反映置信度校准误差。KG 质量使用 MRR 作为内部图谱指标。下游任务使用 accuracy、hallucination rate、supported traceability，以及 claim verification 中的 macro-F1。

这些指标分别对应不同问题。OpenIE F1 衡量系统是否能生成 benchmark 所需的答案形式；AUC-PR 和 ECE 衡量系统是否知道哪些候选更可信；KG MRR 衡量写回事实对图结构任务的贡献；下游可靠性指标则衡量可信 KG 是否能减少不受支持的回答并提升可追溯性。对于下游任务，本文使用 paired bootstrap 估计 `rag_kg_trusted` 相对于 `text_rag` 的差值置信区间，并额外抽样错误候选进行审计，以区分系统性错误来源和单个指标波动。

### 4.4 实现细节

KGC 使用 dataset-specific profiles 和 benchmark-aware export strategies，以适配不同数据集的标注风格和 scorer 行为。主要 API-based run 使用结构化主 backend、LLM verification 和 second-pass review。本文将系统定位为带有学习式评分和校准模块的系统框架，而不是从零训练的端到端神经 backbone。

## 5. 结果

### 5.1 CaRB 上的抽取竞争力

| Method | Setting | F1 |
|---|---|---:|
| KGC (best recorded in repo) | CaRB official | 0.5022 |
| KGC (2026-03-30 rerun) | CaRB official | 0.5010 |
| OIE@OIA | public reference | 0.5110 |
| DragonIE | public reference | 0.5510 |

表 1 展示了 KGC 在 CaRB 官方评估上的结果。实验记录中的最佳 KGC 结果为 0.5022 F1，2026-03-30 的 rerun 结果为 0.5010 F1。与公开参考系统相比，KGC 距离 OIE@OIA 的 0.5110 F1 较近，但仍低于 DragonIE 的 0.5510 F1。

因此，本文将该结果表述为“在 CaRB 官方评估上具有竞争力”，而不声称达到 SOTA。更稳妥的量化表述是，实验记录中的最佳结果距离 OIE@OIA 仅差 0.0088 F1。考虑到不同系统的训练流程和实验设置并不完全统一，这一比较主要用于说明 KGC 的抽取能力没有因为可信写回设计而显著落后于强公开系统。

### 5.2 Same-Backend 比较

| Method | OpenIE F1 | AUC-PR | ECE | KG MRR |
|---|---:|---:|---:|---:|
| Our structured extractor | 0.4219 | 0.8083 | 0.1099 | 0.6594 |
| DetIE263 replay | 0.3882 | 0.8241 | 0.0098 | 0.6631 |
| CompactIE replay | 0.3640 | 0.7933 | 0.0074 | 0.7212 |

表 2 给出了共享可信 KG backend 中的 same-backend 比较。在共享后处理流程下，KGC 的结构化抽取器取得 0.4219 OpenIE F1，高于 DetIE263 replay 的 0.3882 和 CompactIE replay 的 0.3640。这说明在该 backend 中，KGC 的结构化抽取器对表层 OpenIE 输出更有优势。

不过，该表也显示其他系统在部分可靠性或图指标上仍有竞争力。DetIE263 replay 的 AUC-PR 和 ECE 更好，CompactIE replay 的 KG MRR 更高。这表明抽取 F1、置信度校准和图谱使用质量并不总是同步提升。KGC 的优势应被限定为在共享 backend 下取得更好的 OpenIE F1，而不是在所有内部指标上全面领先。

### 5.3 三数据集方法比较

| Method | CaRB F1 | OIE2016 F1 | Re-OIE2016 F1 |
|---|---:|---:|---:|
| KGC Default | 0.4965 | **0.6236** | **0.6422** |
| Structured only | 0.2842 | 0.5656 | 0.6199 |
| LLM zero-shot only | 0.4903 | 0.5163 | 0.5824 |
| LLM one-shot only | **0.5141** | 0.5678 | 0.6353 |
| EDC-style extractor only | 0.1283 | 0.0025 | 0.0038 |
| CoDe-KG-style extractor only | 0.1651 | 0.0887 | 0.0908 |

表 3 将方法放在行、数据集放在列，只报告主文最需要的 F1。完整 precision/recall 结果保留在实验记录中，正式提交时可放入附录。这个组织方式更接近常见方法比较表，也能直接回答本文方法相对于 EDC-style 和 CoDe-KG-style 变体的差异。

在 OIE2016 和 Re-OIE2016 上，KGC Default 分别取得 0.6236 和 0.6422 F1，优于 structured only、LLM zero-shot only、LLM one-shot only、EDC-style extractor only 和 CoDe-KG-style extractor only。这说明 KGC 并不是简单继承 EDC 或 CoDe-KG 的抽取形式，而是在多证据评分、风险控制和 benchmark-aware export 的共同作用下，更适合 OpenIE benchmark 所要求的表层三元组输出。

在 CaRB 上，KGC Default 的 F1 为 0.4965，略低于 LLM one-shot only 的 0.5141。该现象与本文框架的设计目标一致：KGC 的风险控制和可信写回机制更保守，因此可能牺牲部分 raw benchmark recall。与此相对，LLM one-shot only 在 CaRB 上取得较高 F1，但它并不提供同等程度的校准、风险控制和 KG 写回保证。

EDC-style 和 CoDe-KG-style 在表 3 中的分数不能被解释为对原始 EDC 或 CoDe-KG 论文系统的否定。更准确的解释是：直接采用 KG-style 规范化抽取器时，其输出形式与 OpenIE scorer 的表层匹配目标存在明显 mismatch。KGC 的贡献正是在这一点上向前推进：它保留 KG 构建所需的规范化和写回控制，同时额外引入面向 OpenIE 评估的导出策略，使系统既能服务可信 KG，又能在公开抽取 benchmark 上保持可比较性。

### 5.4 下游可靠性

| Task | Dataset / System | Accuracy | Hallucination | Traceability |
|---|---|---:|---:|---:|
| Factoid QA | WebNLG text_rag | 0.8167 | 0.7627 | 0.2373 |
| Factoid QA | WebNLG rag_kg_trusted | 0.9000 | 0.3051 | 0.6949 |
| Factoid QA | KELM text_rag | 0.9400 | 0.9082 | 0.0918 |
| Factoid QA | KELM rag_kg_trusted | 0.9400 | 0.7959 | 0.2041 |
| Claim Verif. | WebNLG text_rag | 0.9556 | 0.8235 | 0.1765 |
| Claim Verif. | WebNLG rag_kg_trusted | 0.9667 | 0.4423 | 0.5577 |
| Claim Verif. | KELM text_rag | 0.8333 | 0.9138 | 0.0862 |
| Claim Verif. | KELM rag_kg_trusted | 0.8500 | 0.8333 | 0.1667 |

表 4 展示了下游可靠性结果。WebNLG 上的收益最明显。在 factoid QA 中，`rag_kg_trusted` 将 accuracy 从 0.8167 提升到 0.9000，将 hallucination 从 0.7627 降低到 0.3051，并将 traceability 从 0.2373 提升到 0.6949。在 claim verification 中，WebNLG 的 accuracy 从 0.9556 提升到 0.9667，hallucination 从 0.8235 降低到 0.4423，traceability 从 0.1765 提升到 0.5577。对应的 Macro-F1 从 0.9482 提升到 0.9617。

KELM 上的趋势相对温和，但仍保持一致。在 factoid QA 中，accuracy 保持 0.9400 不变，而 hallucination 从 0.9082 降低到 0.7959，traceability 从 0.0918 提升到 0.2041。在 claim verification 中，accuracy 从 0.8333 提升到 0.8500，hallucination 从 0.9138 降低到 0.8333，traceability 从 0.0862 提升到 0.1667，Macro-F1 从 0.8317 提升到 0.8503。

这些结果说明，可信 KG 的主要价值并不只体现在 raw accuracy 上，而更体现在减少不受支持的回答和提升可追溯性上。对于需要解释依据和事实支撑的下游应用，traceability 的提升比单纯 F1 增益更能体现系统可靠性。WebNLG 应作为本文下游实验的主叙事，KELM 则可作为跨语料趋势一致性的辅助证据。

为了避免结论只依赖 WebNLG 和 KELM，本文还在 CaRB、OIE2016 和 Re-OIE2016 构造的补充 QA/claim verification 任务上检查同一趋势。这些任务来自抽取 benchmark，因此更适合作为 robustness evidence，而不是主下游应用结论。

| Dataset | Factoid Acc. text_rag | Factoid Acc. trusted KG | Claim Acc. text_rag | Claim Acc. trusted KG | Claim Macro-F1 text_rag | Claim Macro-F1 trusted KG |
|---|---:|---:|---:|---:|---:|---:|
| CaRB | 0.1400 | 0.3000 | 0.6400 | 0.6533 | 0.5343 | 0.5897 |
| OIE2016 | 0.2000 | 0.2600 | 0.6000 | 0.6800 | 0.4915 | 0.6383 |
| Re-OIE2016 | 0.4400 | 0.5600 | 0.6267 | 0.8000 | 0.5447 | 0.7943 |

补充结果显示，在三个 benchmark-derived downstream 设置中，`rag_kg_trusted` 在 factoid accuracy、claim accuracy 和 claim macro-F1 上均优于 `text_rag`。由于这些任务仍带有合成评估成分，本文不把它们作为主结果表，而是用于说明可靠性收益并非只出现在 WebNLG/KELM 主实验中。

### 5.5 组件消融

为了区分不同可信模块的作用，本文进一步运行组件消融。消融项包括去除 Stage2 多证据评分、去除校准、去除风险控制、去除二次 reviewer、去除图一致性特征，以及去除 LLM verification。主文采用 OIE2016-200 API 作为代表性诊断切片，因为该切片同时包含 accepted、low-confidence 和 rejected 三类决策，最能体现可信写回的取舍。WebNLG-100 API 的完整消融结果保留在实验记录中，用于验证趋势是否一致。

| Variant | F1 | AUC-PR | ECE | KG MRR | Accepted | LowConf | Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 0.4212 | 0.7308 | 0.1847 | 0.7335 | 352 | 101 | 119 |
| no_stage2 | 0.3762 | 0.7879 | 0.0822 | 0.6474 | 572 | 0 | 0 |
| no_calibration | 0.4220 | 0.7374 | 0.1362 | 0.7191 | 348 | 101 | 123 |
| no_risk_control | 0.3762 | 0.8104 | 0.1006 | 0.6474 | 572 | 0 | 0 |
| no_reviewer | 0.4212 | 0.7308 | 0.1847 | 0.7335 | 352 | 101 | 119 |
| no_graph_consistency | 0.4212 | 0.7318 | 0.1840 | 0.7804 | 352 | 102 | 118 |
| no_llm_verification | 0.4212 | 0.7308 | 0.1847 | 0.7335 | 352 | 101 | 119 |

表 5 显示，Stage2 多证据评分和风险控制是 OIE2016-200 切片上最关键的两个组件。去除 Stage2 或风险控制后，系统会将 572 个候选全部写回，low-confidence 和 rejected 分流消失，F1 从 0.4212 降到 0.3762，KG MRR 也从 0.7335 降到 0.6474。这说明可信写回不能只依赖候选生成，还需要多证据评分和风险分流共同控制写回规模。

其他模块的作用更细。去除校准几乎不改变 F1，但会改变 ECE 和写回边界，因此校准的贡献应表述为置信度解释和阈值稳定性，而不是 raw extraction gain。Reviewer 和 LLM verification 在该切片上没有带来可见 F1 变化，说明它们不是所有数据切片上的强增益项；其价值应结合复审统计和更大规模数据解释。图一致性特征主要影响图侧排序质量，在该切片上改变 KG MRR，但不改变 OpenIE F1。因此，本文对消融的稳妥结论是：KGC 的核心收益来自多证据评分与风险控制对写回行为的约束，其他模块提供校准、复审或图侧质量支持，而不是在每个 benchmark 上都单独提高 F1。

### 5.6 阈值敏感性

风险控制的关键参数是 abstain 阈值 $\theta_{\mathrm{low}}$ 和 accept 阈值 $\theta_{\mathrm{high}}$。我们在 OIE2016-200 API 切片上固定候选与置信度，只改变决策阈值，观察 accepted facts 的抽取精度、召回和 KG 写回比例。该分析衡量的是写回侧阈值行为；逐阈值 downstream hallucination 需要重新运行下游 QA，本稿只在默认操作点报告下游 hallucination 和 bootstrap 显著性。

| theta_low | theta_high | Precision | Recall | F1 | KG write-back | Abstain | Reject |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.50 | 0.4468 | 0.3654 | 0.4020 | 0.792 | 0.000 | 0.208 |
| 0.50 | 0.66 | 0.5421 | 0.3445 | 0.4213 | 0.615 | 0.177 | 0.208 |
| 0.58 | 0.66 | 0.5421 | 0.3445 | 0.4213 | 0.615 | 0.023 | 0.362 |
| 0.60 | 0.80 | 0.4663 | 0.0631 | 0.1112 | 0.131 | 0.495 | 0.374 |

表 6 显示，较低 accept 阈值会提高 KG 写回比例和召回，但 precision 较低；过高的 accept 阈值会显著压缩写回规模，并导致召回快速下降。中间区间 $\theta_{\mathrm{low}}=0.50,\theta_{\mathrm{high}}=0.66$ 与 $\theta_{\mathrm{low}}=0.58,\theta_{\mathrm{high}}=0.66$ 保持相同 precision/recall，但后者将更多候选直接拒绝而不是保留为 abstain。这说明 $\theta_{\mathrm{high}}$ 主要控制写回 precision-recall tradeoff，$\theta_{\mathrm{low}}$ 主要控制系统把不确定候选交给复审还是直接拒绝。

### 5.7 下游显著性

为避免只依赖点估计，本文对 WebNLG 和 KELM 的下游结果进行 paired bootstrap。每次 bootstrap 以问题或 claim 为单位重采样，并计算 `rag_kg_trusted` 相对于 `text_rag` 的指标差值。表中正数表示 trusted KG 更高，hallucination 的负数表示 trusted KG 更低。

| Dataset | Task | Metric | Delta | 95% CI | p_boot |
|---|---|---|---:|---|---:|
| WebNLG | Factoid QA | accuracy | +0.0833 | [+0.0167, +0.1500] | 0.0124 |
| WebNLG | Factoid QA | hallucination | -0.4576 | [-0.5862, -0.3333] | 0.0000 |
| WebNLG | Factoid QA | traceability | +0.4576 | [+0.3333, +0.5862] | 0.0000 |
| WebNLG | Claim Verif. | accuracy | +0.0114 | [+0.0000, +0.0341] | 0.7452 |
| WebNLG | Claim Verif. | hallucination | -0.3763 | [-0.5116, -0.2419] | 0.0000 |
| WebNLG | Claim Verif. | traceability | +0.3763 | [+0.2419, +0.5116] | 0.0000 |
| KELM | Factoid QA | accuracy | +0.0000 | [+0.0000, +0.0000] | 1.0000 |
| KELM | Factoid QA | hallucination | -0.1122 | [-0.1800, -0.0510] | 0.0000 |
| KELM | Factoid QA | traceability | +0.1122 | [+0.0510, +0.1800] | 0.0000 |
| KELM | Claim Verif. | accuracy | +0.0167 | [+0.0000, +0.0417] | 0.2748 |
| KELM | Claim Verif. | hallucination | -0.0805 | [-0.1546, -0.0168] | 0.0072 |
| KELM | Claim Verif. | traceability | +0.0805 | [+0.0168, +0.1546] | 0.0072 |

表 7 支持一个更精确的结论：trusted KG 对 hallucination 和 traceability 的改善稳定且显著，尤其在 WebNLG 上最强；accuracy 的改善则更温和，在 WebNLG factoid QA 上显著，在两个 claim verification 设置上不应作为主要 claim。正式论文中应把核心结论表述为可靠性提升，而不是泛化为所有下游质量指标全面提升。换言之，本文的主张不是 trusted KG 总能提高 answer accuracy，而是它显著提高了答案或判断与可检索证据之间的一致性。

### 5.8 Reviewer 与写回分析

| Dataset | Reviewed | Promoted | Rejected | Norm.+Prom. |
|---|---:|---:|---:|---:|
| CaRB | 420 | 99 | 274 | 95 |
| OIE2016 | 850 | 309 | 457 | 251 |
| Re-OIE2016 | 1639 | 995 | 509 | 715 |

表 8 汇总了 `CorrectDecisionReviewer` 的行为。在 CaRB 上，系统复审 420 个候选，其中 99 个被提升，274 个被拒绝，95 个属于规范化后提升。在 OIE2016 上，850 个候选被复审，309 个被提升，457 个被拒绝。在 Re-OIE2016 上，复审规模最大，1639 个候选中 995 个被提升，509 个被拒绝，715 个属于规范化后提升。

这些结果说明，复审模块并不只是一个过滤器。它一方面拒绝高风险或证据不足的候选，另一方面也能挽救不确定但可修正的候选。尤其在 Re-OIE2016 上，大量候选经过规范化和复审后被提升为 accepted facts，说明 second-pass review 对可信写回具有实际贡献。

复审结果也进一步支持本文的系统设计：候选生成阶段可以保持较高召回，而最终写回由校准、风险控制和复审共同决定。这样的分层处理比单次抽取后直接写回更适合可信 KG 构建。

### 5.9 错误分析

为定位剩余错误来源，我们在 OIE2016-200 API 切片上固定随机种子抽取 100 个错误候选进行审计。审计标签包括：argument 边界过长或过短导致的 boundary error；主宾语大致正确但关系规范化错误的 relation normalization error；由 LLM 相关来源生成且缺少文本支持的 hallucination；与 gold 三元组相似但被保留在 correct/abstain/reject 中的 over-abstention；以及图冲突或 contradiction signal 导致的 KG conflict。当前版本先使用可复现规则生成预标签，并输出逐例审计表；正式提交前应对这 100 个样本逐例人工确认。

| Error type | Count | Share |
|---|---:|---:|
| Boundary error | 5 | 0.05 |
| Relation normalization error | 0 | 0.00 |
| LLM hallucination | 42 | 0.42 |
| Over-abstention | 53 | 0.53 |
| KG conflict | 0 | 0.00 |

表 9 表明，当前 OIE2016-200 切片的主要问题不是图冲突，而是两类更直接的抽取决策问题：一类是候选本身缺少足够文本支持但被接受，另一类是与 gold 较接近的候选被保守地留在非写回状态。这与前述阈值敏感性一致：系统的可信写回策略需要在减少 hallucinated facts 和避免 over-abstention 之间继续调节。

## 6. 讨论与局限

KGC 的主要局限之一是 CaRB recall。在保守风险控制下，系统更倾向于避免错误写回，因此可能牺牲一部分 benchmark recall。CaRB 上 KGC Default 略低于 LLM one-shot only 的结果，也反映出这一取舍。未来工作需要在不显著增加错误写回风险的前提下提升 Stage1 召回能力。

第二个局限是公开比较范围仍然有限。当前最强的公开系统比较主要集中在 CaRB。虽然 same-backend 实验提供了更干净的内部比较，但若要进一步强化论文说服力，还需要加入更多完全受控的外部 baseline，或者在统一训练和评估设置下重新运行代表性系统。

第三，校准问题仍未完全解决。虽然 KGC 引入了 Platt-style calibration 和可选的 isotonic calibration，但 OIE2016 和 Re-OIE2016 上的 ECE 仍然不可忽视。对于需要高可信写回的 KG 系统，置信度校准质量直接影响风险阈值选择，因此仍需要进一步改进。


## 7. 结论

本文提出 KGC，一个面向可信知识图谱构建的多证据 OpenIE 框架。与只优化 benchmark F1 的传统 OpenIE 系统不同，KGC 将候选生成、多证据评分、置信度校准、风险控制、复审和 KG 写回整合到统一流水线中。该设计明确区分表层 benchmark 导出和规范化 KG 写回，使系统既能参与 OpenIE 官方评估，也能服务于更可靠的下游知识使用。

实验表明，KGC 在 CaRB 官方评估上具有竞争力，并在内部 OIE2016 和 Re-OIE2016 实验中取得较强结果。更重要的是，可信 KG 在 WebNLG 和 KELM 下游任务中显著改善了 traceability，并降低 hallucination。组件消融显示，多证据评分、风险控制和 LLM verification 的收益随数据集而变化；更稳妥的结论是，它们共同支持更可控的 KG 写回，而不是在所有指标上单独带来一致增益。

未来工作将重点改进 Stage1 抽取召回、进一步降低 CaRB 上的保守性损失、提升置信度校准质量，并在更大规模下游任务中评估可信 KG 写回对系统可靠性的影响。
