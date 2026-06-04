# 人工重写脚手架

# KGC：用于可信知识图谱构建的多证据开放信息抽取

作者：匿名投稿

> **使用说明。** 这份 Markdown 是根据本地实验仓库中的 `paper/main.tex` 转写出的中文审阅稿。它保留了原稿的论文结构、结果表格和写作提示，但并不是可直接提交的终稿。正式投稿 AAAI 前，应当把这些提示改写成自己的完整论文表述，并迁移到 AAAI-26 官方模板中。

## 摘要

**本节需要人工重写。** 摘要建议控制在约 170--220 个英文单词对应的篇幅，重点覆盖以下五点：

- **问题背景：** 只针对 benchmark F1 优化的 OpenIE 系统，不足以支撑可信知识图谱写回和下游可靠性。
- **方法：** 提出一个四阶段流水线，包括结构化候选生成、多证据评分、校准与风险控制，以及面向 benchmark 的知识图谱导出。
- **主要抽取结果：** 仓库中记录的最佳 CaRB 官方结果接近较强的公开参考系统。
- **主要下游结果：** 可信知识图谱提升了 WebNLG 上以可靠性为导向的指标，并在 KELM 上带来一致的辅助收益。
- **主要模块结果：** Stage2 提升了排序质量，并在保留的 API 消融实验中改善了最终指标。

## 1. 引言

**建议篇幅：** 约 0.9--1.1 页。

- **第 1 段：** 引出 benchmark 导向的 OpenIE 与可靠知识图谱构建之间的错位。仓库中的整体问题定义始终是一个从抽取到验证、校准、风险控制，再到可信 KG 写回的流水线。
- **第 2 段：** 明确论文立场。本文目标不是“只提出一个新的抽取器”，而是构建一个从 OpenIE 到 KG 的可信框架，其中显式处理不确定性并支持拒答或暂缓写回。
- **第 3 段：** 解释 benchmark 导出和 KG 写回之间的区别为什么重要。官方 OpenIE 评分器奖励表层形式重叠，而知识图谱构建更依赖规范化关系和图层面一致性。仓库中的关键架构选择是把这两个目标分开处理。
- **第 4 段：** 总结证据。系统在 CaRB 上具有竞争力；在 WebNLG 和 KELM 上提升下游可靠性；Stage2 在保留的消融证据中表现为正向贡献。

本文贡献可以收束为三点：

1. 提出一个四阶段的可信 OpenIE-to-KG 框架。
2. 设计统一的证据表示，并结合校准和风险感知决策。
3. 通过实验表明，该方法在抽取任务上具有竞争力，并能带来更强的下游可靠性。

## 2. 相关工作

**建议篇幅：** 约 0.5--0.7 页。

- **OpenIE benchmark 与模型：** OIE2016、CaRB、SpanOIE、Multi²OIE、OIE@OIA、DragonIE、IMoJIE。
- **基于 LLM 的 KG 构建：** EDC 和 CoDe-KG 是仓库中已经出现、与本文最直接相关的系统。
- **可靠性、校准与拒答：** 引用 Platt scaling 和现代神经网络校准工作。如果希望让风险控制部分更扎实，可以补充一到两篇 abstention 或 selective prediction 论文。
- **需要强调的差异点：** 现有 OpenIE 工作通常优化抽取质量；现有 KG 构建工作往往缺少面向 benchmark 的 OpenIE 导出，也缺少与写回决策绑定的置信度校准。本文的区别在于把抽取、校准、风险控制和可信写回放在同一框架中处理。

## 3. 方法

**建议篇幅：** 约 1.5--1.8 页。

### 3.1 问题定义

- 对每个输入文本片段 $x_i$ 和候选三元组 $c=(s,r,o)$ 进行定义。
- 系统同时预测置信度和离散决策，决策集合为 `{accept, correct/revise, abstain, reject}`。
- 只有被接受的事实会写入可信知识图谱。
- 需要明确双输出目标：
  - 用于 benchmark 评估的表层形式导出；
  - 用于 KG 使用的规范化写回。

### 3.2 总体流程

框架包含四个阶段：

1. **Stage 1：** 结构化主抽取，并用辅助 LLM 补充召回。
2. **Stage 2：** 统一的多证据评分。
3. **Stage 3：** 校准与风险感知决策控制。
4. **Stage 4：** 可信 KG 构建与面向 benchmark 的导出。

### 3.3 Stage 1：候选生成

- 仓库中的主抽取器是以谓词为中心、受 span 控制的抽取器，而不是完全生成式的抽取器。
- 系统使用显式边界控制和启发式谓词窗口，生成稳定的主语-关系-宾语候选。
- 辅助 LLM 抽取被用作召回来源，而不是唯一抽取路径。
- 论文中应强调角色分工：结构化抽取负责可控性和稳定 span，LLM 辅助负责召回和后续验证。

### 3.4 Stage 2：统一证据评分

证据向量可以定义为多类信号的融合，包括词面支持、语义反驳、类型合理性、抽取器一致性、tuple 风格质量、精度风险和图一致性。

这部分应当和代码实现直接对应。当前本地实现暴露了如下特征：

- `semantic_support_score`
- `semantic_refute_score`
- `type_match_score`
- `graph_consistency_score`
- `precision_risk_score`
- `structured_safe_confidence_score`
- `llm_penalty_confidence_score`

可以使用一个紧凑公式描述原始置信度：

$$
p_{\mathrm{raw}}(c)=\sigma\!\left(\mathbf{w}^{\top}\mathbf{e}(c)+b\right).
$$

当存在 gold triples 时，评分器可以进行训练；否则回退到先验权重。

### 3.5 Stage 3：校准与风险控制

- 仓库使用 Platt-style calibration，并可选使用 isotonic calibration。
- 不确定性被拆分为 epistemic 和 aleatoric 两类。
- 风险控制使用两个阈值，把校准后的置信度映射到 accept、correct、abstain 和 reject。
- 可信 KG 的核心叙事依赖这一节。需要明确写出：abstention 是框架能力，而不是失败模式。

### 3.6 Stage 4：复审、KG 写回与导出

- `CorrectDecisionReviewer` 会重新审查不确定候选，并可能把它们提升为 accept。
- KG builder 跟踪图密度、路径支持和函数型关系冲突。
- 方法上的核心点是区分规范化 KG 写回和表层形式 benchmark 导出。

## 4. 实验设置

**建议篇幅：** 约 0.7--0.9 页。

### 4.1 数据集

- **主要抽取 benchmark：** CaRB，628 条样本；OIE2016，591 条样本；Re-OIE2016，580 条样本。
- **补充抽取 benchmark：** LSOIE，但建议只放在附录，因为它采用 exact tuple matching。
- **下游可靠性数据集：** WebNLG 和 KELM。

### 4.2 Baseline 与比较对象

- **CaRB 公开参考系统：** OIE@OIA 和 DragonIE。
- **仓库中的 same-backend replay baseline：** DetIE263 replay 和 CompactIE replay。
- **仓库内抽取变体：** structured only、LLM zero-shot only、LLM one-shot only、EDC-style extractor only、CoDe-KG-style extractor only。
- **论文中需要明确说明：** 这里的 EDC-style 和 CoDe-KG-style 数字是内部工程复现结果，不是对应论文报告的官方结果。

### 4.3 指标

- OpenIE 官方 precision、recall、F1。
- 内部置信度指标：AUC-PR 和 ECE。
- 内部 KG 指标：MRR。
- 下游可靠性指标：accuracy、hallucination rate、supported traceability，以及用于 claim verification 的 macro-F1。

### 4.4 实现说明

- 仓库使用 dataset-specific profiles 和 benchmark-aware export strategies。
- 主要 API-based run 使用结构化主 backend、LLM verification 和 second-pass review。
- 写作时需要保持边界清楚：这是一个带有 learned scoring 与 calibration 的系统论文，而不是一个从零训练的端到端神经网络 backbone。

## 5. 结果

**建议篇幅：** 约 2.0--2.3 页。

### 5.1 CaRB 上的抽取竞争力

| Method | Setting | F1 |
|---|---|---:|
| KGC (best recorded in repo) | CaRB official | 0.5022 |
| KGC (2026-03-30 rerun) | CaRB official | 0.5010 |
| OIE@OIA | public reference | 0.5110 |
| DragonIE | public reference | 0.5510 |

**表 1：** CaRB 官方比较。该表适合支撑有限范围内的抽取竞争力声明。由于不同论文的训练流程并不完全一致，该比较应被描述为 informative，而不是 fully controlled。

- 主要表述建议：该方法在 CaRB 官方评估上具有竞争力，并接近较强的公开系统。
- 不要声称 SOTA，除非补充更强、更统一的 baseline 研究。
- 相对安全的量化表述：仓库中记录的最佳结果在 CaRB 官方评估上距离 OIE@OIA 仅差 0.0088 F1。

### 5.2 Same-Backend 比较

| Method | OpenIE F1 | AUC-PR | ECE | KG MRR |
|---|---:|---:|---:|---:|
| Our structured extractor | 0.4219 | 0.8083 | 0.1099 | 0.6594 |
| DetIE263 replay | 0.3882 | 0.8241 | 0.0098 | 0.6631 |
| CompactIE replay | 0.3640 | 0.7933 | 0.0074 | 0.7212 |

**表 2：** 本地可信 KG 流水线内部的 same-backend CaRB 比较。本表的结论应限定在共享 backend 下的抽取质量比较。

- 这是仓库中目前最干净的受控比较。
- 安全解释：在同一个可信 KG backend 下，本地结构化抽取器在 OpenIE F1 上最强。
- 同时需要保留细节：DetIE 和 CompactIE 在部分可靠性或 KG 指标上仍然有竞争力。

### 5.3 仓库内三数据集主比较

| Dataset | Method | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| CaRB | KGC Default | 0.7136 | 0.3807 | 0.4965 |
| CaRB | Structured only | 0.3481 | 0.2402 | 0.2842 |
| CaRB | LLM zero-shot only | 0.6391 | 0.3978 | 0.4903 |
| CaRB | LLM one-shot only | 0.7382 | 0.3943 | 0.5141 |
| OIE2016 | KGC Default | 0.6338 | 0.6138 | 0.6236 |
| OIE2016 | Structured only | 0.5783 | 0.5534 | 0.5656 |
| OIE2016 | LLM zero-shot only | 0.5794 | 0.4655 | 0.5163 |
| OIE2016 | LLM one-shot only | 0.7179 | 0.4695 | 0.5678 |
| Re-OIE2016 | KGC Default | 0.6720 | 0.6149 | 0.6422 |
| Re-OIE2016 | Structured only | 0.6495 | 0.5929 | 0.6199 |
| Re-OIE2016 | LLM zero-shot only | 0.6510 | 0.5269 | 0.5824 |
| Re-OIE2016 | LLM one-shot only | 0.7728 | 0.5393 | 0.6353 |

**表 3：** 仓库内官方 OpenIE 比较。该表适合解释结构化抽取加 LLM 的权衡，但不应被写成公开 leaderboard 结果。

- 最强但仍然稳妥的解释：完整流水线在同一设置下，在 OIE2016 和 Re-OIE2016 上最好；在 CaRB 上略低于 one-shot LLM，因为可信 backend 在召回上更保守。
- 这支持论文的中心叙事：流水线优化目标是可信写回，而不只是原始 benchmark recall。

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

**表 4：** 下游可靠性结果。对于 claim verification，应在正文中补充 Macro-F1：WebNLG 从 0.9482 提升到 0.9617，KELM 从 0.8317 提升到 0.8503。

- 这是仓库中最强的实际应用叙事。
- 结果表述要谨慎：可信 KG 提升了可靠性导向指标，并且经常提升原始质量；但核心收益是减少 unsupported answers，并提高 traceability。
- WebNLG 应作为主数据集展开，KELM 作为另一个 corpus 下相同趋势的辅助证据。

### 5.5 Stage2 为什么重要

| Dataset | Variant | F1 | AUC-PR | Delta AUC |
|---|---|---:|---:|---:|
| WebNLG-100 API | full | 0.3778 | 0.6778 | +0.0256 |
| WebNLG-100 API | no_stage2 | 0.3734 | 0.6675 | +0.0000 |
| OIE2016-200 API | full | 0.4212 | 0.7836 | +0.0592 |
| OIE2016-200 API | no_stage2 | 0.4034 | 0.7266 | +0.0000 |

**表 5：** Stage2 的保留 API 消融实验。Delta AUC 表示 Stage2 原始排序 AUC-PR 相对于 extraction-confidence-only 排序的增益。

- 本节应说明 Stage2 是证据融合与 reranking 模块。
- 安全表述：在保留的 API 消融实验中，Stage2 一致提升排序质量，并在 WebNLG-100 与 OIE2016-200 上提升最终指标。
- 不要声称 Stage2 在仓库中的所有消融实验上都带来正向收益。

### 5.6 Reviewer 与写回分析

| Dataset | Reviewed | Promoted | Rejected | Norm.+Prom. |
|---|---:|---:|---:|---:|
| CaRB | 420 | 99 | 274 | 95 |
| OIE2016 | 850 | 309 | 457 | 251 |
| Re-OIE2016 | 1639 | 995 | 509 | 715 |

**表 6：** `CorrectDecisionReviewer` 汇总。`Norm.+Prom.` 表示被规范化并提升为 accept 的候选数量。

- 该表可以用来解释为什么需要把不确定候选和已接受事实分开处理。
- 最强解释：second-pass reviewer 不只是过滤噪声，也会把不确定但可挽救的候选转换为 accepted facts，尤其是在 Re-OIE2016 上。

## 6. 讨论与局限

**建议篇幅：** 约 0.5--0.7 页。

- 在保守风险控制下，CaRB recall 仍然是主要弱点。
- 最强的公开抽取比较目前仍然只覆盖 CaRB。若要让论文更有说服力，应补充更多完全受控的外部 baseline。
- 校准有所改善，但并未完全解决；OIE2016 和 Re-OIE2016 上的 ECE 仍然不可忽视。
- 部分比较是工程复现结果，而不是官方发表的 baseline 数字。
- LSOIE、NYT10 和 mixed-signal ablations 建议不要放入主结论。
- 如果篇幅允许，可以增加一段简短的 threats to validity，覆盖 benchmark mismatch、API dependence 和缺少 significance tests。

## 7. 结论

**建议篇幅：** 约 0.2--0.3 页。

- 结论应强调：这项工作最适合被理解为一个可信 OpenIE-to-KG 框架。
- 重新概括两个最强结论：
  - 在 CaRB 上具有竞争力，并在仓库内 OIE2016 和 Re-OIE2016 实验中取得较强结果；
  - 相比只使用原始答案的 baseline，可信 KG 在 WebNLG 和 KELM 上带来更清晰的下游可靠性收益。
- 结尾可指向未来工作：更强的 Stage-1 抽取、更好的 CaRB recall，以及更大规模的可靠性评估。

## 附录计划

- CaRB、OIE2016 和 Re-OIE2016 的完整 same-backend 或 synthetic QA 表格。
- Tuned mock ablations。
- LSOIE 和 NYT10 补充实验。
- Dataset profiles 和 benchmark-aware export 的额外实现细节。
- 参考文献后的 reproducibility checklist。

## 参考文献

参考文献条目仍在 `paper/references.bib` 中。正式写作时，需要在正文中补充对应引用，并在最终 LaTeX 模板中生成 bibliography。
