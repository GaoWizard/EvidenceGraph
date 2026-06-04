# KGC：面向可信知识图谱构建的 OpenIE 与事实校验框架

本文档是当前仓库实验与方法说明的精简版。它以 `KGC Default` 的最新真实 API 运行结果为准，主实验范围限定为 CaRB、OIE2016 和 Re-OIE2016 三个全量 OpenIE 数据集；LSOIE 与 WebNLG/KELM 作为补充实验说明。

## 1. 方法定位

`KGC` 不是一个单独的 OpenIE 抽取器，而是一个可吸收多种抽取前端的 trusted-KG 后端框架。当前默认方法由三部分组成：

1. `StructuredTupleExtractor` 作为稳定主抽取器，负责规则、谓词窗口和边界受控的候选生成。
2. `LLMExtractor` 作为 one-shot 辅助候选源，用于补充结构化规则漏掉的开放域事实。
3. Stage 2/3/4 后端对候选做多证据评分、校准、风险控制、二次复核和 KG 写回。

最新实现中，落入 `correct/revise` 桶的候选会进入 `CorrectDecisionReviewer`。Reviewer 使用真实 LLM 对候选重新判断，并可返回规范化后的 `(subject, relation, object)`。规范化只在通过安全检查后写入候选，用于提升 trusted KG 的一致性；官方 OpenIE 导出则优先使用复核前的 surface triple，以避免 schema 化关系降低词面 scorer 匹配。

## 2. Pipeline

### 2.1 Stage 1：候选生成

主三数据集默认关闭 clause decomposition、coreference rewriting、fallback LLM、grounded LLM、entity enrichment 和 relation canonicalization。这样做的目的是让主实验聚焦于：

- 结构化主干抽取；
- one-shot LLM 辅助候选；
- 统一 trusted-KG 后端。

当前 profile：

| 数据集 | 主抽取器 | 辅助候选源 | structured mode | prompt variant | 候选上限 |
| --- | --- | --- | --- | --- | ---: |
| CaRB | `StructuredTupleExtractor` | `LLMExtractor` | `carb_balanced_v1` | `carb_core_oneshot_v1` | 5 |
| OIE2016 | `StructuredTupleExtractor` | `LLMExtractor` | `oie_coverage_v1` | `generic_oneshot_v1` | 4 |
| Re-OIE2016 | `StructuredTupleExtractor` | `LLMExtractor` | `oie_coverage_v1` | `generic_oneshot_v1` | 4 |

### 2.2 Stage 2：多证据评分

每个候选会被映射为 `EvidenceVector`，主要证据包括：

- 原句词面支持与反驳；
- 类型、domain/range 合理性；
- 抽取器一致性；
- tuple style 与边界质量；
- precision risk 特征；
- 图一致性和功能关系冲突信号。

Stage 2 输出 raw score，并为 Stage 3 校准和风险控制提供统一分数。

### 2.3 Stage 3：校准、风险控制和二次复核

系统使用双阈值风险控制：

- `accept`：高置信候选，可写入 trusted KG；
- `correct/revise`：候选可能成立，但需要边界、关系或事实层面的复核；
- `abstain`：证据不足；
- `reject`：明显不可信或被复核否定。

本轮最新实验启用了真实 API 的 `CorrectDecisionReviewer`。Reviewer 对 `correct/revise` 候选批量返回：

```json
{
  "decision": "accept | correct | abstain | reject",
  "subject": "...",
  "relation": "...",
  "object": "...",
  "confidence": 0.0,
  "reason": "..."
}
```

若返回的规范化三元组与原句或原候选有足够词面重合，系统会更新候选并提升其 confidence；否则保留原候选并记录 `normalization_skipped`。

### 2.4 Stage 4：输出与官方导出

accepted facts 写入 `KnowledgeGraphBuilder`。`correct/revise` 未提升为 accept 的候选保留在低置信输出中，不直接进入 trusted KG。

官方 OpenIE 导出与 KG 写回分离：

- trusted KG 使用二审后的规范化 triple；
- CaRB / OIE2016 / Re-OIE2016 scorer 使用复核前的 surface triple；
- 这样可以同时保留 KG 规范化收益和 OpenIE 官方 scorer 的词面匹配能力。

## 3. 实验设置

### 3.1 数据集

| 数据集 | 样本数 | 评测方式 |
| --- | ---: | --- |
| CaRB | 628 | 官方 CaRB scorer |
| OIE2016 | 591 | Span-OIE official scorer, old gold |
| Re-OIE2016 | 580 | Span-OIE official scorer, new gold |
| LSOIE wiki_test | 2208 | 补充 exact tuple matching |

主结果只报告前三个全量 OpenIE 数据集。LSOIE 不与 CaRB/OIE2016/Re-OIE2016 横向混排，因为它使用 exact tuple matching，指标严格程度不同。

### 3.2 对比方法

表中方法名使用具体实现，而不是泛称。

| 表中名称 | 具体实现 |
| --- | --- |
| `KGC Default (structured + LLM-aux + trusted backend)` | `StructuredTupleExtractor` 主干 + `LLMExtractor` one-shot 辅助候选 + Stage 2/3/4 trusted-KG 后端 + `CorrectDecisionReviewer` |
| `StructuredTupleExtractor only` | 仅运行结构化规则/谓词窗口抽取器，关闭 LLM 辅助、fallback、预处理和 trusted-KG 后端 |
| `LLMExtractor zero-shot only` | 仅运行 `LLMExtractor` 的 `default` prompt，不接结构化抽取器和 trusted-KG 后端 |
| `LLMExtractor one-shot only` | 仅运行 `LLMExtractor` 的 `generic_oneshot_v1` prompt，不接结构化抽取器和 trusted-KG 后端 |
| `EDC-style extractor only` | 使用仓库内 EDC prompt/template 复现的抽取前端，作为独立候选方法评估 |
| `CoDe-KG-style extractor only` | 使用仓库内 CoDe-KG 风格的 coreference、sentence simplification 和 LLM triple extraction 前端，作为独立候选方法评估 |

### 3.3 官方导出口径

| 数据集 | decision filter | confidence field | top-k | review export |
| --- | --- | --- | ---: | --- |
| CaRB | `accept_correct` | `raw` | 5 | `surface` |
| OIE2016 | `all` | `raw` | no cap | `surface` |
| Re-OIE2016 | `all` | `extraction` | 3 | `surface` |

`surface` 只影响经过二审规范化的候选：官方 scorer 使用复核前的原始 subject/relation/object，trusted KG 仍使用复核后的规范化 triple。

## 4. 主实验结果

结果目录：

- KGC Default 真实 API 二审 run：`results/main_method_benchmark/main_three_kgc_default_api_review_v2/`
- 六方法同口径比较：`results/main_method_benchmark/main_three_api_review_comparison_v1/`

### 4.1 官方 OpenIE 指标

| 数据集 | 方法 | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| CaRB | KGC Default (structured + LLM-aux + trusted backend) | 0.7136 | 0.3807 | 0.4965 |
| CaRB | StructuredTupleExtractor only | 0.3481 | 0.2402 | 0.2842 |
| CaRB | LLMExtractor zero-shot only | 0.6391 | 0.3978 | 0.4903 |
| CaRB | LLMExtractor one-shot only | 0.7382 | 0.3943 | 0.5141 |
| CaRB | EDC-style extractor only | 0.2507 | 0.0862 | 0.1283 |
| CaRB | CoDe-KG-style extractor only | 0.6149 | 0.0953 | 0.1651 |
| OIE2016 | KGC Default (structured + LLM-aux + trusted backend) | 0.6338 | 0.6138 | 0.6236 |
| OIE2016 | StructuredTupleExtractor only | 0.5783 | 0.5534 | 0.5656 |
| OIE2016 | LLMExtractor zero-shot only | 0.5794 | 0.4655 | 0.5163 |
| OIE2016 | LLMExtractor one-shot only | 0.7179 | 0.4695 | 0.5678 |
| OIE2016 | EDC-style extractor only | 0.0345 | 0.0013 | 0.0025 |
| OIE2016 | CoDe-KG-style extractor only | 0.4517 | 0.0492 | 0.0887 |
| Re-OIE2016 | KGC Default (structured + LLM-aux + trusted backend) | 0.6720 | 0.6149 | 0.6422 |
| Re-OIE2016 | StructuredTupleExtractor only | 0.6495 | 0.5929 | 0.6199 |
| Re-OIE2016 | LLMExtractor zero-shot only | 0.6510 | 0.5269 | 0.5824 |
| Re-OIE2016 | LLMExtractor one-shot only | 0.7728 | 0.5393 | 0.6353 |
| Re-OIE2016 | EDC-style extractor only | 0.0465 | 0.0020 | 0.0038 |
| Re-OIE2016 | CoDe-KG-style extractor only | 0.5583 | 0.0494 | 0.0908 |

结论：

- OIE2016 上，`KGC Default` F1 为 0.6236，超过最强 baseline `LLMExtractor one-shot only` 的 0.5678。
- Re-OIE2016 上，`KGC Default` F1 为 0.6422，略高于 `LLMExtractor one-shot only` 的 0.6353。
- CaRB 上，`KGC Default` F1 为 0.4965，高于 zero-shot LLM、structured-only、EDC-style 和 CoDe-KG-style，但低于 `LLMExtractor one-shot only` 的 0.5141。

因此，当前结果不能写成“所有数据集上超过所有方法”。更准确的表述是：

```text
KGC Default 在 OIE2016 和 Re-OIE2016 上成为同口径最优方法；
在 CaRB 上接近但仍低于 LLMExtractor one-shot only。整体上，
KGC 已经稳定超过 structured-only、zero-shot LLM、EDC-style 和
CoDe-KG-style 前端，并在两个 Span-OIE 数据集上超过 one-shot LLM 前端。
```

### 4.2 KGC Default 内部指标

| 数据集 | OpenIE F1 | AUC-PR | ECE | KG MRR |
| --- | ---: | ---: | ---: | ---: |
| CaRB | 0.4727 | 0.8523 | 0.1026 | 0.7219 |
| OIE2016 | 0.4469 | 0.7534 | 0.1802 | 0.7864 |
| Re-OIE2016 | 0.5108 | 0.8455 | 0.1751 | 0.8125 |

内部 OpenIE F1 使用仓库内 approximate triple matching，不等同于官方 scorer；官方结论以第 4.1 节为准。

### 4.3 CorrectDecisionReviewer 效果

| 数据集 | reviewed | promoted_to_accept | rejected | normalized | normalized_promoted |
| --- | ---: | ---: | ---: | ---: | ---: |
| CaRB | 420 | 99 | 274 | 149 | 95 |
| OIE2016 | 850 | 309 | 457 | 346 | 251 |
| Re-OIE2016 | 1639 | 995 | 509 | 833 | 715 |

二审显著改变了 KG 写回分布，尤其在 Re-OIE2016 上把 995 个 revise/correct 候选提升到 accepted。需要注意的是，二审规范化会把一些关系从 surface OpenIE 形式改成 schema 风格，例如 `were_charged_with` 变为 `charged_with`。这有利于 KG 归一化，但会影响官方 scorer 的词面匹配。因此当前实现采用“KG 内部规范化、官方导出 surface”的双口径输出。

### 4.4 ReGen 对比核查

本轮按用户给定线索核查了两个 ReGen 仓库：

| 线索 | 仓库 | 核查结果 | 是否可作为 CaRB/OIE2016/Re-OIE2016 外部基线 |
| --- | --- | --- | --- |
| 用户给定代码 | `https://github.com/yueyu1030/ReGen` | README 标题为 `ReGen: Zero-Shot Text Classification via Training Data Generation with Progressive Dense Retrieval`，任务是文本分类，不是 text-to-graph 或 OpenIE。当前环境运行 `classification/main.py --help` 也因 `transformers.AdamW` 已移除而失败。 | 否 |
| 论文标题对应官方代码 | `https://github.com/IBM/regen` | README 与 EMNLP 2021 论文一致，任务是 WebNLG/TekGen 上的 T2G/G2T 生成；官方脚本只接受 `webnlg`/`tekgen` 与 `testA/testB/valA/valB`，不支持 CaRB/OIE2016/Re-OIE2016。当前环境运行 `generate.py --help` 和 `train.py --help` 因缺少 `configargparse` 失败；即使补齐依赖，也需要 Python 3.8、PyTorch 1.7.1、transformers 4.2.2、已训练 `state_path`，并且官方 WebNLG T2G 文档说明生成阶段需要 GPU。 | 否 |

因此，不能把 ReGen 直接写入第 4.1 节的同口径官方 OpenIE 表，也不能声称“已在主三 OpenIE 数据集上跑通 ReGen 并证明 KGC 超过 ReGen”。更准确的结论是：

```text
ReGen 不是 CaRB/OIE2016/Re-OIE2016 的可直接复现 OpenIE 基线。
用户给定仓库与论文标题不匹配；标题对应官方仓库只覆盖 WebNLG/TekGen 的生成任务。
在当前主三全量 OpenIE 口径下，KGC Default 有有效官方 scorer 结果：
CaRB F1=0.4965，OIE2016 F1=0.6236，Re-OIE2016 F1=0.6422。
ReGen 在这些数据集上的官方可比分数为 N/A，而不是一个可以横向排序的数值。
```

作为背景，IBM ReGen 官方 WebNLG T2G 文档给出的参考分数为 CE F1=0.7011、SCST F1=0.7091。这些数值来自 WebNLG 2020 text-to-graph 图生成评测，不使用 CaRB/OIE2016/Re-OIE2016 官方 OpenIE scorer，不能与第 4.1 节横向比较。

## 5. LSOIE 补充实验

LSOIE 使用 exact tuple matching，不与主三数据集的官方 PR scorer 横向比较。

| 设置 | Precision | Recall | F1 | AUC-PR |
| --- | ---: | ---: | ---: | ---: |
| LSOIE explicit profile | 0.1833 | 0.3105 | 0.2305 | 0.0784 |
| LSOIE locked profile | 0.1873 | 0.3096 | 0.2334 | 0.0790 |

结果文件：

- `results/lsoie_tuned_export_v2/lsoie_paper_eval_cross_eval_lsoie_lsoie_explicit_v1_full_20260506_183802.json`
- `results/lsoie_tuned_export_v2/lsoie_paper_eval_cross_eval_lsoie_lsoie_locked_v1_filter_full_20260506_183802.json`

## 6. 下游可靠性实验

WebNLG/KELM 下游 QA 与 claim verification 未在本轮真实 API 重跑中更新，以下为仓库中保留的已有 API 结果。它们主要说明 trusted KG 作为 RAG 约束层时的可靠性收益。

### 6.1 Factoid QA

| 数据集 | 系统 | Accuracy | Hallucination | Supported Traceability |
| --- | --- | ---: | ---: | ---: |
| WebNLG | text_rag | 0.8167 | 0.7627 | 0.2373 |
| WebNLG | rag_kg_trusted | 0.9000 | 0.3051 | 0.6949 |
| KELM | text_rag | 0.9400 | 0.9082 | 0.0918 |
| KELM | rag_kg_trusted | 0.9400 | 0.7959 | 0.2041 |

### 6.2 Claim Verification

| 数据集 | 系统 | Accuracy | Macro-F1 | Hallucination | Prediction Traceability |
| --- | --- | ---: | ---: | ---: | ---: |
| WebNLG | text_rag | 0.9556 | 0.9482 | 0.8235 | 0.1765 |
| WebNLG | rag_kg_trusted | 0.9667 | 0.9617 | 0.4423 | 0.5577 |
| KELM | text_rag | 0.8333 | 0.8317 | 0.9138 | 0.0862 |
| KELM | rag_kg_trusted | 0.8500 | 0.8503 | 0.8333 | 0.1667 |

## 7. 局限性

1. CaRB 仍未超过 `LLMExtractor one-shot only`。下一步需要改进候选生成和 CaRB-specific prompt，而不是只调后处理导出。
2. 二审规范化提升 KG 一致性，但官方 OpenIE scorer 偏好 surface span，因此必须区分 KG 写回和官方导出。
3. EDC-style 与 CoDe-KG-style 是仓库内工程复现前端，不应表述为原论文官方模型结果。
4. ReGen 本轮只完成适配性核查，没有主三 OpenIE 数据集上的可比官方分数；它不应被写入同口径排序表，也不能被用作“已跑通并被 KGC 超过”的外部基线。
5. WebNLG/KELM 下游结果本轮未重跑，应作为补充可靠性证据，而不是主 OpenIE 结论。

## 8. 可复现命令与产物

真实 API KGC Default 主三数据集：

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

六方法同口径官方比较：

```text
results/main_method_benchmark/main_three_api_review_comparison_v1/
```

KGC-only 导出调优：

```text
results/tune_kgc_api_review_v2/
results/tune_kgc_api_review_surface_export_v1/
```

ReGen 核查命令：

```powershell
git clone https://github.com/yueyu1030/ReGen.git external_models/ReGen_yueyu1030
git clone https://github.com/IBM/regen.git external_models/ReGen_IBM
py -3 external_models\ReGen_yueyu1030\classification\main.py --help
py -3 external_models\ReGen_IBM\generate.py --help
py -3 external_models\ReGen_IBM\train.py --help
```

核查结论：`yueyu1030/ReGen` 是文本分类 ReGen；`IBM/regen` 是论文标题对应官方实现，但只支持 WebNLG/TekGen 的 T2G/G2T，并且当前环境缺少其旧版依赖和训练 checkpoint，无法在主三 OpenIE 数据集上形成可比外部基线。

当前建议摘要：

```text
KGC Default 是一个 structured extractor + LLM auxiliary + trusted-KG 后端的混合框架。
在最新真实 API 二审设置下，它在 OIE2016 和 Re-OIE2016 上取得同口径第一，
在 CaRB 上仍低于 one-shot LLM 前端。CorrectDecisionReviewer 能把大量 revise/correct
候选规范化并提升为 accepted facts，但官方 OpenIE 评测需要使用 surface export，避免
KG 规范化关系损伤词面 scorer 匹配。ReGen 与主三 OpenIE 评测不构成同口径可比基线；
目前只能记录为适配性核查未通过，而不能记录为 KGC 已在主三数据集上实际超过 ReGen。
```
