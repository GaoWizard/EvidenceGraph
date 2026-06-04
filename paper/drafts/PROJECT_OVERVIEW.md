# 项目总览

## 0. 2026-03-31 汇报版摘要

### 0.1 项目一句话

当前项目不是单纯做 OpenIE 抽取，而是在构建一条从 `开放式信息抽取 -> verifier -> calibration -> risk control -> trusted KG -> KG-QA / KG-enhanced QA` 的可信知识图谱主线。

### 0.2 当前模块划分

- `Stage 1: Multi-Granularity OpenIE Candidate Generation`
  - 负责从原始文本中生成高覆盖候选三元组
  - 由 `RuleExtractor / StructuredTupleExtractor / ClauseExtractor / LLM fallback` 组成
- `Stage 2: Unified Multi-Evidence Scoring`
  - 负责联合建模语义支持、语义反驳、类型约束、图一致性、抽取器一致性和 LLM verifier 信号
  - 输出统一的 `EvidenceVector`
- `Stage 3: Confidence Calibration and Risk-Aware Decision`
  - 负责置信度校准、不确定性估计和风险分层
  - 输出 `accept / correct / abstain / reject`
- `Stage 4: Trusted KG Construction`
  - 负责将高可信事实注入图结构，并保留低可信、冲突和拒绝事实用于后续分析
- `Downstream QA Evaluation Layer`
  - 负责把 `raw KG / verified KG / trusted KG` 接到 `factoid QA` 和 `claim verification` 上
  - 对比 `vanilla LLM QA / text RAG / KG-based QA`

### 0.3 当前最重要结论

- 在抽取层，当前主线已经完成多数据集评测、官方 scorer 对接和外部系统 replay，对“结构化抽取 + LLM verifier”路线做了系统验证。
- 在下游 QA 层，`trusted KG` 已经明显优于 `vanilla LLM QA`，并且比 `raw KG` / `verified KG` 更强调保守回答、证据可追溯性和置信度合理性。
- `text RAG` 目前在 `WebNLG factoid QA` 上仍然有最高的 raw accuracy，但这主要来自更高的 coverage，不代表它在可追溯性和幻觉控制上更强。
- 因此，本项目当前最合理的主结论不是“trusted KG 在所有任务上 raw accuracy 最高”，而是“trusted KG 在 reliability-oriented metrics 上更强”。

---

## 1. 项目目标

当前项目的核心目标是构建一条面向“可信知识图谱”的信息抽取主线：

```text
原始文本
  -> 开放式信息抽取
  -> 三元组 + 置信度
  -> 结构化知识图谱
```

当前设计原则是：

- Stage 1 以结构化抽取器作为主通道；
- LLM 不再作为唯一主抽取器，而主要承担验证、一致性判断和补充召回；
- 输出不仅包含三元组，还包含置信度、证据特征和风险控制结果。

---

## 2. 当前整体流程

当前系统流程如下：

```text
输入文本
  -> TextSegmenter
  -> Stage 1 多粒度抽取
     - RuleExtractor
     - StructuredTupleExtractor
     - ClauseExtractor
     - LLM fallback
  -> 候选合并 / 去重 / 压缩
  -> Stage 2 多证据评分
     - 语义支持 / 反驳
     - LLMConsistencyVerifier
     - 类型约束
     - 图结构证据
  -> Stage 3 置信度校准
     - 不确定性估计
     - 证据向量加权
     - Platt / Isotonic 校准
     - 风险控制
  -> Stage 4 输出
     - accept / low-confidence / contradictory / reject
  -> KG构建
```

---

## 3. 文件架构

### 3.1 顶层目录

```text
KGC/
├─ main.py
├─ trusted_kg/
├─ data/
├─ results/
├─ external_models/
├─ Others/
├─ run_carb_official_eval.py
├─ run_oie_official_eval.py
├─ run_lsoie_paper_eval.py
└─ run_cross_dataset_eval.py
```

### 3.2 核心实现目录

`trusted_kg/` 是当前主干实现，主要包括：

```text
trusted_kg/
├─ config.py                  # 全局配置
├─ profiles.py                # 数据集配置模板
├─ datasets.py                # 统一数据加载
├─ benchmark_data.py          # benchmark 下载、准备与适配
├─ openie_stage.py            # Stage 1 抽取主调度
├─ evidence.py                # 证据向量与加权聚合
├─ verifier.py                # LLM 一致性验证器
├─ calibration.py             # 不确定性、校准、风险控制
├─ kg_builder.py              # KG构建与图一致性
├─ evaluation.py              # 统一内部评测
├─ lsoie_exact_eval.py        # LSOIE 论文风格 exact tuple 评测
├─ pipeline.py                # 端到端主流程
├─ text_segmenter.py          # 句子/子句切分
├─ types.py                   # 数据结构定义
└─ extractors/
   ├─ rule_extractor.py
   ├─ structured_extractor.py
   ├─ clause_extractor.py
   ├─ llm_extractor.py
   └─ benchmark_replay_extractor.py
```

### 3.3 其他重要目录

- `external_models/`
  - 存放从 GitHub 拉下来的外部 OpenIE / SOTA 代码仓库
  - 当前主要用于检查实现、复用公开 benchmark 输出、做 replay 对比

- `Others/legacy_hypothesis_pipeline/`
  - 旧版 LLM-heavy 主流程
  - 已保留，不再作为当前主干

- `Others/kgc_pipeline_draft/`
  - 旧版草稿代码

- `results/`
  - 存放全部实验结果、官方 scorer 输出、样本输出、对比实验结果

---

## 4. 当前抽取架构说明

### 4.1 默认抽取器布局

当前 Stage 1 由以下几路组成：

- `RuleExtractor`
  - 高精度、低召回
  - 适合处理数字、时间、显式模式

- `StructuredTupleExtractor`
  - 当前主抽取器
  - 重点控制谓词边界和参数边界
  - 相比纯 LLM 抽取，更接近结构化 OpenIE 方法

- `ClauseExtractor`
  - 用于补充长句、嵌套句、并列结构中的遗漏关系

- `LLMExtractor`
  - 当前只作为 fallback
  - 不再作为默认主抽取器

- `LLMConsistencyVerifier`
  - 对候选三元组进行支持/反驳判断
  - 为后续 evidence vector 提供语义证据

### 4.2 外部基线支持

当前框架已经支持通过 replay 的方式接入外部系统公开输出：

- `benchmark_replay_extractor.py`

当前已用于：

- replay `DetIE` 的公开 benchmark 输出
- replay `CompactIE` 的公开 benchmark 输出

这使得不同抽取器可以在同一套 Stage 2 / Stage 3 / KG 构建流程下进行公平比较。

### 4.3 项目架构抽象（论文表述版）

如果从论文写作而不是工程实现的角度看，当前项目可以抽象为一个四阶段可信 OpenIE-KG 架构：

```text
Input Text
  -> Stage 1: Multi-Granularity OpenIE Candidate Generation
  -> Stage 2: Unified Multi-Evidence Scoring
  -> Stage 3: Confidence Calibration and Risk-Aware Decision
  -> Stage 4: Trusted KG Construction and Benchmark-Aware Export
```

各阶段的职责可以进一步概括为：

- `Stage 1`
  - 面向开放文本生成高覆盖候选三元组
  - 通过 `rule / structured / clause / llm fallback` 建立“结构化主通道 + LLM 辅助补召回”的架构

- `Stage 2`
  - 将异构证据统一映射为 `EvidenceVector`
  - 联合建模语义支持、语义反驳、类型约束、图一致性、抽取器一致性、LLM verifier 信号

- `Stage 3`
  - 对证据得分做 `Platt / Isotonic` 校准
  - 显式建模 epistemic / aleatoric uncertainty
  - 通过 `accept / correct / abstain / reject` 风险分层控制输出质量

- `Stage 4`
  - 将高置信三元组注入 KG
  - 提供内部统一评测、官方 benchmark scorer 导出、以及面向不同 benchmark 的 profile 化导出策略

### 4.4 主要创新点（按 CCF-A 论文标准归纳）

如果按 CCF-A 论文常见审稿标准来归纳，当前项目的创新点更偏 **“系统性方法创新 + 可信性建模创新”**，而不是单纯依赖一个新的神经网络 backbone。

主要创新点可以概括为：

- `创新点 1：问题定义从“抽取更高 F1”扩展为“构建可信 OpenIE-KG 主线”`
  - 当前工作不把 OpenIE 视为终点，而把它放到“候选抽取 -> 证据聚合 -> 校准 -> 风险控制 -> KG 构建”的完整链路中
  - 这使得评价目标从单一抽取分数扩展到 `confidence quality / calibration / KG quality`

- `创新点 2：统一多证据表示`
  - 使用统一的 `EvidenceVector` 把规则信号、结构化抽取信号、LLM verifier 信号、类型约束、图一致性、抽取器一致性放在同一评分空间中
  - 这比单一路径打分更接近可信 IE / trustworthy IE 的研究方向

- `创新点 3：把 calibration 与 abstention 显式纳入 OpenIE 主线`
  - 当前系统不是只给一个 confidence 分数，而是继续做校准与风险分层
  - 这让输出具备 `accept / correct / abstain / reject` 的决策语义，而不是仅仅“分高或分低”

- `创新点 4：结构化主抽取器 + LLM verifier / fallback 的角色分离`
  - 当前架构有意避免“纯 LLM 端到端抽取”作为唯一主路径
  - LLM 主要承担验证、一致性判断与补召回，结构化抽取承担主要候选生成
  - 这是一种面向可控性与稳定性的体系化设计

- `创新点 5：extractor-agnostic 的统一对比框架`
  - 当前仓库不仅能跑自有主线，也能 replay 外部系统输出并接入同一套可信 KG 后处理链路
  - 这使得“抽取器替换”和“可信后端是否稳健”可以被拆开验证

- `创新点 6：benchmark-aware 官方导出与 profile 化调度`
  - 当前系统不仅有内部统一指标，还支持官方 scorer 导出
  - 并且不同 benchmark 可以采用不同的 profile、不同的 precision/recall trade-off、不同的导出策略
  - 这对论文中的严谨对比和 error analysis 很关键

---

## 5. 当前已使用的数据集

当前项目已经接入或支持以下数据集：

### 5.1 OpenIE 主评测数据集

- `CaRB`
  - 当前最核心的 OpenIE benchmark
  - 支持官方 scorer

- `OIE2016`
  - 经典 OpenIE benchmark
  - 支持官方 scorer

- `Re-OIE2016`
  - OIE2016 修正版
  - 支持官方 scorer

- `LSOIE`
  - 大规模 OpenIE benchmark
  - 支持内部 triple 评测和论文风格 exact tuple 评测

### 5.2 其他数据集

- `NYT10`
  - 远程监督关系抽取数据集
  - 当前主要用于鲁棒性和置信度分析

- `WEB-NLG`
  - 文本到图谱 / 图谱到文本相关数据集
  - 当前主要作为 KG 相关辅助评测

### 5.3 本地相关路径

- `data/openie_benchmarks/`
- `data/webnlg-dataset/`

---

## 6. 当前评测方式

### 6.1 内部统一评测指标

当前项目内部统一保留以下指标：

- OpenIE 质量
  - Precision
  - Recall
  - F1

- 置信度质量
  - AUC-PR
  - ECE

- KG 质量
  - Hits@1
  - Hits@3
  - Hits@10
  - MRR

### 6.2 官方 benchmark 指标

当前已打通：

- `CaRB`
  - 通过 `run_carb_official_eval.py` 跑官方 scorer

- `OIE2016 / Re-OIE2016`
  - 通过 `run_oie_official_eval.py` 跑官方 scorer

- `LSOIE`
  - 通过 `run_lsoie_paper_eval.py` 跑更接近论文定义的 exact tuple 评测

---

## 7. 当前已跑结果

下面汇总的是当前仓库中已经落地的主要结果。为了避免混淆，这里分为两类：

- `内部指标`：项目统一评测下的 OpenIE / Confidence / KG 指标
- `官方指标`：CaRB、OIE2016、Re-OIE2016 对应 benchmark 官方 scorer 的最佳 F1

### 7.1 当前主线内部指标

| 数据集 | Precision | Recall | F1 | AUC-PR | ECE | Hits@1 | Hits@3 | Hits@10 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CaRB | 0.3835 | 0.4688 | 0.4219 | 0.8083 | 0.1099 | 0.5417 | 0.7500 | 0.8542 | 0.6594 |
| OIE2016 | 0.2676 | 0.5413 | 0.3582 | 0.5914 | 0.0654 | 0.5957 | 0.7304 | 0.8087 | 0.6761 |
| Re-OIE2016 | 0.5135 | 0.7322 | 0.6037 | 0.8288 | 0.0310 | 0.5427 | 0.6829 | 0.7530 | 0.6214 |
| LSOIE | 0.5468 | 0.4600 | 0.4997 | 0.7761 | 0.0075 | 0.3333 | 0.6201 | 0.8752 | 0.5126 |
| WEB-NLG | 0.3160 | 0.4837 | 0.3823 | 0.6106 | 0.2360 | 0.2334 | 0.4211 | 0.6436 | 0.3653 |

说明：

- `LSOIE` 上述数值是当前项目内部 triple-based 统一指标，不等同于论文中的 exact tuple 评测分数。

### 7.2 最新官方 benchmark 指标（`2026-03-30` rerun）

| 数据集 | 官方 Precision | 官方 Recall | 官方 F1 |
| --- | --- | --- | --- |
| CaRB | 0.6430 | 0.4100 | 0.5010 |
| OIE2016 | 0.6214 | 0.6295 | 0.6255 |
| Re-OIE2016 | 0.7276 | 0.6986 | 0.7128 |

注：上表对应 `2026-03-30` 的最新 rerun，使用的是当前 `precision-first` 导出 profile，更适合回答“当前 precision 是否已经提上去”，不等同于历史最佳 F1。

### 7.3 历史最佳官方 F1 记录

| 数据集 | Precision | Recall | F1 | 说明 |
| --- | --- | --- | --- | --- |
| CaRB | 0.6319 | 0.4168 | 0.5022 | 当前仓库中已记录的 CaRB 历史最佳官方 F1 |
| OIE2016 | 0.5945 | 0.6379 | 0.6155 | 当前仓库中已记录的 OIE2016 历史最佳官方 F1 |
| Re-OIE2016 | 0.7189 | 0.7543 | 0.7362 | 当前仓库中已记录的 Re-OIE2016 历史最佳官方 F1 |

注：`OIE2016` 当前最新 rerun 已经超过历史记录；`CaRB` 和 `Re-OIE2016` 目前仍以这张表作为历史最佳 F1 参考。

### 7.4 与外部公开抽取基线的对比

当前仓库还做了 replay 对比，用于观察外部公开强基线接入同一套可信 KG 流程后的表现。

在 `CaRB` 官方 scorer 上：

| 方法 | 官方 F1 |
| --- | --- |
| 旧版 LLM-heavy 最优 | 0.5378 |
| DetIE263 replay 接入当前框架 | 0.5259 |
| CompactIE replay 接入当前框架 | 0.4211 |

结论：当前主线在 `CaRB` 上仍低于旧版 `LLM-heavy` 最优和 `DetIE263 replay`，但明显高于 `CompactIE replay`。

### 7.5 与公开论文代表结果的差距

以下结果来自公开论文原文，不是统一 leaderboard；不同论文在训练数据与评测口径上并不完全一致，因此这里只作为代表性参考。当前差距默认以 **7.3 的历史最佳官方 F1** 为基准。

代表性公开结果如下：

| 方法 | 论文来源 | OIE2016 F1 | Re-OIE2016 F1 | CaRB F1 | 说明 |
| --- | --- | --- | --- | --- | --- |
| OIE@OIA | ACL 2022 | 0.716 | 0.853 | 0.511 | 三个数据集都给了官方 scorer 结果 |
| Multi2OIE | Findings EMNLP 2020 | - | 0.839 | 0.523 | 论文报告 Re-OIE2016 / CaRB；OIE2016 未单独报告 |
| DragonIE | Findings EMNLP 2022 | - | - | 0.551 | 该结果来自论文中的 CaRB out-of-domain 设置，训练数据为 OpenIE4，口径与前两者不完全一致 |

按当前仓库历史最佳结果估算，与公开强结果的差距大致为：

| 数据集 | 当前仓库历史最佳 F1 | 代表性公开结果 | F1 差距 |
| --- | --- | --- | --- |
| CaRB | 0.5022 | 0.511 `OIE@OIA` | -0.0088 |
| CaRB | 0.5022 | 0.551 `DragonIE` | -0.0488 |
| OIE2016 | 0.6155 | 0.716 `OIE@OIA` | -0.1005 |
| Re-OIE2016 | 0.7362 | 0.853 `OIE@OIA` | -0.1168 |

简要判断：

- `CaRB`：离较强公开结果的差距约为 `0.9 ~ 4.9` 个 F1 点；
- `OIE2016`：差距约 `10.1` 个 F1 点；
- `Re-OIE2016`：差距约 `10.3 ~ 11.7` 个 F1 点。

本节引用的公开来源：

- `OIE@OIA: an Adaptable and Efficient Open Information Extraction Framework`, ACL 2022: https://aclanthology.org/2022.acl-long.430.pdf
- `Multi^2OIE: Multilingual Open Information Extraction Based on Multi-Head Attention with BERT`, Findings EMNLP 2020: https://aclanthology.org/2020.findings-emnlp.99.pdf
- `Towards Generalized Open Information Extraction`, Findings EMNLP 2022: https://aclanthology.org/2022.findings-emnlp.103.pdf

### 7.6 已完成的 KG-QA / KG-enhanced QA 结果

为了验证“经过 verifier 和 calibration 后的 KG 是否真的更可信”，当前已经补完两类下游实验：

- `Factoid QA`
  - 数据集：`WebNLG`
  - 任务：从单跳事实构造问答
  - 对比系统：`vanilla`、`text_rag`、`kg_raw`、`kg_verified`、`kg_trusted`
- `Claim Verification`
  - 数据集：`WebNLG`
  - 任务：判断 claim 是 `supported / refuted / insufficient`
  - 对比系统：`vanilla`、`text_rag`、`kg_raw`、`kg_verified`、`kg_trusted`

当前最值得汇报的结果如下。

#### 7.6.1 Factoid QA：WebNLG / 100 samples / 60 questions

结果文件：
- `results/qa_webnlg_pilot100_top1_v5_full/qa_eval_report_20260331_103354.json`

| 系统 | Coverage | Overall Acc. | Answered Acc. | Hallucination | Supported Traceability |
| --- | --- | --- | --- | --- | --- |
| vanilla | 0.717 | 0.333 | 0.465 | 1.000 | 0.000 |
| text_rag | 0.983 | 0.817 | 0.831 | 0.763 | 0.237 |
| kg_raw | 0.550 | 0.383 | 0.697 | 0.212 | 0.788 |
| kg_verified | 0.600 | 0.433 | 0.722 | 0.194 | 0.806 |
| kg_trusted | 0.500 | 0.417 | 0.833 | 0.200 | 0.800 |

解释：

- `text_rag` 在这组数据上 raw accuracy 最高，主要因为 coverage 接近 100%。
- `kg_trusted` 已经明显高于 `vanilla`，不再出现“准确率掉到和 vanilla 差不多”的问题。
- `kg_trusted` 的 `answered accuracy` 最高，说明它一旦回答，正确率是最强的。
- `kg_trusted` 在 `hallucination` 和 `traceability` 上明显优于 `vanilla`，也明显优于 `text_rag`。
- `kg_verified` 当前在 raw factoid accuracy 上略高于 `kg_trusted`，说明 `trusted KG` 目前的主要代价仍然是 coverage。

#### 7.6.2 Claim Verification：WebNLG / 100 samples / 90 claims

结果文件：
- `results/claim_webnlg_pilot100_top1_v5_full/claim_eval_report_20260331_103413.json`

| 系统 | Accuracy | Macro-F1 | Hallucination | Prediction Traceability |
| --- | --- | --- | --- | --- |
| vanilla | 0.522 | 0.532 | 1.000 | 0.000 |
| text_rag | 0.767 | 0.764 | 0.868 | 0.132 |
| kg_raw | 0.700 | 0.691 | 0.312 | 0.688 |
| kg_verified | 0.700 | 0.691 | 0.312 | 0.688 |
| kg_trusted | 0.678 | 0.659 | 0.214 | 0.786 |

解释：

- `kg_trusted` 同样明显高于 `vanilla`。
- `kg_raw / kg_verified / kg_trusted` 都比 `text_rag` 更可追溯、幻觉更少。
- `kg_trusted` 不是最高 raw accuracy，但在“少乱答、证据更干净”这件事上最符合可信 KG 的目标。

#### 7.6.3 当前可汇报的总体结论

- `verifier + calibration` 的增益目前最稳定地体现在：`hallucination` 更低、`traceability` 更高、`confidence` 更合理。
- `trusted KG` 相比 `raw KG` 和 `verified KG`，还没有在所有设置下都拿到最高 raw accuracy。
- `text_rag` 更像是高 coverage 基线，而不是可信度基线；它说明“只做文本检索也能答对很多题”，但不代表证据更可靠。
- 因此，当前最适合汇报的主结论是：  
  `trusted KG improves answer reliability, evidence traceability, and confidence quality, while text RAG remains stronger on raw answer accuracy in WebNLG-style factoid QA.`

---

## 8. 当前项目状态

当前项目已经完成：

- 围绕可信 KG 主线进行了整体重构；
- 旧版无关主流程已归档到 `Others/`；
- `CaRB` 和 `OIE2016` 已经在当前新框架下完成全量评测；
- 外部公开基线输出已经可以接入当前框架进行 replay 对比；
- 已经验证“抽取器替换”对同一套可信 KG 流程的影响；
- 已经完成 `KG-QA / KG-enhanced QA` 的第一轮下游验证；
- 已经拿到 `factoid QA` 和 `claim verification` 两类可信度结果。

当前一个重要结论是：

- 纯 LLM 抽取不是唯一可行方案；
- 结构化抽取或外部 OpenIE 基线更适合承担 Stage 1；
- LLM 更适合作为 verifier、consistency judge、fallback；
- `trusted KG` 的当前优势主要体现在 reliability，而不是绝对 raw accuracy；
- `text_rag` 应作为强覆盖率基线保留，但不能代替对 `raw / verified / trusted KG` 的内部比较。

### 8.1 按 CCF-A 标准看当前工作的定位

如果按照 CCF-A 会议/期刊常见的审稿标准来看，通常至少会同时看五个方面：

- `问题重要性`
- `方法新颖性`
- `技术严谨性`
- `实验充分性`
- `可复现性与说服力`

对照这五点，当前项目更准确的定位是：

- `问题重要性：高`
  - “可信信息抽取 / 可信知识图谱”本身是有研究价值的问题
  - 相比只追求抽取 F1，把 calibration、risk control、KG 质量纳入统一框架更有论文价值

- `方法新颖性：中等偏上，但主要是系统性创新`
  - 当前亮点在于多阶段可信架构、统一证据建模、校准与风险控制、benchmark-aware 导出
  - 但它还不是一个“只看模型结构就足以成立”的全新基础模型贡献
  - 如果投 CCF-A，更适合包装成 **系统 + 方法** 的论文，而不是单纯抽取模型论文

- `技术严谨性：中等`
  - 已经具备多数据集、官方 scorer、内部指标、回放基线、置信度评估等基础条件
  - 但如果要达到更稳妥的 CCF-A 标准，还需要更完整的 formalization、ablation、误差分类、显著性分析

- `实验充分性：当前仍不足`
  - 目前最强的缺口不是代码，而是实验闭环
  - 还需要补足：
    - 与更多公开强基线的统一口径比较
    - 每个模块的消融实验
    - calibration / abstention 对最终 KG 或 QA 的增益验证
    - 不同 profile 下 precision-recall trade-off 的系统分析

- `可复现性：较好`
  - 当前仓库已经具备清晰的模块划分、官方 scorer 脚本、结果保存路径、benchmark 适配与 replay 机制
  - 这一点对 CCF-A 审稿是加分项

因此，一个更直接的结论是：

- 当前项目已经不是普通工程脚本，而是有明确论文潜力的研究型系统原型；
- 但如果严格按 CCF-A 标准看，**现在更像“有较强方法意识和实验基础的论文雏形”**，还不能直接等同于“已经达到可投稿状态”；
- 真正决定能否达到 CCF-A 水平的，不只是继续提几个 benchmark 点数，而是要把“可信性建模”这条主线通过更完整的实验和论证立住。

---

## 9. 后续工作

### 9.1 已完成的 KG-QA 验证，以及下一步怎么做

这部分已经从“计划”推进到了“已完成第一轮实验”。

当前已经完成的内容包括：

- 把 `raw KG / verified KG / trusted KG` 接到了 `factoid QA`
- 把 `raw KG / verified KG / trusted KG` 接到了 `claim verification`
- 和 `vanilla LLM QA`、`text_rag` 做了同口径比较
- 输出了 `accuracy / answered accuracy / hallucination / traceability / ECE / Brier`

当前已回答的核心问题：

- `trusted KG` 是否比 `vanilla LLM QA` 更可信：`是`
- `trusted KG` 是否比 `text_rag` 更高 raw accuracy：`目前不是`
- `trusted KG` 是否比 `raw KG` 更少幻觉、更可追溯：`是`
- `trusted KG` 是否比 `raw KG` / `verified KG` 的置信度更合理：`是，但还需要更大规模验证`

当前这部分最合理的后续工作，不是“是否要接 QA”，而是继续提高 `trusted KG` 的 coverage，重点包括：

- relation normalization
- inverse relation / direction repair
- subject-relation entanglement 修复
- text-to-KG fallback normalization
- 更大规模 benchmark 和显著性分析

整个下游流程现在已经落地为：

```text
原始文本
  -> 可信三元组
  -> 可信知识图谱
  -> KG-enhanced QA
  -> 回答 + 支撑路径 + 置信度
```

### 9.2 与其他抽取方法做系统比较

后续需要系统比较的抽取方法包括：

- `OpenIE6`
- `DetIE`
- `CompactIE`
- 当前 `StructuredTupleExtractor`
- 旧版 LLM-heavy 抽取主线

建议比较层次：

- 直接 benchmark 抽取指标
- 经过同一套 evidence / calibration / KG 流程后的结果
- 最终 KG 质量
- 最终 KG-QA 效果

当前仓库已经具备：

- 基于 replay 的外部系统对比能力

下一步需要进一步完成：

- 真正把外部模型跑起来，而不只是 replay 它们的公开输出

### 9.3 强化 Stage 1 结构化抽取器

当前 `StructuredTupleExtractor` 仍然是工程化、启发式的实现，不是真正训练出来的 SOTA 抽取器。

后续可加强的方向包括：

- role-aware tuple extraction
- predicate boundary repair
- argument boundary normalization
- tuple 到 triple 的更稳定投影

这些方向对于以下任务尤其重要：

- `LSOIE`
- exact tuple matching
- 多数据集泛化

### 9.4 更强的全局可信建模

后续还可以继续增强：

- 图冲突检测
- 冲突聚类与冲突解决
- 基于目标精度约束的 abstention 优化
- 图一致性感知的 reranking

---

## 10. 后续建议的实验表

后续可以整理成如下对比表：

| 系统 | 抽取器类型 | CaRB | OIE2016 | Re-OIE2016 | LSOIE | AUC-PR | ECE | KG Hits@10 | QA factuality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 旧版主线 | LLM-heavy |  |  |  |  |  |  |  |  |
| 当前主线 | Structured + LLM verifier |  |  |  |  |  |  |  |  |
| OpenIE6 + trusted KG | 结构化抽取 |  |  |  |  |  |  |  |  |
| DetIE + trusted KG | 结构化抽取 |  |  |  |  |  |  |  |  |
| CompactIE + trusted KG | compact 抽取 |  |  |  |  |  |  |  |  |

---

## 11. 总结

当前项目应被理解为：

- 一个“可信知识图谱构建框架”；
- 其中 OpenIE 是 Stage 1；
- 真正的方法亮点在于：
  - 多证据评分
  - 置信度校准
  - 风险控制
  - 图一致性判断

因此，后续最重要的不只是继续提高抽取 F1，而是验证：

- 最终图谱是否更可信；
- 最终 KG-QA 回答是否更忠实；
- 不同抽取后端接入后，整套可信 KG 流程是否仍然稳定有效。
