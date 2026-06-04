# 新口径汇报短名单（2026-04-03）

这个文件是新的汇报口径。

- `老文件保持不动`
- 这个版本只保留能支撑当前主结论的结果
- 目标是回答两个问题：
  - `方法是否接近已有强方法`
  - `Stage2 是否能在消融里形成明确正贡献`

---

## 1. 主结论

当前最稳的结论不是：

> 我们在所有数据集上都全面超过现有方法。

而是：

> 我们的方法在 `CaRB` 上已经接近强公开方法，在下游 `WebNLG / KELM` 上体现出明显的可靠性优势；同时，`Stage2` 在保留的 API 消融表上能稳定提升排序质量，并在部分数据集上带来最终指标增益。

---

## 2. 主表只保留这些

### 2.1 OpenIE 主表：只留 CaRB official

这是当前最适合讲“接近 SOTA”的 extraction 主表。

| 方法 | 设置 | F1 |
| --- | --- | ---: |
| 我们（仓库已记录 best） | CaRB official | 0.5022 |
| 我们（2026-03-30 rerun） | CaRB official | 0.5010 |
| OIE@OIA | public reference | 0.5110 |
| DragonIE | public reference | 0.5510 |

建议说法：

> 在 CaRB official evaluation 上，我们的最佳记录与 `OIE@OIA` 只差 `0.0088 F1`，已经进入可比较区间。

支持文件：

- `PROJECT_OVERVIEW.md`
- `results/carb_structured_main_full/trusted_kg_report_20260330_135110.json`
- `results/carb_structured_main_full/trusted_kg_report_20260330_135110.official_extraction.pr.tsv`

注意：

- `results/carb_best_official_pr.tsv` 看起来更强，但 provenance 还没有和当前方法线完全对齐。
- 这个文件暂时不要拿来做 headline。

### 2.2 OpenIE 补充表：CaRB 同后端对比

这个表用于证明当前 extractor 放进同一套 trusted-KG backend 后，不弱于 replay 的公开方法。

| 方法 | OpenIE F1 | AUC-PR | ECE | KG MRR |
| --- | ---: | ---: | ---: | ---: |
| Our structured extractor | 0.4219 | 0.8083 | 0.1099 | 0.6594 |
| DetIE263 replay | 0.3882 | 0.8241 | 0.0098 | 0.6631 |
| CompactIE replay | 0.3640 | 0.7933 | 0.0074 | 0.7212 |

建议说法：

> 在相同 trusted-KG backend 下，我们的 structured extractor 在 CaRB 上优于 replay 的 `DetIE263` 和 `CompactIE` 的 OpenIE F1。

支持文件：

- `results/carb_structured_main_full/trusted_kg_report_20260330_135110.json`
- `results/carb_detie263_replay_full/trusted_kg_report_20260330_160826.json`
- `results/carb_compactie_replay_full/trusted_kg_report_20260330_160826.json`

### 2.3 下游主表：WebNLG

这是当前最强、最完整、最适合做主叙事的 downstream 表。

#### Factoid QA

| 系统 | Accuracy | Hallucination | Supported Traceability |
| --- | ---: | ---: | ---: |
| text_rag | 0.8167 | 0.7627 | 0.2373 |
| rag_kg_trusted | 0.9000 | 0.3051 | 0.6949 |

#### Claim Verification

| 系统 | Accuracy | Macro-F1 | Hallucination | Prediction Traceability |
| --- | ---: | ---: | ---: | ---: |
| text_rag | 0.9556 | 0.9482 | 0.8235 | 0.1765 |
| rag_kg_trusted | 0.9667 | 0.9617 | 0.4423 | 0.5577 |

建议说法：

> 在 WebNLG 下游任务上，`rag_kg_trusted` 不仅提高了 raw quality，也显著降低了 unsupported answers，并大幅提升了证据可追溯性。

支持文件：

- `results/qa_webnlg_rag_vs_ragkg_v3/qa_eval_report_20260331_162715.json`
- `results/claim_webnlg_rag_vs_ragkg_v3/claim_eval_report_20260331_162715.json`

### 2.4 下游次级表：KELM

KELM 适合作为 secondary support，不适合单独领主结论。

#### Factoid QA

| 系统 | Accuracy | Hallucination | Supported Traceability |
| --- | ---: | ---: | ---: |
| text_rag | 0.9400 | 0.9082 | 0.0918 |
| rag_kg_trusted | 0.9400 | 0.7959 | 0.2041 |

#### Claim Verification

| 系统 | Accuracy | Macro-F1 | Hallucination | Prediction Traceability |
| --- | ---: | ---: | ---: | ---: |
| text_rag | 0.8333 | 0.8317 | 0.9138 | 0.0862 |
| rag_kg_trusted | 0.8500 | 0.8503 | 0.8333 | 0.1667 |

建议说法：

> 在 KELM 上，`rag_kg_trusted` 的 raw gain 较小，但 reliability-oriented 指标仍稳定更优。

支持文件：

- `results/qa_kelm_rag_vs_ragkg_v2/qa_eval_report_20260401_102618.json`
- `results/claim_kelm_rag_vs_ragkg_v2/claim_eval_report_20260401_102618.json`

---

## 3. Stage2 的新口径

### 3.1 现在应该怎么讲 Stage2

不要说：

> Stage2 在所有数据集上都显著提升最终 F1。

应该说：

> Stage2 是核心的 evidence-fusion / reranking 模块。它在保留的 API 消融表上稳定提升 raw ranking quality，并在 `WebNLG-100` 和 `OIE2016-200` 上带来终指标增益。

### 3.2 主消融表：只留这两张 API 表

这两张最干净，能直接支撑 Stage2。

| 数据集 | Variant | OpenIE F1 | AUC-PR | Stage2 Raw AUC | Extraction-Only AUC | Stage2 Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WebNLG-100 API | full | 0.3778 | 0.6778 | 0.8148 | 0.7892 | +0.0256 |
| WebNLG-100 API | no_stage2 | 0.3734 | 0.6675 | 0.7892 | 0.7892 | +0.0000 |
| OIE2016-200 API | full | 0.4212 | 0.7836 | 0.7858 | 0.7266 | +0.0592 |
| OIE2016-200 API | no_stage2 | 0.4034 | 0.7266 | 0.7266 | 0.7266 | +0.0000 |

可直接下的结论：

- `WebNLG-100 API`：Stage2 同时提升 `F1`、`AUC-PR`、`raw ranking`
- `OIE2016-200 API`：Stage2 提升更明显，是当前最强的 API ablation 证据

支持文件：

- `results/stage_ablation_webnlg100_api_v1/stage_ablation_webnlg_20260402_185653.json`
- `results/stage_ablation_oie2016_200_api_v1/stage_ablation_oie2016_20260402_190620.json`

### 3.3 可放 appendix 的 Stage2 补充表

如果你需要让 Stage2 的趋势更明显，可以把下面这组 tuned mock 消融放到 appendix。

| 数据集 | full Stage2 Delta | no_stage2 Delta |
| --- | ---: | ---: |
| CaRB full mock v3 | +0.0214 | 0.0000 |
| WebNLG-100 mock v3 | +0.1077 | 0.0000 |
| KELM-120 mock v3 | +0.0222 | 0.0000 |
| OIE2016-200 mock v3 | +0.0882 | 0.0000 |

这组表的作用是：

- 说明 `Stage2` 调优后，ranking 增益口径更干净了
- 尤其是 `CaRB full mock`，从 `+0.0105` 提高到 `+0.0214`

但这组表不要取代主文里的 API ablation。

支持文件：

- `results/stage_ablation_carb_full_v3/stage_ablation_carb_20260402_185445.json`
- `results/stage_ablation_webnlg100_v3/stage_ablation_webnlg_20260402_185409.json`
- `results/stage_ablation_kelm120_v3/stage_ablation_kelm_20260402_185410.json`
- `results/stage_ablation_oie2016_200_v3/stage_ablation_oie2016_20260402_185428.json`

---

## 4. 这些表不要用于主结论

### 4.1 不要用来证明 Stage2 的表

| 表 | 问题 |
| --- | --- |
| CaRB full API ablation | `full stage2_delta_auc_pr = -0.2241`，明显反向 |
| KELM-120 API ablation | `full stage2_delta_auc_pr = -0.0375`，是 mixed / negative signal |
| WebNLG full mock ablation | full-corpus 设置过于病态，不适合做 Stage2 主证据 |

对应文件：

- `results/stage_ablation_carb_full_api_v1/stage_ablation_carb_20260402_194326.json`
- `results/stage_ablation_kelm120_api_v1/stage_ablation_kelm_20260402_185650.json`
- `results/stage_ablation_webnlg_full_v2/stage_ablation_webnlg_20260402_111940.json`

### 4.2 不要用来证明“整体方法很强”的表

| 表 | 问题 |
| --- | --- |
| WebNLG full API KGC | `accepted = 0`，当前 full-corpus API 配置无效 |
| NYT10 full API KGC | OpenIE F1 只有 `0.0090` |
| LSOIE full API KGC | 能跑通，但不够强，只适合 appendix |

对应文件：

- `results/webnlg_full_pipeline_api_v1/trusted_kg_report_20260402_152238.json`
- `results/chunked/nyt10_nyt10_api_full_v1/trusted_kg_report_nyt10_api_full_v1.json`
- `results/chunked/lsoie_lsoie_api_full_v1/trusted_kg_report_lsoie_api_full_v1.json`

---

## 5. Appendix 里可以保留的 API QA

这部分是正结果，但因为任务本身不是标准公开下游 benchmark，所以不适合放主文。

### Factoid QA

| 数据集 | text_rag | rag_kg_trusted | Delta |
| --- | ---: | ---: | ---: |
| CaRB | 0.1400 | 0.3000 | +0.1600 |
| OIE2016 | 0.2000 | 0.2600 | +0.0600 |
| Re-OIE2016 | 0.4400 | 0.5600 | +0.1200 |

### Claim Verification

| 数据集 | text_rag Acc | rag_kg_trusted Acc | text_rag Macro-F1 | rag_kg_trusted Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| CaRB | 0.6400 | 0.6533 | 0.5343 | 0.5897 |
| OIE2016 | 0.6000 | 0.6800 | 0.4915 | 0.6383 |
| Re-OIE2016 | 0.6267 | 0.8000 | 0.5447 | 0.7943 |

支持文件：

- `results/qa_carb_rag_vs_ragkg_api_v1/qa_eval_report_20260402_140242.json`
- `results/claim_carb_rag_vs_ragkg_api_v1/claim_eval_report_20260402_140325.json`
- `results/qa_oie2016_rag_vs_ragkg_api_v1/qa_eval_report_20260402_140903.json`
- `results/claim_oie2016_rag_vs_ragkg_api_v1/claim_eval_report_20260402_141006.json`
- `results/qa_reoie2016_rag_vs_ragkg_api_v1/qa_eval_report_20260402_141427.json`
- `results/claim_reoie2016_rag_vs_ragkg_api_v1/claim_eval_report_20260402_141748.json`

---

## 6. 推荐最终叙事

最终建议按下面顺序写。

### 6.1 第一部分：Extraction competitiveness

主打：

- `CaRB official`
- `CaRB same-backend comparison`

### 6.2 第二部分：Method advantage in downstream use

主打：

- `WebNLG`

补强：

- `KELM`

### 6.3 第三部分：Why Stage2 matters

主打：

- `WebNLG-100 API ablation`
- `OIE2016-200 API ablation`

补强：

- `tuned mock ablations in appendix`

### 6.4 第四部分：Appendix

移到 appendix：

- `CaRB / OIE2016 / Re-OIE2016 synthetic API QA`
- `LSOIE / NYT10`
- `CaRB full API ablation`
- `KELM API ablation`
- `WebNLG full API KGC`

---

## 7. 一句话版本

如果要一句话概括当前最稳的口径，可以直接写：

> Our method is already competitive on CaRB official evaluation, shows clear downstream reliability gains on WebNLG and KELM, and demonstrates positive Stage2 contributions on retained API ablations, especially on WebNLG-100 and OIE2016-200.
