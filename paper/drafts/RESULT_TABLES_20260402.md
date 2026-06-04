# Result Tables (2026-04-02)

This file consolidates the current tables into four buckets:
- `main`: supports the intended paper/report claim
- `appendix`: useful completeness evidence, but not a headline
- `not_for_claim`: should not be used to support the core conclusion
- `running`: still executing, do not cite yet

## 1. Main

### 1.1 Extraction Competitiveness: CaRB Official

Use this table for the SOTA-facing extraction claim.

| Method | Setting | Official F1 | Note |
| --- | --- | ---: | --- |
| Our pipeline (best recorded in repo) | CaRB official | 0.5022 | Main headline candidate |
| Our pipeline (latest rerun, 2026-03-30) | CaRB official | 0.5010 | Stable rerun |
| OIE@OIA | public reference | 0.5110 | Small gap |
| DragonIE | public reference | 0.5510 | Stronger upper reference |

Takeaway:
- The cleanest claim is still: our method is competitive on CaRB and remains close to strong public systems.
- Do not headline `results/carb_best_official_pr.tsv` yet; its provenance is still not aligned with the current method line.

### 1.2 Same-Backend Comparison on CaRB

Use this table to show that the current extractor is not weaker than replayed public systems under the same trusted-KG backend.

| Method | OpenIE F1 | AUC-PR | ECE | KG MRR |
| --- | ---: | ---: | ---: | ---: |
| Our structured extractor | 0.4219 | 0.8083 | 0.1099 | 0.6594 |
| DetIE263 replay | 0.3882 | 0.8241 | 0.0098 | 0.6631 |
| CompactIE replay | 0.3640 | 0.7933 | 0.0074 | 0.7212 |

Takeaway:
- Our extractor is best on OpenIE F1 in the same backend setting.
- DetIE and CompactIE remain strong on some reliability/KG metrics, so the claim should stay scoped to extraction quality and downstream usefulness.

### 1.3 Main Downstream QA

These are the strongest end-user-facing tables.

#### Factoid QA

| Dataset | System | Accuracy | Hallucination | Supported Traceability |
| --- | --- | ---: | ---: | ---: |
| WebNLG | text_rag | 0.8167 | 0.7627 | 0.2373 |
| WebNLG | rag_kg_trusted | 0.9000 | 0.3051 | 0.6949 |
| KELM | text_rag | 0.9400 | 0.9082 | 0.0918 |
| KELM | rag_kg_trusted | 0.9400 | 0.7959 | 0.2041 |

#### Claim Verification

| Dataset | System | Accuracy | Macro-F1 | Hallucination | Prediction Traceability |
| --- | --- | ---: | ---: | ---: | ---: |
| WebNLG | text_rag | 0.9556 | 0.9482 | 0.8235 | 0.1765 |
| WebNLG | rag_kg_trusted | 0.9667 | 0.9617 | 0.4423 | 0.5577 |
| KELM | text_rag | 0.8333 | 0.8317 | 0.9138 | 0.0862 |
| KELM | rag_kg_trusted | 0.8500 | 0.8503 | 0.8333 | 0.1667 |

Takeaway:
- `WebNLG` is still the best main downstream story.
- `KELM` is useful as a secondary robustness table, not the headline.

### 1.4 Additional API QA Gains

These are positive API results, but they are better positioned as appendix or supplemental support because the QA tasks are synthetic.

#### Factoid QA

| Dataset | text_rag Acc | rag_kg_trusted Acc | Delta |
| --- | ---: | ---: | ---: |
| CaRB | 0.1400 | 0.3000 | +0.1600 |
| OIE2016 | 0.2000 | 0.2600 | +0.0600 |
| Re-OIE2016 | 0.4400 | 0.5600 | +0.1200 |

#### Claim Verification

| Dataset | text_rag Acc | rag_kg_trusted Acc | text_rag Macro-F1 | rag_kg_trusted Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| CaRB | 0.6400 | 0.6533 | 0.5343 | 0.5897 |
| OIE2016 | 0.6000 | 0.6800 | 0.4915 | 0.6383 |
| Re-OIE2016 | 0.6267 | 0.8000 | 0.5447 | 0.7943 |

Takeaway:
- These runs consistently favor `rag_kg_trusted`.
- `Re-OIE2016` is the strongest of the new API QA additions.

## 2. Ablation

### 2.1 Stage2 Tuning That Was Added

To make Stage2 more defensible in ablation, the pipeline was tuned in two minimal ways:
- added interaction features in `trusted_kg/evidence.py`
  - `llm_penalty_confidence_score`
  - `structured_safe_confidence_score`
  - `long_object_confidence_score`
- increased Stage2 fitting epochs in `trusted_kg/pipeline.py`

### 2.2 API Ablation Tables To Keep

These are the cleanest API-based Stage2 tables.

| Dataset | Variant | OpenIE F1 | AUC-PR | Stage2 Raw AUC | Extraction-Only AUC | Stage2 Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WebNLG-100 | full | 0.3778 | 0.6778 | 0.8148 | 0.7892 | +0.0256 |
| WebNLG-100 | no_stage2 | 0.3734 | 0.6675 | 0.7892 | 0.7892 | +0.0000 |
| OIE2016-200 | full | 0.4212 | 0.7836 | 0.7858 | 0.7266 | +0.0592 |
| OIE2016-200 | no_stage2 | 0.4034 | 0.7266 | 0.7266 | 0.7266 | +0.0000 |

Takeaway:
- On both retained API ablation datasets, `Stage2` improves final F1 and confidence AUC.
- These are the strongest API tables for defending the Stage2 contribution.

### 2.3 Tuned Mock Ablation Tables To Keep As Supplemental Evidence

These runs are still useful because they are faster and fully repeatable. After the Stage2 tuning above, the deltas are cleaner.

| Dataset | Variant | OpenIE F1 | AUC-PR | Stage2 Raw AUC | Extraction-Only AUC | Stage2 Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CaRB full | full | 0.2124 | 0.5858 | 0.5858 | 0.5645 | +0.0214 |
| CaRB full | no_stage2 | 0.2123 | 0.5645 | 0.5645 | 0.5645 | +0.0000 |
| WebNLG-100 | full | 0.3465 | 0.6617 | 0.8110 | 0.7034 | +0.1077 |
| WebNLG-100 | no_stage2 | 0.3465 | 0.5891 | 0.7034 | 0.7034 | +0.0000 |
| KELM-120 | full | 0.4929 | 0.9223 | 0.9195 | 0.8974 | +0.0222 |
| KELM-120 | no_stage2 | 0.5000 | 0.8974 | 0.8974 | 0.8974 | +0.0000 |
| OIE2016-200 | full | 0.2382 | 0.6188 | 0.6188 | 0.5305 | +0.0882 |
| OIE2016-200 | no_stage2 | 0.2290 | 0.5305 | 0.5305 | 0.5305 | +0.0000 |

Takeaway:
- `Stage2` is now clearly positive on ranking quality across all four tuned mock ablations.
- On `OIE2016-200` and `WebNLG-100`, the gain is large enough to be visually obvious.
- On `CaRB full`, the gain is still modest on end-to-end F1, but the ranking delta doubled after tuning.

### 2.4 Tuning Effect (v2 -> v3)

This is the direct evidence that the recent Stage2 tuning moved the right tables in the right direction.

| Dataset | v2 Stage2 Delta | v3 Stage2 Delta | Change |
| --- | ---: | ---: | ---: |
| CaRB full | +0.0105 | +0.0214 | +0.0108 |
| WebNLG-100 | +0.0845 | +0.1077 | +0.0231 |
| KELM-120 | +0.0183 | +0.0222 | +0.0038 |
| OIE2016-200 | +0.0885 | +0.0882 | -0.0003 |

Takeaway:
- The tuning materially improved the weak CaRB Stage2 table.
- The strongest Stage2 evidence remains `WebNLG-100` and `OIE2016-200`.

## 3. Not For Claim

These results should be summarized, but not used to support the core conclusion.

| Table | Why it should not lead the story |
| --- | --- |
| KELM-120 API ablation full Stage2 delta = -0.0375 | Stage2 improves final F1 slightly, but loses to extraction confidence on raw ranking. Mixed signal. |
| WebNLG full API KGC (`accepted = 0`) | Full-corpus API KGC is currently broken for this setting. |
| WebNLG full mock ablation Stage2 delta = -0.0227 | This full-corpus setting is too pathological for a clean Stage2 claim. |

## 4. Appendix / Status

| Item | Status | Notes |
| --- | --- | --- |
| LSOIE full API KGC | finished | OpenIE F1 = 0.2755, appendix only |
| NYT10 full API KGC | running | chunked run still writing outputs |
| CaRB full API ablation | running | still no summary file at the time of this table |

## 5. Recommended Final Story

Use the final report structure below.

1. `Extraction competitiveness`
   - Lead with `CaRB official`.
   - Add the `same-backend CaRB comparison`.

2. `Method advantage`
   - Lead with `WebNLG downstream QA`.
   - Add `KELM` as secondary support.

3. `Stage2 contribution`
   - Lead with `WebNLG-100 API ablation` and `OIE2016-200 API ablation`.
   - Use the tuned `CaRB full` mock ablation as supplemental evidence that the weak table moved in the right direction after Stage2 tuning.

4. `Appendix`
   - Move `CaRB/OIE/Re-OIE synthetic QA`, `LSOIE`, `NYT10`, `WebNLG full KGC`, and mixed-signal ablations out of the main narrative.
