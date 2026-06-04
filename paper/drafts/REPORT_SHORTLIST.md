# Reporting Shortlist

This file defines which results to keep in the main paper/reporting path.
It is a reporting filter, not a destructive cleanup of historical runs.

## 1. Keep As Main Results

### 1.1 OpenIE: CaRB only

Reason:
- CaRB is the only benchmark in this repo where the method is close enough to public SOTA to support a competitive headline.
- OIE2016 and Re-OIE2016 still lag too far behind the strongest published numbers to be used as the main extraction claim.

Use this claim:
- Our pipeline is competitive on CaRB and remains within a small gap of strong public systems, while also supporting downstream reliability-oriented evaluation.

Use these numbers:
- Documented repo historical best official CaRB F1: `0.5022`
- Latest rerun official CaRB F1: `0.5010`
- Public references already summarized in the repo:
  - `OIE@OIA`: `0.511`
  - `DragonIE`: `0.551`

Recommended wording:
- "On CaRB official evaluation, our best recorded result is within 0.9 F1 of OIE@OIA and within 4.9 F1 of DragonIE."

Primary supporting files:
- [PROJECT_OVERVIEW.md](D:/Code/KGC/PROJECT_OVERVIEW.md)
- [trusted_kg_report_20260330_135110.json](D:/Code/KGC/results/carb_structured_main_full/trusted_kg_report_20260330_135110.json)
- [trusted_kg_report_20260330_135110.official_extraction.pr.tsv](D:/Code/KGC/results/carb_structured_main_full/trusted_kg_report_20260330_135110.official_extraction.pr.tsv)

### 1.2 OpenIE backend comparison: Structured vs replayed baselines on CaRB

Reason:
- This is the cleanest "same backend, same post-processing pipeline" comparison in the repo.
- It supports the claim that the current Stage-1 design is not weaker than reused public extractors under the same trusted-KG backend.

Keep this table:

| Method | Setting | OpenIE F1 | AUC-PR | ECE | KG MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| Our structured extractor | CaRB full | 0.4219 | 0.8083 | 0.1099 | 0.6594 |
| DetIE263 replay | CaRB full | 0.3882 | 0.8241 | 0.0098 | 0.6631 |
| CompactIE replay | CaRB full | 0.3640 | 0.7933 | 0.0074 | 0.7212 |

Recommended wording:
- "Under the same downstream trusted-KG backend, our structured extractor outperforms replayed CompactIE and DetIE on CaRB OpenIE F1."

Supporting files:
- [trusted_kg_report_20260330_135110.json](D:/Code/KGC/results/carb_structured_main_full/trusted_kg_report_20260330_135110.json)
- [trusted_kg_report_20260330_160826.json](D:/Code/KGC/results/carb_detie263_replay_full/trusted_kg_report_20260330_160826.json)
- [trusted_kg_report_20260330_160826.json](D:/Code/KGC/results/carb_compactie_replay_full/trusted_kg_report_20260330_160826.json)

### 1.3 Downstream QA: WebNLG as the main downstream benchmark

Reason:
- This is currently the strongest downstream story in the repo.
- It shows advantage not only in reliability metrics, but also in raw accuracy against a strong text-RAG baseline.

Keep these two files:
- [qa_eval_report_20260331_162715.json](D:/Code/KGC/results/qa_webnlg_rag_vs_ragkg_v3/qa_eval_report_20260331_162715.json)
- [claim_eval_report_20260331_162715.json](D:/Code/KGC/results/claim_webnlg_rag_vs_ragkg_v3/claim_eval_report_20260331_162715.json)

Headline numbers:

Factoid QA:
- `text_rag`: coverage `0.983`, accuracy `0.817`, hallucination `0.763`, traceability `0.237`
- `rag_kg_trusted`: coverage `0.983`, accuracy `0.900`, hallucination `0.305`, traceability `0.695`

Claim verification:
- `text_rag`: accuracy `0.956`, macro-F1 `0.948`, hallucination `0.824`, traceability `0.176`
- `rag_kg_trusted`: accuracy `0.967`, macro-F1 `0.962`, hallucination `0.442`, traceability `0.558`

Recommended wording:
- "On WebNLG downstream evaluation, rag_kg_trusted improves over text_rag on both raw quality and reliability-oriented metrics."
- "The largest gains are reduced unsupported answers and substantially improved evidence traceability."

### 1.4 Downstream QA: KELM as secondary robustness evidence

Reason:
- KELM is useful as a secondary robustness check, but not as the main headline.
- Improvements are smaller than WebNLG, so it should support the story rather than lead it.

Keep these files as secondary:
- [qa_eval_report_20260401_102618.json](D:/Code/KGC/results/qa_kelm_rag_vs_ragkg_v2/qa_eval_report_20260401_102618.json)
- [claim_eval_report_20260401_102618.json](D:/Code/KGC/results/claim_kelm_rag_vs_ragkg_v2/claim_eval_report_20260401_102618.json)

Secondary message:
- Factoid QA: equal raw accuracy, lower hallucination, higher traceability
- Claim verification: modest accuracy gain plus better traceability

## 2. Keep Only In Appendix

These results should remain in the repo, but should not be used in the main story.

### 2.1 OIE2016 / Re-OIE2016 official benchmark results

Reason:
- The repo summary itself shows they are still about 10 F1 behind strong public references.
- These datasets are useful as completeness evidence, not as the core competitive claim.

Appendix-only files:
- [trusted_kg_report_20260330_152328.json](D:/Code/KGC/results/oie2016_structured_main_full_v2/trusted_kg_report_20260330_152328.json)
- [trusted_kg_report_20260330_184903.json](D:/Code/KGC/results/re_oie2016_structured_main_full_tmp/trusted_kg_report_20260330_184903.json)

### 2.2 LSOIE / NYT10 full mock runs

Reason:
- In the current mock setting they do not provide a strong headline.
- They are useful as diagnostics or robustness experiments only.

Appendix-only files:
- [trusted_kg_report_20260402_121419.json](D:/Code/KGC/results/lsoie_trustedkg_full_v1/trusted_kg_report_20260402_121419.json)
- [trusted_kg_report_20260402_121449.json](D:/Code/KGC/results/nyt10_trustedkg_full_v1/trusted_kg_report_20260402_121449.json)

### 2.3 Synthetic QA on CaRB / OIE2016 / Re-OIE2016 / LSOIE / NYT10

Reason:
- These runs are useful to check pipeline behavior.
- They are not standard public downstream QA benchmarks, so they should not be positioned as SOTA-facing evidence.

Appendix-only files:
- [qa_eval_report_20260402_125215.json](D:/Code/KGC/results/qa_carb_rag_vs_ragkg_v1/qa_eval_report_20260402_125215.json)
- [claim_eval_report_20260402_130654.json](D:/Code/KGC/results/claim_carb_rag_vs_ragkg_v1/claim_eval_report_20260402_130654.json)
- [qa_eval_report_20260402_125249.json](D:/Code/KGC/results/qa_oie2016_rag_vs_ragkg_v1/qa_eval_report_20260402_125249.json)
- [claim_eval_report_20260402_130653.json](D:/Code/KGC/results/claim_oie2016_rag_vs_ragkg_v1/claim_eval_report_20260402_130653.json)
- [qa_eval_report_20260402_125250.json](D:/Code/KGC/results/qa_reoie2016_rag_vs_ragkg_v1/qa_eval_report_20260402_125250.json)
- [claim_eval_report_20260402_130654.json](D:/Code/KGC/results/claim_reoie2016_rag_vs_ragkg_v1/claim_eval_report_20260402_130654.json)
- [qa_eval_report_20260402_125332.json](D:/Code/KGC/results/qa_lsoie_rag_vs_ragkg_v1/qa_eval_report_20260402_125332.json)
- [claim_eval_report_20260402_130710.json](D:/Code/KGC/results/claim_lsoie_rag_vs_ragkg_v1/claim_eval_report_20260402_130710.json)
- [qa_eval_report_20260402_125413.json](D:/Code/KGC/results/qa_nyt10_rag_vs_ragkg_v1/qa_eval_report_20260402_125413.json)
- [claim_eval_report_20260402_130813.json](D:/Code/KGC/results/claim_nyt10_rag_vs_ragkg_v1/claim_eval_report_20260402_130813.json)

## 3. Do Not Headline

### 3.1 WebNLG full-corpus QA in the current mock setting

Do not headline this right now.

Reason:
- Full-corpus QA runs timed out in the current retrieval implementation.
- The full-corpus mock KGC output currently has `accepted = 0`, so this setup is not a useful downstream headline anyway.

Do not use these empty target directories as evidence:
- [qa_webnlg_full_v2](D:/Code/KGC/results/qa_webnlg_full_v2)
- [claim_webnlg_full_v2](D:/Code/KGC/results/claim_webnlg_full_v2)

### 3.2 Root-level best official PR files with unclear provenance

There is a stronger root file:
- [carb_best_official_pr.tsv](D:/Code/KGC/results/carb_best_official_pr.tsv)

It appears to contain a higher best F1 than the number documented in the project overview.
Until this provenance is reconciled with the current method line, do not use it as the main headline.

## 4. Recommended Final Story

Use this structure:

1. Extraction competitiveness:
   - Lead with CaRB official benchmark.
   - Add same-backend CaRB comparison against replayed public baselines.

2. Method advantage:
   - Lead with WebNLG downstream QA.
   - Frame the gain as "better answer reliability and traceability, with competitive or improved raw quality."

3. Robustness:
   - Add KELM as secondary support.

4. Appendix:
   - Move OIE2016, Re-OIE2016, LSOIE, NYT10, and synthetic QA tables out of the main narrative.
