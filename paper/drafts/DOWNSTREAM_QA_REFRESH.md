# Downstream QA Refresh

## Main Comparison

The main downstream QA comparison is now:

- `text_rag`: pure text retrieval baseline
- `rag_kg_trusted`: text RAG plus trusted-KG constraints

`kg_raw`, `kg_verified`, and `kg_trusted` are still useful ablations, but they are no longer the primary headline comparison for QA.

## Main Claim

The intended downstream claim is:

- KG should not be framed as a standalone replacement for RAG on raw QA accuracy.
- KG should be framed as a high-precision constraint layer on top of RAG.
- The goal is to preserve or improve answer accuracy while reducing unsupported responses and improving traceability.

## Current Best WebNLG Results

Source files:

- `results/qa_webnlg_rag_vs_ragkg_v3/qa_eval_report_20260331_162715.json`
- `results/claim_webnlg_rag_vs_ragkg_v3/claim_eval_report_20260331_162715.json`

### Factoid QA

`text_rag`

- coverage: `0.983`
- overall accuracy: `0.817`
- answered accuracy: `0.831`
- hallucination: `0.763`
- supported traceability: `0.237`

`rag_kg_trusted`

- coverage: `0.983`
- overall accuracy: `0.900`
- answered accuracy: `0.915`
- hallucination: `0.305`
- supported traceability: `0.695`

### Claim Verification

`text_rag`

- accuracy: `0.956`
- macro-f1: `0.948`
- hallucination: `0.824`
- prediction traceability: `0.176`

`rag_kg_trusted`

- accuracy: `0.967`
- macro-f1: `0.962`
- hallucination: `0.442`
- prediction traceability: `0.558`

## Recommended Reporting

- Use `text_rag` vs `rag_kg_trusted` as the main downstream table.
- Keep `kg_raw`, `kg_verified`, and `kg_trusted` as secondary ablations.
- Emphasize the joint gains in accuracy, hallucination reduction, and traceability rather than KG-only performance.
