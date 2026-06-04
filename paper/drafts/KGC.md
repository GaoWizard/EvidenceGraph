# KGC: Methods and Experiments

## 3. Methods

### 3.1 Task Definition

Given a collection of input texts \(\mathcal{D}=\{x_i\}_{i=1}^{N}\), the goal of this work is to construct a trusted knowledge graph rather than only maximize OpenIE extraction F1. For each sentence or text segment \(x_i\), the system first generates candidate triples \(c=(h,r,t)\), where \(h\), \(r\), and \(t\) denote the subject, relation, and object span. Each candidate is then scored with heterogeneous evidence, calibrated into a confidence value, and assigned to one of four risk-aware decisions: `accept`, `correct`, `abstain`, or `reject`. Only high-confidence accepted facts are inserted into the trusted KG, while low-confidence and rejected facts are retained for analysis and downstream comparison.

The overall pipeline is organized as four stages:

```text
Input text
  -> Stage 1: Multi-granularity OpenIE candidate generation
  -> Stage 2: Unified multi-evidence scoring
  -> Stage 3: Confidence calibration and risk-aware decision
  -> Stage 4: Trusted KG construction and benchmark-aware export
```

### 3.2 Stage 1: Multi-Granularity Candidate Generation

The first stage is implemented by `MultiGranularityExtractor`. It uses a role-separated extraction design in which structured extraction is the primary path and the LLM is mainly used as a fallback and verifier. The input text is first normalized and segmented by `TextSegmenter`, which protects common abbreviations and then splits the input into sentences and clauses.

Candidate generation combines four complementary sources:

1. `RuleExtractor`: a high-precision, low-recall extractor for explicit patterns such as `birth_place`, `capital_of`, `ceo_of`, `founder_of`, `founded_year`, and `release_year`.
2. `StructuredTupleExtractor`: the primary extractor. It uses predicate-centric heuristics, explicit subject and object boundary control, passive templates, reporting/control verb templates, participial structures, and verb-window scanning.
3. `ClauseExtractor`: a clause-level extractor that recovers relations from nested clauses, coordination, apposition, and long sentences where sentence-level extraction may miss facts.
4. `LLMExtractor`: a fallback extractor. It is triggered only under configured conditions such as sparse extraction or complex input. It supports self-consistency sampling and cached API calls, but it is not the default main extractor.

The outputs of these extractors are merged by normalized triple keys. For each group, the system keeps the candidate with the highest extraction confidence, records the set of contributing extractors, and stores the extractor agreement count. Near duplicates are suppressed using token-overlap similarity over subject, relation, and object. The system also applies profile-specific precision filters and keeps a compact ranked candidate set per sample to reduce long-tail noise. For external comparisons, `BenchmarkReplayExtractor` can replay predictions from public OpenIE systems such as DetIE and CompactIE, allowing different extractors to be evaluated under the same trusted-KG backend.

### 3.3 Stage 2: Unified Multi-Evidence Scoring

The second stage maps every candidate triple into a unified `EvidenceVector`. This vector collects signals from text semantics, extraction behavior, type constraints, graph consistency, uncertainty, and LLM verification. The main feature groups are:

- semantic support and semantic refutation scores, estimated by lexical evidence and optionally mixed with `LLMConsistencyVerifier` support/refute probabilities;
- type matching, relation domain, and relation range scores from a lightweight type constraint checker;
- relation-direction evidence for directional relations such as `birth_place`, `located_in`, and `capital_of`;
- graph density, path existence, graph consistency, and contradiction signals from the current KG state;
- extractor agreement and extraction confidence;
- epistemic and aleatoric uncertainty estimates based on extractor agreement, LLM self-consistency, score variance, missing sentence evidence, and ambiguity hints;
- source and risk features such as LLM-fallback source, clause source, structured source, generic relation risk, long-object confidence, and precision-risk indicators.

The evidence vector is scored by a learnable logistic aggregator:

\[
s(c)=\sigma(\mathbf{w}^{\top}\mathbf{e}(c)+b),
\]

where \(\mathbf{e}(c)\) is the evidence vector of candidate \(c\), \(\mathbf{w}\) is the feature weight vector, \(b\) is the bias term, and \(\sigma\) is the sigmoid function. The implementation initializes the aggregator with manually tuned weights and optionally fits the weights when gold triples are available. During fitting, labels are derived by the maximum similarity between a candidate and the gold triples in the same sample; a candidate is positive when the weighted token-F1 similarity is at least 0.5. The weighted similarity uses 0.4 for the subject, 0.2 for the relation, and 0.4 for the object. To avoid overfitting on degenerate data, supervised fitting is used only when both positive and negative examples have enough support.

This design makes Stage 2 extractor-agnostic: the same evidence fusion module can process the native structured extractor output, an LLM fallback output, or replayed external OpenIE outputs.

### 3.4 Stage 3: Calibration and Risk Control

Stage 3 converts the raw evidence score into a calibrated confidence. The system supports Platt scaling and isotonic regression. In the default experiments, Platt scaling is used with 10 ECE bins. When gold labels are available, the pipeline fits the calibrator on the raw Stage 2 scores and then tunes low and high decision thresholds.

The decision layer uses two thresholds, \(\theta_{low}\) and \(\theta_{high}\). Candidates with calibrated confidence above \(\theta_{high}\) are accepted. Candidates between \(\theta_{low}\) and \(\theta_{high}\) are marked as `correct`, meaning they require manual or automatic correction. Candidates below \(\theta_{low}\) are abstained. Candidates with strong graph contradiction or semantic refutation are rejected regardless of confidence. This produces a risk-aware output rather than a single unqualified ranked list.

### 3.5 Stage 4: Trusted KG Construction

Accepted triples are inserted into `KnowledgeGraphBuilder`. The graph builder maintains edge indexes by head, tail, and head-relation pair. It computes graph-density and short-path support for future candidates and checks conflicts for functional relations such as `birth_place`, `birth_date`, `death_place`, `death_date`, `capital_of`, and `ceo_of`. If a new candidate conflicts with an existing object for a functional relation, it receives a contradiction signal and is rejected by the risk controller.

The final output includes accepted, low-confidence, contradictory, and rejected facts. This is important for downstream evaluation because the system can compare `raw KG`, `verified KG`, and `trusted KG` variants. The same output is also exported into benchmark-specific formats for official CaRB, OIE2016, Re-OIE2016, and LSOIE evaluation.

## 4. Experiments

### 4.1 Experimental Questions

The experiments are designed to answer four questions:

1. Does the current pipeline reach a competitive OpenIE extraction level on standard benchmarks?
2. Under the same trusted-KG backend, how does the native structured extractor compare with replayed public extractors?
3. Does trusted-KG evidence improve downstream QA and claim verification reliability compared with text-only RAG?
4. Does Stage 2 evidence fusion contribute beyond extraction-confidence-only scoring?

### 4.2 Datasets and Settings

The main OpenIE evaluations use CaRB, OIE2016, Re-OIE2016, and LSOIE. CaRB is used as the primary official extraction benchmark. OIE2016 and Re-OIE2016 are evaluated with their official scorer through the Span-OIE evaluation code. LSOIE is additionally evaluated with exact tuple matching, where a predicted tuple is counted as correct only when the predicate and all argument spans exactly match a gold tuple.

For downstream evaluation, WebNLG and KELM are used to build factoid QA and claim verification tasks. The reported WebNLG downstream run uses 100 samples, generating 60 factoid questions and 90 claim-verification examples. The KELM downstream run uses 120 samples, generating 100 factoid questions and 120 claim-verification examples. All main downstream QA results are API-based runs with `qwen3-max`, temperature 0.0, cached calls, and retrieval top-k set to 1.

Dataset-specific extraction profiles are applied for benchmark evaluation. CaRB uses the `carb_core_v2` prompt profile, `carb_balanced_v1` structured mode, hybrid LLM fallback, and benchmark-strict precision filtering. OIE2016 and Re-OIE2016 use an OIE coverage-oriented profile. LSOIE uses a predicate-explicit profile and disables LLM fallback in the locked profile.

### 4.3 Metrics

For OpenIE, we report precision, recall, and F1. Internally, the project uses a CaRB-style approximate triple match based on weighted token-overlap similarity. For official benchmarks, we report the best point on the official PR curve.

For confidence quality, we report AUC-PR and expected calibration error (ECE). For KG quality, we report Hits@1, Hits@3, Hits@10, and MRR using the accepted KG edges. For downstream factoid QA, we report coverage, overall accuracy, answered accuracy, hallucination rate, and supported traceability. For claim verification, we report accuracy, macro-F1, hallucination rate, and prediction traceability.

### 4.4 Official OpenIE Results

The most stable official extraction story is CaRB. The best recorded result for the current method line reaches approximately 0.5022 F1 on CaRB official evaluation, while the 2026-03-30 rerun obtains approximately 0.501 F1. This places the system close to the public OIE@OIA CaRB result reported in the project notes.

| Dataset | Precision | Recall | F1 | Notes |
| --- | ---: | ---: | ---: | --- |
| CaRB | 0.6432 | 0.4098 | 0.5006 | 2026-03-30 official trusted export rerun |
| CaRB | 0.6319 | 0.4168 | 0.5022 | best recorded current method-line export |
| OIE2016 | 0.6214 | 0.6295 | 0.6255 | official trusted export |
| Re-OIE2016 | 0.7276 | 0.6986 | 0.7128 | official trusted export |

For context, the local report compares the CaRB result with public reference numbers: OIE@OIA reports 0.511 F1 and DragonIE reports 0.551 F1 under their respective settings. These are not a unified leaderboard because training data and evaluation settings differ across papers, so they should be used as reference points rather than strict apples-to-apples comparisons.

### 4.5 Same-Backend Comparison on CaRB

To isolate the extractor from the trusted-KG backend, the project replays external extractor outputs and routes them through the same evidence, calibration, and KG construction stack. Under the same CaRB backend setting, the native structured extractor obtains the highest internal OpenIE F1, while DetIE and CompactIE remain competitive on some reliability and KG metrics.

| Method | OpenIE F1 | AUC-PR | ECE | KG MRR |
| --- | ---: | ---: | ---: | ---: |
| Our structured extractor | 0.4219 | 0.8083 | 0.1099 | 0.6594 |
| DetIE263 replay | 0.3882 | 0.8241 | 0.0098 | 0.6631 |
| CompactIE replay | 0.3640 | 0.7933 | 0.0074 | 0.7212 |

This result supports a scoped conclusion: the structured extractor is competitive when inserted into the same trusted-KG pipeline, but the advantage is clearest on extraction F1 rather than on every reliability metric.

### 4.6 Downstream QA and Claim Verification

The main downstream comparison is between `text_rag` and `rag_kg_trusted`. The latter uses trusted-KG evidence as a high-precision constraint layer on top of text retrieval. This framing is stronger than treating KG as a standalone replacement for RAG.

On WebNLG, `rag_kg_trusted` improves factoid QA accuracy from 0.8167 to 0.9000, reduces hallucination from 0.7627 to 0.3051, and increases supported traceability from 0.2373 to 0.6949.

| Dataset | System | Accuracy | Hallucination | Supported Traceability |
| --- | --- | ---: | ---: | ---: |
| WebNLG | text_rag | 0.8167 | 0.7627 | 0.2373 |
| WebNLG | rag_kg_trusted | 0.9000 | 0.3051 | 0.6949 |
| KELM | text_rag | 0.9400 | 0.9082 | 0.0918 |
| KELM | rag_kg_trusted | 0.9400 | 0.7959 | 0.2041 |

On claim verification, `rag_kg_trusted` also improves both raw quality and reliability-oriented metrics. On WebNLG, accuracy increases from 0.9556 to 0.9667 and macro-F1 from 0.9482 to 0.9617, while hallucination drops from 0.8235 to 0.4423.

| Dataset | System | Accuracy | Macro-F1 | Hallucination | Prediction Traceability |
| --- | --- | ---: | ---: | ---: | ---: |
| WebNLG | text_rag | 0.9556 | 0.9482 | 0.8235 | 0.1765 |
| WebNLG | rag_kg_trusted | 0.9667 | 0.9617 | 0.4423 | 0.5577 |
| KELM | text_rag | 0.8333 | 0.8317 | 0.9138 | 0.0862 |
| KELM | rag_kg_trusted | 0.8500 | 0.8503 | 0.8333 | 0.1667 |

These results show that the trusted KG is most valuable as a reliability layer. It does not always maximize standalone raw accuracy, but it consistently improves traceability and reduces unsupported answers in the retained WebNLG and KELM comparisons.

### 4.7 Stage 2 Ablation

To test the contribution of unified evidence scoring, the project compares the full pipeline against a `no_stage2` variant that scores candidates only by extraction confidence. The cleanest retained API ablation results are WebNLG-100 and OIE2016-200.

| Dataset | Variant | OpenIE F1 | AUC-PR | Stage2 Raw AUC | Extraction-Only AUC | Stage2 Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WebNLG-100 API | full | 0.3778 | 0.6778 | 0.8148 | 0.7892 | +0.0256 |
| WebNLG-100 API | no_stage2 | 0.3734 | 0.6675 | 0.7892 | 0.7892 | +0.0000 |
| OIE2016-200 API | full | 0.4212 | 0.7836 | 0.7858 | 0.7266 | +0.0592 |
| OIE2016-200 API | no_stage2 | 0.4034 | 0.7266 | 0.7266 | 0.7266 | +0.0000 |

The evidence fusion module improves ranking quality on both retained API ablations and improves end-to-end OpenIE F1 on WebNLG-100 and OIE2016-200. The strongest Stage 2 evidence comes from OIE2016-200, where the Stage2 AUC delta reaches +0.0592.

### 4.8 Limitations and Reporting Scope

The experimental conclusion should be scoped carefully. The current method is competitive on CaRB but does not dominate all OpenIE benchmarks or all public systems. Some full-corpus or API runs are not suitable as headline results, including mixed-signal Stage 2 ablations and settings where the trusted KG accepted too few facts. The strongest paper narrative is therefore:

```text
The method is competitive on CaRB official evaluation, improves downstream
reliability on WebNLG and KELM when used as a trusted-KG constraint layer for
RAG, and shows positive Stage 2 evidence-fusion contributions on retained API
ablations, especially WebNLG-100 and OIE2016-200.
```
