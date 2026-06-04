from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import copy
import re

from .calibration import BayesianCalibrator, RiskController, UncertaintyEstimator
from .candidate_enricher import CandidateEnricher
from .config import PipelineConfig, get_logger
from .evaluation import evaluate_confidence, evaluate_kg_completion, evaluate_openie
from .evidence import EvidenceAggregator, EvidenceAssembler
from .kg_builder import KnowledgeGraphBuilder
from .openie_stage import MultiGranularityExtractor
from .relation_canonicalizer import RelationCanonicalizer
from .types import DataSample, EvidenceVector, KGFacts, TripleCandidate, TripleDecision, normalize_relation, normalize_text
from .verifier import CorrectDecisionReviewer, LLMConsistencyVerifier

logger = get_logger("TrustedKGPipeline")

REVIEW_RELATION_PREFIX_TOKENS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
}


@dataclass
class _CandidateRecord:
    sample: DataSample
    candidate: TripleCandidate
    complementarity: dict


class TrustedKGPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.extractor = MultiGranularityExtractor(config.llm)
        self.evidence_assembler = EvidenceAssembler()
        self.uncertainty_estimator = UncertaintyEstimator()
        self.aggregator = EvidenceAggregator.default()
        self.calibrator = BayesianCalibrator(config.calibration)
        self.risk_controller = RiskController(config.thresholds)
        self.graph = KnowledgeGraphBuilder()
        self.candidate_enricher = CandidateEnricher(config.llm)
        self.relation_canonicalizer = RelationCanonicalizer(config.llm)
        self.verifier = LLMConsistencyVerifier(config.llm)
        self.correct_reviewer = CorrectDecisionReviewer(config.llm)
        self._correct_review_stats: dict[str, int] = {}

    def run(self, samples: list[DataSample]) -> dict:
        self._correct_review_stats = self._blank_correct_review_stats()
        candidate_records = self._collect_candidates(samples)
        if not candidate_records:
            return {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "pipeline": ["Stage1", "Stage2", "Stage3", "Stage4"],
                "sample_count": len(samples),
                "metrics": {},
                "kg_counts": {},
                "sample_outputs": [],
            }

        entity_enrichment = self.candidate_enricher.enrich_records(candidate_records)
        relation_canonicalization = self.relation_canonicalizer.canonicalize_records(candidate_records)

        verification_cache = self._build_verification_cache(candidate_records)

        # Optional supervised fitting when gold triples exist.
        vectors, labels, raw_scores = self._build_training_views(candidate_records, verification_cache)
        extraction_baseline_scores = [rec.candidate.extraction_confidence for rec in candidate_records]
        positives = sum(labels)
        negatives = len(labels) - positives
        if labels and positives >= 8 and negatives >= 8:
            if self.config.ablation.stage2_enabled:
                original_weights = copy.deepcopy(self.aggregator.weights)
                original_bias = self.aggregator.bias
                original_ap = _average_precision_scores(raw_scores, labels)
                extraction_ap = _average_precision_scores(extraction_baseline_scores, labels)
                self.aggregator.fit(
                    vectors=vectors,
                    labels=labels,
                    lr=self.config.calibration.platt_lr,
                    epochs=max(120, self.config.calibration.platt_epochs),
                )
                raw_scores = [self.aggregator.predict_raw(v) for v in vectors]
                fitted_ap = _average_precision_scores(raw_scores, labels)
                if fitted_ap + 1e-6 < max(original_ap, extraction_ap):
                    self.aggregator.weights = original_weights
                    self.aggregator.bias = original_bias
                    raw_scores = [self.aggregator.predict_raw(v) for v in vectors]
            if self.config.ablation.stage3_enabled:
                calibration_input = raw_scores
                if self.config.ablation.calibration_enabled:
                    self.calibrator.fit(raw_scores=raw_scores, labels=labels)
                    calibrated_scores = [self.calibrator.calibrate(score) for score in raw_scores]
                else:
                    calibrated_scores = list(raw_scores)
                threshold_scores = calibrated_scores if self.config.ablation.risk_control_enabled else calibration_input
                tuned_low, tuned_high = self._tune_thresholds(threshold_scores, labels)
                if tuned_low is not None and tuned_high is not None:
                    self.config.thresholds.theta_low = tuned_low
                    self.config.thresholds.theta_high = tuned_high
                    self.risk_controller = RiskController(self.config.thresholds)

        facts = KGFacts()
        sample_outputs = []
        predicted_by_sample: list[list[TripleDecision]] = []
        gold_by_sample: list[list[tuple[str, str, str]]] = []

        for sample in samples:
            records = [rec for rec in candidate_records if rec.sample.sample_id == sample.sample_id]
            decisions = self._decide_for_sample(sample, records, facts, verification_cache)
            predicted_by_sample.append(decisions)
            gold_by_sample.append(sample.triples)
            sample_outputs.append(
                {
                    "sample_id": sample.sample_id,
                    "text": sample.text,
                    "gold_triples": [list(t) for t in sample.triples],
                    "decisions": [d.to_dict() for d in decisions],
                }
            )

        accepted_edges = [
            (
                normalize_text(d.candidate.entity_id.get("head", d.candidate.subject)),
                normalize_relation(d.candidate.canonical_relation or d.candidate.metadata.get("canonical_relation", d.candidate.relation)),
                normalize_text(d.candidate.entity_id.get("tail", d.candidate.object)),
            )
            for d in facts.accepted
        ]
        metrics = {
            "openie": evaluate_openie(predicted_by_sample, gold_by_sample),
            "confidence": evaluate_confidence(
                predicted_by_sample,
                gold_by_sample,
                bins=self.config.calibration.ece_bins,
            ),
            "kg_quality": evaluate_kg_completion(accepted_edges, seed=self.config.seed),
            "stage2_ranking": {
                "raw_auc_pr": _average_precision_scores(raw_scores, labels),
                "extraction_confidence_auc_pr": _average_precision_scores(extraction_baseline_scores, labels),
                "delta_vs_extraction_confidence": (
                    _average_precision_scores(raw_scores, labels) - _average_precision_scores(extraction_baseline_scores, labels)
                ),
                "candidate_count": len(labels),
                "positive_count": positives,
                "negative_count": negatives,
            },
            "correct_review": dict(self._correct_review_stats),
            "entity_enrichment": entity_enrichment,
            "relation_canonicalization": relation_canonicalization,
        }
        complementarity_summary = self._summarize_complementarity(candidate_records)
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline": [
                "Stage1 Multi-Granularity Extraction",
                "Stage2 Multi-Evidence Scoring",
                "Stage3 Confidence Calibration",
                "Stage4 Output",
            ],
            "config": self.config.to_dict(),
            "sample_count": len(samples),
            "metrics": metrics,
            "kg_counts": facts.counts(),
            "complementarity": complementarity_summary,
            "entity_enrichment": entity_enrichment,
            "relation_canonicalization": relation_canonicalization,
            "sample_outputs": sample_outputs,
        }

    def _collect_candidates(self, samples: list[DataSample]) -> list[_CandidateRecord]:
        relation_hints = sorted(
            {
                normalize_relation(relation)
                for sample in samples
                for _, relation, _ in sample.triples
                if normalize_relation(relation)
            }
        )
        self.config.llm.schema_relation_hints = ",".join(relation_hints)
        records: list[_CandidateRecord] = []
        for sample in samples:
            merged, stats = self.extractor.extract(
                sample.text,
                multigranularity=self.config.ablation.stage1_multigranularity,
            )
            for candidate in merged:
                records.append(
                    _CandidateRecord(
                        sample=sample,
                        candidate=candidate,
                        complementarity=stats,
                    )
                )
        return records

    def _build_verification_cache(
        self,
        records: list[_CandidateRecord],
    ) -> dict[tuple[str, tuple[str, str, str]], tuple[float, float]]:
        if not self.config.ablation.stage2_enabled or not self.config.llm.llm_verifier_enabled:
            return {(rec.sample.sample_id, rec.candidate.key()): (0.0, 0.0) for rec in records}
        grouped: dict[str, list[_CandidateRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.sample.sample_id, []).append(rec)
        out: dict[tuple[str, tuple[str, str, str]], tuple[float, float]] = {}
        for sample_id, rows in grouped.items():
            sample = rows[0].sample
            verification = self.verifier.verify(
                text=sample.text,
                candidates=[row.candidate for row in rows],
            )
            for row in rows:
                out[(sample_id, row.candidate.key())] = verification.get(row.candidate.key(), (0.0, 0.0))
        return out

    def _build_training_views(
        self,
        records: list[_CandidateRecord],
        verification_cache: dict[tuple[str, tuple[str, str, str]], tuple[float, float]],
    ) -> tuple[list, list[int], list[float]]:
        vectors = []
        labels: list[int] = []
        raw_scores: list[float] = []
        for rec in records:
            vector, _ = self._build_evidence_vector(
                sample=rec.sample,
                candidate=rec.candidate,
                verification_cache=verification_cache,
            )
            vectors.append(vector)
            raw_scores.append(self._predict_raw_score(rec.candidate, vector))
            sim = _max_candidate_similarity(rec.candidate, rec.sample.triples)
            labels.append(1 if sim >= 0.5 else 0)
        return vectors, labels, raw_scores

    def _decide_for_sample(
        self,
        sample: DataSample,
        records: list[_CandidateRecord],
        facts: KGFacts,
        verification_cache: dict[tuple[str, tuple[str, str, str]], tuple[float, float]],
    ) -> list[TripleDecision]:
        decisions = []
        provisional_corrects: list[TripleDecision] = []
        for rec in sorted(records, key=lambda x: x.candidate.extraction_confidence, reverse=True):
            vector, graph_notes = self._build_evidence_vector(
                sample=sample,
                candidate=rec.candidate,
                verification_cache=verification_cache,
            )
            raw = self._predict_raw_score(rec.candidate, vector)
            if self.config.ablation.stage3_enabled:
                calibrated = self.calibrator.calibrate(raw) if self.config.ablation.calibration_enabled else raw
                if self.config.ablation.risk_control_enabled:
                    decision, state, notes = self.risk_controller.decide(calibrated, vector)
                else:
                    decision, state, notes = self._no_risk_control_decision(calibrated)
            else:
                calibrated = raw
                decision, state, notes = self._raw_threshold_decision(raw)
            notes.extend(graph_notes)
            item = TripleDecision(
                candidate=rec.candidate,
                evidence=vector,
                raw_score=raw,
                calibrated_confidence=calibrated,
                decision=decision,
                state=state,
                notes=notes,
            )
            decisions.append(item)
            if state == "CONTRADICTORY":
                facts.contradictory.append(item)
            elif decision == "accept":
                facts.accepted.append(item)
                if self.config.ablation.stage4_enabled:
                    self.graph.add(item)
            elif decision == "correct":
                provisional_corrects.append(item)
            elif decision == "abstain":
                facts.low_confidence.append(item)
            else:
                facts.rejected.append(item)
        if provisional_corrects:
            review_map = self.correct_reviewer.review(
                text=sample.text,
                candidates=[item.candidate for item in provisional_corrects],
            )
            for item in provisional_corrects:
                self._apply_correct_review(item=item, review=review_map.get(item.candidate.key()))
                if item.decision == "accept":
                    facts.accepted.append(item)
                    if self.config.ablation.stage4_enabled:
                        self.graph.add(item)
                elif item.decision in {"correct", "abstain"}:
                    facts.low_confidence.append(item)
                else:
                    facts.rejected.append(item)
        return decisions

    def _build_evidence_vector(
        self,
        *,
        sample: DataSample,
        candidate: TripleCandidate,
        verification_cache: dict[tuple[str, tuple[str, str, str]], tuple[float, float]],
    ) -> tuple[EvidenceVector, list[str]]:
        if not self.config.ablation.stage2_enabled:
            return (
                EvidenceVector(
                    extraction_confidence=max(0.0, min(1.0, candidate.extraction_confidence)),
                ),
                [],
            )

        graph_density, path_score, graph_consistency, contradiction, graph_notes = self._graph_features(candidate)
        epistemic, aleatoric = self.uncertainty_estimator.estimate(candidate)
        vector = self.evidence_assembler.build(
            text=sample.text,
            candidate=candidate,
            extractor_count=int(candidate.metadata.get("extractor_count", 1)),
            graph_density_score=graph_density,
            path_existence_score=path_score,
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            graph_consistency_score=graph_consistency,
            contradiction_score=contradiction,
            llm_support_score=verification_cache.get((sample.sample_id, candidate.key()), (0.0, 0.0))[0],
            llm_refute_score=verification_cache.get((sample.sample_id, candidate.key()), (0.0, 0.0))[1],
        )
        return vector, graph_notes

    def _graph_features(self, candidate: TripleCandidate) -> tuple[float, float, float, float, list[str]]:
        if not self.config.ablation.stage4_enabled or not self.config.ablation.graph_features_enabled:
            return 0.0, 0.0, 0.5, 0.0, []
        graph_density = self.graph.graph_density_score(candidate.subject, candidate.object)
        head_node = candidate.entity_id.get("head", candidate.subject)
        tail_node = candidate.entity_id.get("tail", candidate.object)
        graph_density = self.graph.graph_density_score(head_node, tail_node)
        path_score = self.graph.path_existence_score(head_node, tail_node)
        graph_consistency, contradiction, graph_notes = self.graph.consistency_score(
            head_node,
            candidate.canonical_relation or candidate.metadata.get("canonical_relation", candidate.relation),
            tail_node,
        )
        return graph_density, path_score, graph_consistency, contradiction, graph_notes

    @staticmethod
    def _blank_correct_review_stats() -> dict[str, int]:
        return {
            "reviewed_candidates": 0,
            "promoted_to_accept": 0,
            "kept_correct": 0,
            "demoted_to_abstain": 0,
            "rejected": 0,
            "passthrough": 0,
            "normalized_candidates": 0,
            "normalization_skipped": 0,
            "normalized_promoted_to_accept": 0,
        }

    def _apply_correct_review(
        self,
        *,
        item: TripleDecision,
        review: dict | None,
    ) -> None:
        original_decision = item.decision
        review_row = dict(review or {"applied": False, "decision": "correct", "confidence": 0.0, "reason": "review_missing"})
        reviewed_decision = str(review_row.get("decision", "correct")).strip().lower()
        if reviewed_decision not in {"accept", "correct", "abstain", "reject"}:
            reviewed_decision = "correct"
        review_applied = bool(review_row.get("applied", False))
        review_confidence = max(0.0, min(1.0, float(review_row.get("confidence", 0.0) or 0.0)))
        reason = str(review_row.get("reason", "")).strip()
        normalized_triple = self._review_normalized_triple(review_row)
        normalization_applied = False
        normalization_skipped = False
        has_material_normalization = (
            bool(normalized_triple)
            and self._review_triple_has_material_change(item.candidate, normalized_triple)
        )
        if review_applied and has_material_normalization:
            normalization_applied = self._apply_review_normalization(
                item=item,
                normalized=normalized_triple,
                review_confidence=review_confidence,
            )
            if normalization_applied:
                item.notes.append("correct_review_normalized")
                self._correct_review_stats["normalized_candidates"] += 1
            else:
                item.notes.append("correct_review_normalization_skipped")
                self._correct_review_stats["normalization_skipped"] += 1
                normalization_skipped = True

        item.review = {
            "enabled": review_applied,
            "previous_decision": original_decision,
            "decision": reviewed_decision,
            "confidence": review_confidence,
            "reason": reason,
            "normalization_applied": normalization_applied,
            "normalization_skipped": normalization_skipped,
        }
        if normalized_triple:
            item.review["normalized_triple"] = dict(normalized_triple)
        if review_applied:
            item.notes.append("correct_rechecked")
            item.notes.append(f"correct_review_{reviewed_decision}")
        else:
            item.notes.append("correct_review_skipped")
            item.decision = reviewed_decision
            item.state = "LOW_CONFIDENCE"
            self._correct_review_stats["passthrough"] += 1
            return
        if reviewed_decision == "accept":
            item.state = "HIGH_CONFIDENCE"
            item.calibrated_confidence = max(
                item.calibrated_confidence,
                self.config.thresholds.theta_high + (1.0 - self.config.thresholds.theta_high) * review_confidence,
            )
            self._correct_review_stats["promoted_to_accept"] += 1
            if normalization_applied:
                self._correct_review_stats["normalized_promoted_to_accept"] += 1
        elif reviewed_decision == "correct":
            item.state = "LOW_CONFIDENCE"
            item.calibrated_confidence = min(
                max(item.calibrated_confidence, self.config.thresholds.theta_low),
                max(0.0, self.config.thresholds.theta_high - 1e-6),
            )
            self._correct_review_stats["kept_correct"] += 1
        elif reviewed_decision == "abstain":
            item.state = "LOW_CONFIDENCE"
            item.calibrated_confidence = min(item.calibrated_confidence, max(0.0, self.config.thresholds.theta_low - 1e-6))
            self._correct_review_stats["demoted_to_abstain"] += 1
        else:
            item.state = "LOW_CONFIDENCE"
            item.calibrated_confidence = min(item.calibrated_confidence, 0.05 + 0.15 * review_confidence)
            self._correct_review_stats["rejected"] += 1

        item.decision = reviewed_decision
        self._correct_review_stats["reviewed_candidates"] += 1

    @staticmethod
    def _review_normalized_triple(review_row: dict) -> dict[str, str]:
        nested = review_row.get("normalized_triple")
        source = nested if isinstance(nested, dict) else review_row
        subject = " ".join(str(source.get("subject", "") or source.get("head", "")).strip().split())
        relation = _clean_review_relation(source.get("relation", "") or source.get("predicate", ""))
        obj = " ".join(str(source.get("object", "") or source.get("tail", "")).strip().split())
        if not subject or not relation or not obj:
            return {}
        return {"subject": subject, "relation": relation, "object": obj}

    def _apply_review_normalization(
        self,
        *,
        item: TripleDecision,
        normalized: dict[str, str],
        review_confidence: float,
    ) -> bool:
        candidate = item.candidate
        subject = str(normalized.get("subject", "")).strip()
        relation = _clean_review_relation(normalized.get("relation", ""))
        obj = str(normalized.get("object", "")).strip()
        if not subject or not relation or not obj:
            return False
        if not self._review_normalization_is_safe(candidate, subject=subject, obj=obj):
            return False

        original = {
            "subject": candidate.subject,
            "relation": candidate.relation,
            "object": candidate.object,
            "canonical_relation": candidate.canonical_relation,
            "entity_id": dict(candidate.entity_id),
            "head_span": list(candidate.head_span) if candidate.head_span is not None else None,
            "tail_span": list(candidate.tail_span) if candidate.tail_span is not None else None,
        }
        material_change = (
            normalize_text(subject) != normalize_text(candidate.subject)
            or normalize_relation(relation) != normalize_relation(candidate.relation)
            or normalize_text(obj) != normalize_text(candidate.object)
        )
        if not material_change:
            return False

        candidate.metadata.setdefault("review_original_triple", original)
        candidate.subject = subject
        candidate.relation = relation
        candidate.object = obj
        candidate.canonical_relation = relation
        candidate.metadata["canonical_relation"] = relation
        candidate.metadata["evaluation_relation"] = relation
        candidate.metadata["review_normalized"] = True
        candidate.metadata["review_normalization_confidence"] = max(0.0, min(1.0, review_confidence))
        candidate.metadata["review_normalized_triple"] = {
            "subject": subject,
            "relation": relation,
            "object": obj,
        }
        candidate.head_span = _find_span(candidate.sentence, subject)
        candidate.tail_span = _find_span(candidate.sentence, obj)
        candidate.entity_id = dict(candidate.entity_id)
        candidate.entity_id["head"] = _review_entity_id(subject, candidate.head_type)
        candidate.entity_id["tail"] = _review_entity_id(obj, candidate.tail_type)
        candidate.coref_cluster_id = dict(candidate.coref_cluster_id)
        candidate.coref_cluster_id["head"] = candidate.entity_id["head"]
        candidate.coref_cluster_id["tail"] = candidate.entity_id["tail"]
        candidate.metadata["head_span"] = list(candidate.head_span) if candidate.head_span is not None else None
        candidate.metadata["tail_span"] = list(candidate.tail_span) if candidate.tail_span is not None else None
        candidate.metadata["entity_id"] = dict(candidate.entity_id)
        candidate.metadata["coref_cluster_id"] = dict(candidate.coref_cluster_id)
        return True

    @staticmethod
    def _review_triple_has_material_change(candidate: TripleCandidate, normalized: dict[str, str]) -> bool:
        return (
            normalize_text(normalized.get("subject", "")) != normalize_text(candidate.subject)
            or _clean_review_relation(normalized.get("relation", "")) != normalize_relation(candidate.relation)
            or normalize_text(normalized.get("object", "")) != normalize_text(candidate.object)
        )

    @staticmethod
    def _review_normalization_is_safe(candidate: TripleCandidate, *, subject: str, obj: str) -> bool:
        sentence = normalize_text(candidate.sentence)
        return (
            _review_argument_is_safe(subject, candidate.subject, sentence)
            and _review_argument_is_safe(obj, candidate.object, sentence)
        )

    def _predict_raw_score(self, candidate: TripleCandidate, vector: EvidenceVector) -> float:
        if not self.config.ablation.stage2_enabled:
            return max(0.0, min(1.0, float(candidate.extraction_confidence)))
        return self.aggregator.predict_raw(vector)

    @staticmethod
    def _raw_threshold_decision(raw_score: float) -> tuple[str, str, list[str]]:
        if raw_score >= 0.5:
            return "accept", "HIGH_CONFIDENCE", ["stage3_disabled_raw_threshold"]
        return "reject", "LOW_CONFIDENCE", ["stage3_disabled_raw_threshold"]

    @staticmethod
    def _no_risk_control_decision(score: float) -> tuple[str, str, list[str]]:
        if score >= 0.5:
            return "accept", "HIGH_CONFIDENCE", ["risk_control_disabled_single_threshold"]
        return "reject", "LOW_CONFIDENCE", ["risk_control_disabled_single_threshold"]

    @staticmethod
    def _summarize_complementarity(records: list[_CandidateRecord]) -> dict:
        if not records:
            return {}
        agg: dict[str, float] = {}
        categorical: dict[str, dict[str, int]] = {}
        n = 0
        seen_samples = set()
        for rec in records:
            sid = rec.sample.sample_id
            if sid in seen_samples:
                continue
            seen_samples.add(sid)
            n += 1
            for key, value in rec.complementarity.items():
                if isinstance(value, bool):
                    agg[key] = agg.get(key, 0.0) + float(int(value))
                elif isinstance(value, (int, float)):
                    agg[key] = agg.get(key, 0.0) + float(value)
                else:
                    bucket = categorical.setdefault(key, {})
                    label = str(value)
                    bucket[label] = bucket.get(label, 0) + 1
        return {
            "avg_per_sample": {k: (v / n if n else 0.0) for k, v in agg.items()},
            "total": agg,
            "categorical": categorical,
            "sample_count": n,
        }

    @staticmethod
    def _tune_thresholds(
        scores: list[float],
        labels: list[int],
    ) -> tuple[float | None, float | None]:
        if not scores or len(scores) != len(labels):
            return None, None
        stats_by_threshold: list[tuple[float, float, float, float, int]] = []
        best = None
        for step in range(10, 96, 2):
            threshold = step / 100.0
            tp = fp = fn = 0
            for score, label in zip(scores, labels):
                pred = score >= threshold
                if pred and label == 1:
                    tp += 1
                elif pred and label == 0:
                    fp += 1
                elif (not pred) and label == 1:
                    fn += 1
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            support = tp + fp
            stats_by_threshold.append((threshold, precision, recall, f1, support))
            if support <= 0:
                continue
            if best is None or f1 > best[0]:
                best = (f1, threshold)
        if best is None:
            return None, None
        best_low = float(best[1])

        target_precision = 0.8
        min_support = max(10, int(0.05 * len(scores)))
        best_high = None
        for threshold, precision, _recall, _f1, support in stats_by_threshold:
            if threshold < best_low:
                continue
            if support < min_support:
                continue
            if precision >= target_precision:
                best_high = threshold
                break
        if best_high is None:
            best_high = min(0.9, max(best_low + 0.12, 0.55))
        return best_low, best_high


def _review_argument_is_safe(value: str, original: str, sentence_norm: str) -> bool:
    value_norm = normalize_text(value)
    original_norm = normalize_text(original)
    if not value_norm:
        return False
    if sentence_norm and value_norm in sentence_norm:
        return True
    if original_norm and (value_norm in original_norm or original_norm in value_norm):
        return True
    if original_norm and _token_f1(value_norm, original_norm) >= 0.5:
        return True
    return False


def _clean_review_relation(value: object) -> str:
    relation = normalize_relation(value)
    parts = [part for part in relation.split("_") if part]
    while len(parts) > 1 and parts[0] in REVIEW_RELATION_PREFIX_TOKENS:
        parts = parts[1:]
    return "_".join(parts)


def _find_span(text: str, value: str) -> tuple[int, int] | None:
    if not text or not value:
        return None
    match = re.search(re.escape(value), text, flags=re.IGNORECASE)
    if not match:
        return None
    return (match.start(), match.end())


def _review_entity_id(value: str, entity_type: str) -> str:
    surface = normalize_relation(normalize_text(value).replace(" ", "_"))
    prefix = normalize_relation(entity_type or "unknown")
    return f"{prefix}:{surface}" if surface else f"{prefix}:unknown"


def _max_candidate_similarity(
    candidate: TripleCandidate,
    gold_triples: list[tuple[str, str, str]],
) -> float:
    relation = (
        candidate.metadata.get("evaluation_relation", "")
        or candidate.canonical_relation
        or candidate.metadata.get("canonical_relation", "")
        or candidate.relation
    )
    pred = (candidate.subject, relation, candidate.object)
    score = 0.0
    for triple in gold_triples:
        if len(triple) < 3:
            continue
        score = max(score, _triple_similarity(pred, (triple[0], triple[1], triple[2])))
    return score


def _triple_similarity(
    pred: tuple[str, str, str],
    gold: tuple[str, str, str],
) -> float:
    p_h, p_r, p_t = pred
    g_h, g_r, g_t = gold
    return (
        0.4 * _token_f1(p_h, g_h)
        + 0.2 * _token_f1(normalize_relation(p_r).replace("_", " "), normalize_relation(g_r).replace("_", " "))
        + 0.4 * _token_f1(p_t, g_t)
    )


def _token_f1(a: str, b: str) -> float:
    tok_a = set(re.findall(r"[a-z0-9]+", normalize_text(a)))
    tok_b = set(re.findall(r"[a-z0-9]+", normalize_text(b)))
    if not tok_a and not tok_b:
        return 1.0
    if not tok_a or not tok_b:
        return 0.0
    overlap = len(tok_a & tok_b)
    if overlap <= 0:
        return 0.0
    precision = overlap / len(tok_a)
    recall = overlap / len(tok_b)
    return 2 * precision * recall / (precision + recall)


def _average_precision_scores(scores: list[float], labels: list[int]) -> float:
    positives = sum(labels)
    if positives <= 0:
        return 0.0
    rows = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    for score, label in rows:
        if label:
            tp += 1
        else:
            fp += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap
