from __future__ import annotations

from datetime import datetime, timezone

from .evaluation import evaluate_confidence, evaluate_kg_completion, evaluate_openie
from .types import DataSample, EvidenceVector, TripleCandidate, TripleDecision, normalize_relation, normalize_text


def evaluate_raw_candidates(
    *,
    method_name: str,
    samples: list[DataSample],
    candidate_groups: list[list[TripleCandidate]],
) -> dict:
    predicted_by_sample: list[list[TripleDecision]] = []
    gold_by_sample: list[list[tuple[str, str, str]]] = []
    sample_outputs: list[dict] = []
    accepted_edges: list[tuple[str, str, str]] = []

    for sample, candidates in zip(samples, candidate_groups):
        decisions: list[TripleDecision] = []
        for candidate in candidates:
            confidence = max(0.0, min(1.0, float(candidate.extraction_confidence)))
            decision = TripleDecision(
                candidate=candidate,
                evidence=EvidenceVector(extraction_confidence=confidence),
                raw_score=confidence,
                calibrated_confidence=confidence,
                decision="accept",
                state=("HIGH_CONFIDENCE" if confidence >= 0.5 else "LOW_CONFIDENCE"),
                notes=[f"raw_method:{method_name}"],
            )
            decisions.append(decision)
            accepted_edges.append(
                (
                    normalize_text(candidate.subject),
                    normalize_relation(candidate.relation),
                    normalize_text(candidate.object),
                )
            )
        predicted_by_sample.append(decisions)
        gold_by_sample.append(sample.triples)
        sample_outputs.append(
            {
                "sample_id": sample.sample_id,
                "text": sample.text,
                "gold_triples": [list(t) for t in sample.triples],
                "decisions": [item.to_dict() for item in decisions],
            }
        )

    metrics = {
        "openie": evaluate_openie(predicted_by_sample, gold_by_sample),
        "confidence": evaluate_confidence(predicted_by_sample, gold_by_sample),
        "kg_quality": evaluate_kg_completion(accepted_edges),
    }
    candidate_count = sum(len(group) for group in candidate_groups)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline": [method_name],
        "sample_count": len(samples),
        "metrics": metrics,
        "kg_counts": {
            "accepted": candidate_count,
            "low_confidence": 0,
            "contradictory": 0,
            "rejected": 0,
        },
        "sample_outputs": sample_outputs,
    }
