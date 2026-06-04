from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value).strip().lower()
    return " ".join(text.split())


def normalize_relation(value: Any) -> str:
    raw = "" if value is None else str(value).strip()
    raw = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw)
    rel = normalize_text(raw).replace("-", "_").replace(" ", "_")
    while "__" in rel:
        rel = rel.replace("__", "_")
    return rel.strip("_")


@dataclass
class TripleCandidate:
    subject: str
    relation: str
    object: str
    extraction_confidence: float
    extractor: str
    sentence: str = ""
    head_span: tuple[int, int] | None = None
    tail_span: tuple[int, int] | None = None
    head_type: str = "unknown"
    tail_type: str = "unknown"
    canonical_relation: str = ""
    entity_id: dict[str, str] = field(default_factory=dict)
    coref_cluster_id: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def key(self) -> tuple[str, str, str]:
        return (
            normalize_text(self.subject),
            normalize_relation(self.relation),
            normalize_text(self.object),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "extraction_confidence": float(self.extraction_confidence),
            "extractor": self.extractor,
            "sentence": self.sentence,
            "head_span": list(self.head_span) if self.head_span is not None else None,
            "tail_span": list(self.tail_span) if self.tail_span is not None else None,
            "head_type": self.head_type,
            "tail_type": self.tail_type,
            "canonical_relation": self.canonical_relation,
            "entity_id": dict(self.entity_id),
            "coref_cluster_id": dict(self.coref_cluster_id),
            "metadata": dict(self.metadata),
        }


@dataclass
class EvidenceVector:
    semantic_support_score: float = 0.0
    semantic_refute_score: float = 0.0
    type_match_score: float = 0.0
    relation_domain_score: float = 0.0
    relation_range_score: float = 0.0
    graph_density_score: float = 0.0
    path_existence_score: float = 0.0
    extractor_agreement: float = 0.0
    extraction_confidence: float = 0.0
    epistemic_uncertainty: float = 0.0
    aleatoric_uncertainty: float = 0.0
    graph_consistency_score: float = 0.0
    contradiction_score: float = 0.0
    tuple_style_score: float = 0.0
    llm_source_score: float = 0.0
    clause_source_score: float = 0.0
    structured_source_score: float = 0.0
    precision_risk_score: float = 0.0
    fallback_only_score: float = 0.0
    generic_relation_score: float = 0.0
    object_length_ratio: float = 0.0
    relation_specificity_score: float = 0.0
    llm_penalty_confidence_score: float = 0.0
    structured_safe_confidence_score: float = 0.0
    long_object_confidence_score: float = 0.0

    def to_feature_dict(self) -> dict[str, float]:
        return {
            "semantic_support_score": float(self.semantic_support_score),
            "semantic_refute_score": float(self.semantic_refute_score),
            "type_match_score": float(self.type_match_score),
            "relation_domain_score": float(self.relation_domain_score),
            "relation_range_score": float(self.relation_range_score),
            "graph_density_score": float(self.graph_density_score),
            "path_existence_score": float(self.path_existence_score),
            "extractor_agreement": float(self.extractor_agreement),
            "extraction_confidence": float(self.extraction_confidence),
            "epistemic_uncertainty": float(self.epistemic_uncertainty),
            "aleatoric_uncertainty": float(self.aleatoric_uncertainty),
            "graph_consistency_score": float(self.graph_consistency_score),
            "contradiction_score": float(self.contradiction_score),
            "tuple_style_score": float(self.tuple_style_score),
            "llm_source_score": float(self.llm_source_score),
            "clause_source_score": float(self.clause_source_score),
            "structured_source_score": float(self.structured_source_score),
            "precision_risk_score": float(self.precision_risk_score),
            "fallback_only_score": float(self.fallback_only_score),
            "generic_relation_score": float(self.generic_relation_score),
            "object_length_ratio": float(self.object_length_ratio),
            "relation_specificity_score": float(self.relation_specificity_score),
            "llm_penalty_confidence_score": float(self.llm_penalty_confidence_score),
            "structured_safe_confidence_score": float(self.structured_safe_confidence_score),
            "long_object_confidence_score": float(self.long_object_confidence_score),
        }


@dataclass
class TripleDecision:
    candidate: TripleCandidate
    evidence: EvidenceVector
    raw_score: float
    calibrated_confidence: float
    decision: str
    state: str
    notes: list[str] = field(default_factory=list)
    review: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "triple": self.candidate.to_dict(),
            "evidence_vector": self.evidence.to_feature_dict(),
            "raw_score": float(self.raw_score),
            "calibrated_confidence": float(self.calibrated_confidence),
            "decision": self.decision,
            "state": self.state,
            "notes": list(self.notes),
            "review": dict(self.review),
        }


@dataclass
class KGFacts:
    accepted: list[TripleDecision] = field(default_factory=list)
    low_confidence: list[TripleDecision] = field(default_factory=list)
    contradictory: list[TripleDecision] = field(default_factory=list)
    rejected: list[TripleDecision] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return {
            "accepted": len(self.accepted),
            "low_confidence": len(self.low_confidence),
            "contradictory": len(self.contradictory),
            "rejected": len(self.rejected),
        }


@dataclass
class DataSample:
    sample_id: str
    text: str
    triples: list[tuple[str, str, str]] = field(default_factory=list)
