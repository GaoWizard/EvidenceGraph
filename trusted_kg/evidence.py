from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

from .precision import GENERIC_RELATIONS, candidate_has_precision_risk, token_count
from .types import EvidenceVector, TripleCandidate, normalize_relation, normalize_text


NEGATION_HINTS = {"not", "no", "never", "none", "without", "neither", "nor"}


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


class SemanticVerifier:
    def score(self, text: str, candidate: TripleCandidate) -> tuple[float, float]:
        text_norm = normalize_text(text)
        subject_norm = normalize_text(candidate.subject)
        object_norm = normalize_text(candidate.object)
        relation_norm = normalize_relation(candidate.relation).replace("_", " ")

        support = 0.0
        if subject_norm and subject_norm in text_norm:
            support += 0.35
        if object_norm and object_norm in text_norm:
            support += 0.35
        relation_tokens = [token for token in relation_norm.split() if token]
        if relation_tokens and any(token in text_norm for token in relation_tokens):
            support += 0.2
        if candidate.sentence and normalize_text(candidate.sentence) in text_norm:
            support += 0.1
        support = max(0.0, min(1.0, support))

        refute = 0.0
        if any(word in text_norm for word in NEGATION_HINTS):
            # Weak heuristic for contradiction in sentence-level evidence.
            refute += 0.35
        # If subject/object not in text, heavily suspicious.
        if subject_norm and subject_norm not in text_norm:
            refute += 0.35
        if object_norm and object_norm not in text_norm:
            refute += 0.35
        refute = max(0.0, min(1.0, refute))
        return support, refute


class TypeConstraintChecker:
    relation_domain = {
        "spouse": {"person"},
        "birth_place": {"person"},
        "ceo_of": {"person"},
        "founder_of": {"person"},
        "author_of": {"person"},
        "capital_of": {"location"},
        "city_served": {"organization", "location"},
    }
    relation_range = {
        "spouse": {"person"},
        "birth_place": {"location"},
        "ceo_of": {"organization"},
        "founder_of": {"organization"},
        "author_of": {"work"},
        "capital_of": {"location"},
        "located_in": {"location"},
        "city_served": {"location"},
    }

    def infer_entity_type(self, entity: str) -> str:
        name = normalize_text(entity)
        if not name:
            return "unknown"
        tokens = set(re.findall(r"[a-z0-9]+", name))
        if any(token in {"inc", "corp", "ltd", "llc", "company", "university", "office"} for token in tokens):
            return "organization"
        if any(token in {"city", "country", "state", "province", "river", "mountain"} for token in tokens):
            return "location"
        if any(token in {"airport", "tower", "museum", "bridge"} for token in tokens):
            return "location"
        if any(token in {"novel", "book", "album", "song", "film", "movie"} for token in tokens):
            return "work"
        # Basic person prior: two title-case words or human titles often appear.
        if len(tokens) >= 2:
            return "person"
        return "unknown"

    def score(self, candidate: TripleCandidate) -> tuple[float, float, float]:
        relation = normalize_relation(candidate.canonical_relation or candidate.metadata.get("canonical_relation", candidate.relation))
        head_type = str(candidate.head_type or self.infer_entity_type(candidate.subject))
        tail_type = str(candidate.tail_type or self.infer_entity_type(candidate.object))
        match_score = 0.6 if head_type != "unknown" and tail_type != "unknown" else 0.35

        domain_targets = self.relation_domain.get(relation)
        range_targets = self.relation_range.get(relation)

        if domain_targets is None:
            domain_score = 0.5
        else:
            domain_score = 1.0 if head_type in domain_targets else 0.15

        if range_targets is None:
            range_score = 0.5
        else:
            range_score = 1.0 if tail_type in range_targets else 0.15

        return match_score, domain_score, range_score


class RelationReranker:
    def score_direction(self, candidate: TripleCandidate) -> float:
        relation = normalize_relation(candidate.canonical_relation or candidate.metadata.get("canonical_relation", candidate.relation))
        # For highly directional relations, penalize if object looks like person for location range.
        if relation in {"birth_place", "located_in", "capital_of"}:
            if _looks_like_person(candidate.object):
                return 0.2
            return 0.8
        return 0.6


@dataclass
class EvidenceAggregator:
    """
    Learnable weighted scorer over EvidenceVector.
    score = sigmoid(sum_i w_i * feature_i + bias)
    """

    weights: dict[str, float]
    bias: float = 0.0

    @classmethod
    def default(cls) -> "EvidenceAggregator":
        return cls(
            weights={
                "semantic_support_score": 0.15,
                "semantic_refute_score": -0.15,
                "type_match_score": 0.34,
                "relation_domain_score": 0.05,
                "relation_range_score": 0.05,
                "graph_density_score": 0.1,
                "path_existence_score": 0.1,
                "extractor_agreement": 0.0,
                "extraction_confidence": 2.07,
                "epistemic_uncertainty": -0.05,
                "aleatoric_uncertainty": -0.1,
                "graph_consistency_score": 0.1,
                "contradiction_score": -1.0,
                "tuple_style_score": 0.17,
                "llm_source_score": -1.37,
                "clause_source_score": 0.6,
                "structured_source_score": 0.1,
                "precision_risk_score": -0.42,
                "fallback_only_score": -0.33,
                "generic_relation_score": 0.0,
                "object_length_ratio": 0.43,
                "relation_specificity_score": 0.05,
                "llm_penalty_confidence_score": 0.18,
                "structured_safe_confidence_score": 0.62,
                "long_object_confidence_score": 0.48,
            },
            bias=-0.53,
        )

    def predict_raw(self, vector: EvidenceVector) -> float:
        features = vector.to_feature_dict()
        total = self.bias
        for name, weight in self.weights.items():
            total += weight * float(features.get(name, 0.0))
        return _sigmoid(total)

    def fit(
        self,
        vectors: Iterable[EvidenceVector],
        labels: Iterable[int],
        *,
        lr: float = 0.05,
        epochs: int = 200,
    ) -> None:
        vectors_list = list(vectors)
        labels_list = list(labels)
        if not vectors_list or len(vectors_list) != len(labels_list):
            return

        feature_names = list(self.weights.keys())
        for _ in range(max(1, int(epochs))):
            grad_w = {name: 0.0 for name in feature_names}
            grad_b = 0.0
            for vector, label in zip(vectors_list, labels_list):
                features = vector.to_feature_dict()
                pred = self.predict_raw(vector)
                error = pred - float(label)
                grad_b += error
                for name in feature_names:
                    grad_w[name] += error * float(features.get(name, 0.0))
            scale = 1.0 / len(vectors_list)
            grad_b *= scale
            for name in feature_names:
                grad_w[name] *= scale
                self.weights[name] -= lr * grad_w[name]
            self.bias -= lr * grad_b


class EvidenceAssembler:
    def __init__(self):
        self.semantic = SemanticVerifier()
        self.type_checker = TypeConstraintChecker()
        self.reranker = RelationReranker()

    def build(
        self,
        *,
        text: str,
        candidate: TripleCandidate,
        extractor_count: int,
        graph_density_score: float,
        path_existence_score: float,
        epistemic_uncertainty: float,
        aleatoric_uncertainty: float,
        graph_consistency_score: float,
        contradiction_score: float,
        llm_support_score: float | None = None,
        llm_refute_score: float | None = None,
    ) -> EvidenceVector:
        support, refute = self.semantic.score(text, candidate)
        if llm_support_score is not None:
            support = 0.35 * support + 0.65 * max(0.0, min(1.0, llm_support_score))
        if llm_refute_score is not None:
            refute = 0.35 * refute + 0.65 * max(0.0, min(1.0, llm_refute_score))
        type_match, domain_score, range_score = self.type_checker.score(candidate)
        direction_score = self.reranker.score_direction(candidate)
        support = max(0.0, min(1.0, 0.8 * support + 0.2 * direction_score))
        relation = normalize_relation(candidate.canonical_relation or candidate.metadata.get("canonical_relation", candidate.relation))
        sentence = str(candidate.sentence or text or "")
        sentence_tokens = max(1, token_count(sentence))
        object_length_ratio = max(0.0, min(1.0, token_count(candidate.object) / sentence_tokens))
        sources = set(candidate.metadata.get("source_extractors", [candidate.extractor]))
        relation_tokens = token_count(relation.replace("_", " "))
        precision_risk = 1.0 if candidate_has_precision_risk(candidate, extractor_count=extractor_count) else 0.0
        llm_source_score = 1.0 if "llm_fallback" in sources else 0.0
        structured_source_score = 1.0 if "structured" in sources else 0.0
        fallback_only_score = 1.0 if candidate.metadata.get("fallback_only") else 0.0
        confidence = max(0.0, min(1.0, candidate.extraction_confidence))
        llm_penalty_confidence_score = max(0.0, min(1.0, confidence * (1.0 - llm_source_score)))
        structured_safe_confidence_score = max(
            0.0,
            min(1.0, confidence * structured_source_score * (1.0 - fallback_only_score)),
        )
        long_object_confidence_score = max(0.0, min(1.0, confidence * object_length_ratio))

        return EvidenceVector(
            semantic_support_score=support,
            semantic_refute_score=refute,
            type_match_score=type_match,
            relation_domain_score=domain_score,
            relation_range_score=range_score,
            graph_density_score=max(0.0, min(1.0, graph_density_score)),
            path_existence_score=max(0.0, min(1.0, path_existence_score)),
            extractor_agreement=max(0.0, min(1.0, extractor_count / 4.0)),
            extraction_confidence=confidence,
            epistemic_uncertainty=max(0.0, min(1.0, epistemic_uncertainty)),
            aleatoric_uncertainty=max(0.0, min(1.0, aleatoric_uncertainty)),
            graph_consistency_score=max(0.0, min(1.0, graph_consistency_score)),
            contradiction_score=max(0.0, min(1.0, contradiction_score)),
            tuple_style_score=1.0 if candidate.metadata.get("tuple_style") else 0.0,
            llm_source_score=llm_source_score,
            clause_source_score=1.0 if "clause" in sources else 0.0,
            structured_source_score=structured_source_score,
            precision_risk_score=precision_risk,
            fallback_only_score=fallback_only_score,
            generic_relation_score=1.0 if relation in GENERIC_RELATIONS else 0.0,
            object_length_ratio=object_length_ratio,
            relation_specificity_score=1.0 if 1 <= relation_tokens <= 3 and relation not in GENERIC_RELATIONS else 0.0,
            llm_penalty_confidence_score=llm_penalty_confidence_score,
            structured_safe_confidence_score=structured_safe_confidence_score,
            long_object_confidence_score=long_object_confidence_score,
        )


def _looks_like_person(entity: str) -> bool:
    tokens = re.findall(r"[A-Za-z]+", entity or "")
    if len(tokens) >= 2 and all(token[:1].isupper() for token in tokens[:2]):
        return True
    return False
