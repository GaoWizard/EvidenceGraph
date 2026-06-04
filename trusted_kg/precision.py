from __future__ import annotations

import re
from typing import Any

from .types import TripleCandidate, normalize_relation, normalize_text


GENERIC_RELATIONS = {
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "do",
    "does",
    "did",
}

PRONOUN_TOKENS = {
    "he",
    "she",
    "it",
    "they",
    "there",
    "this",
    "that",
    "these",
    "those",
    "i",
    "we",
    "you",
    "who",
    "which",
    "someone",
    "something",
    "somewhere",
}

SPEECH_RELATIONS = {
    "said",
    "says",
    "say",
    "argues",
    "argued",
    "expects",
    "expected",
    "expect",
}


def token_count(value: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", str(value or "")))


def candidate_has_precision_risk(
    candidate: TripleCandidate,
    *,
    extractor_count: int | None = None,
) -> bool:
    subject = normalize_text(candidate.subject)
    relation = normalize_relation(candidate.relation)
    obj = normalize_text(candidate.object)
    agreement_count = max(1, int(extractor_count or candidate.metadata.get("extractor_count", 1) or 1))
    weak_agreement = agreement_count < 2

    if subject in {"there", "it"} and relation in GENERIC_RELATIONS:
        return True

    if subject in PRONOUN_TOKENS and weak_agreement:
        if relation in GENERIC_RELATIONS or relation in SPEECH_RELATIONS:
            return True
        if token_count(obj) >= 4 and candidate.extractor != "llm_fallback":
            return True

    if relation in GENERIC_RELATIONS and weak_agreement:
        if token_count(subject) <= 2 or token_count(obj) >= 5 or subject in PRONOUN_TOKENS:
            return True
        if float(candidate.extraction_confidence) < 0.68:
            return True

    if relation in {"used_to", "have", "has", "had"} and subject in PRONOUN_TOKENS:
        return True

    return False


def decision_has_precision_risk(decision: dict[str, Any]) -> bool:
    triple = decision.get("triple", {})
    evidence = decision.get("evidence_vector", {})
    candidate = TripleCandidate(
        subject=str(triple.get("subject", "")),
        relation=str(triple.get("relation", "")),
        object=str(triple.get("object", "")),
        extraction_confidence=float(triple.get("extraction_confidence", 0.0)),
        extractor=str(triple.get("extractor", "")),
        sentence=str(triple.get("sentence", "")),
        metadata=dict(triple.get("metadata", {})),
    )
    if candidate_has_precision_risk(candidate):
        return True
    subject = normalize_text(candidate.subject)
    semantic_refute = float(evidence.get("semantic_refute_score", 0.0))
    if semantic_refute >= 0.2 and subject in PRONOUN_TOKENS:
        return True
    return False


def precision_export_score(decision: dict[str, Any]) -> float:
    triple = decision.get("triple", {})
    evidence = decision.get("evidence_vector", {})
    extractor = str(triple.get("extractor", "")).strip().lower()
    decision_label = str(decision.get("decision", "")).strip().lower()
    state = str(decision.get("state", "")).strip().upper()
    extraction = float(triple.get("extraction_confidence", 0.0))
    raw = float(decision.get("raw_score", extraction))
    calibrated = float(decision.get("calibrated_confidence", extraction))
    semantic_support = max(0.0, min(1.0, float(evidence.get("semantic_support_score", 0.0))))
    semantic_refute = max(0.0, min(1.0, float(evidence.get("semantic_refute_score", 0.0))))
    extractor_agreement = max(0.0, min(1.0, float(evidence.get("extractor_agreement", 0.0))))
    score = 0.55 * calibrated + 0.25 * raw + 0.20 * extraction
    score *= 0.78 + 0.18 * semantic_support + 0.12 * extractor_agreement - 0.24 * semantic_refute
    score *= {
        "accept": 1.0,
        "correct": 0.84,
        "abstain": 0.36,
        "reject": 0.08,
    }.get(decision_label, 0.25)
    score *= {
        "HIGH_CONFIDENCE": 1.0,
        "LOW_CONFIDENCE": 0.92,
        "CONTRADICTORY": 0.12,
    }.get(state, 1.0)
    score *= {
        "llm": 1.02,
        "structured": 0.98,
        "rule": 0.9,
        "llm_fallback": 0.72,
        "clause": 0.64,
    }.get(extractor, 0.95)
    source_extractors = {
        str(name).strip().lower()
        for name in triple.get("metadata", {}).get("source_extractors", [])
        if str(name).strip()
    }
    if "llm" in source_extractors and "structured" in source_extractors:
        score *= 1.08
    if decision_has_precision_risk(decision):
        score *= 0.78
    return max(0.0, min(1.0, score))


def cap_per_sentence(
    rows: list[tuple[str, float, str]],
    *,
    top_k: int,
) -> list[str]:
    if top_k <= 0:
        return [line for _sentence, _score, line in rows]
    grouped: dict[str, list[tuple[float, str]]] = {}
    for sentence, score, line in rows:
        grouped.setdefault(sentence, []).append((score, line))
    limited: list[tuple[float, str]] = []
    for sentence_rows in grouped.values():
        sentence_rows.sort(key=lambda item: item[0], reverse=True)
        limited.extend(sentence_rows[:top_k])
    limited.sort(key=lambda item: item[0], reverse=True)
    return [line for _score, line in limited]
