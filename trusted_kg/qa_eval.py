from __future__ import annotations

import copy
import json
import math
import random
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import LLMConfig, get_logger, stable_cache_key
from .types import DataSample, normalize_relation, normalize_text

logger = get_logger("QAEval")


QUESTION_TEMPLATES = {
    "birth_place": "Where was {subject} born?",
    "death_place": "Where did {subject} die?",
    "birth_date": "When was {subject} born?",
    "birth_year": "What is the birth year of {subject}?",
    "capital": "What is the capital of {subject}?",
    "capital_of": "Which country is {subject} the capital of?",
    "country": "Which country is {subject} in?",
    "city_served": "Which city does {subject} serve?",
    "leader_name": "Who is the leader of {subject}?",
    "leader": "Who leads {subject}?",
    "leader_title": "What is the leader title of {subject}?",
    "language": "What language is used in {subject}?",
    "club": "Which club is {subject} associated with?",
    "manager": "Who manages {subject}?",
    "operator": "Who operates {subject}?",
    "owner": "Who owns {subject}?",
    "manufacturer": "Who manufactures {subject}?",
    "builder": "Who built {subject}?",
    "architect": "Who designed {subject}?",
    "author": "Who wrote {subject}?",
    "creator": "Who created {subject}?",
    "publisher": "Who published {subject}?",
    "genre": "What is the genre of {subject}?",
    "occupation": "What is the occupation of {subject}?",
    "alma_mater": "What is the alma mater of {subject}?",
    "nationality": "What is the nationality of {subject}?",
    "city": "Which city is associated with {subject}?",
    "state": "Which state is associated with {subject}?",
    "region": "Which region is associated with {subject}?",
    "foundation_place": "Where was {subject} founded?",
    "ground": "What is the ground of {subject}?",
    "record_label": "What is the record label of {subject}?",
    "currency": "What is the currency of {subject}?",
    "party": "Which party is {subject} associated with?",
    "launch_site": "What is the launch site of {subject}?",
    "location": "Where is {subject} located?",
    "located_in": "Where is {subject} located?",
    "is_part_of": "What is {subject} part of?",
    "related_mean_of_transportation": "What transportation is related to {subject}?",
    "works_for": "Which organization does {subject} work for?",
    "ceo_of": "Which organization is {subject} the CEO of?",
    "founder_of": "Which organization did {subject} found?",
    "author_of": "Which work did {subject} author?",
}

PLACE_RELATION_HINTS = {
    "location",
    "birth_place",
    "death_place",
    "city",
    "state",
    "country",
    "region",
    "foundation_place",
    "launch_site",
}
PERSON_RELATION_HINTS = {
    "leader_name",
    "leader",
    "manager",
    "architect",
    "author",
    "creator",
    "owner",
    "operator",
    "builder",
}
TIME_RELATION_HINTS = {"birth_date", "birth_year", "death_date", "active_years_start_year", "established"}

GENERIC_ANSWER_PREFIX_TOKENS = {
    "a",
    "an",
    "the",
    "called",
    "named",
    "known",
    "as",
}
GENERIC_ANSWER_SUFFIX_TOKENS = {
    "language",
    "languages",
    "music",
    "genre",
    "metre",
    "metres",
    "meter",
    "meters",
    "above",
    "sea",
    "level",
}
GENERIC_OBJECT_WRAPPER_PREFIXES = (
    "the city of ",
    "city of ",
    "the region of ",
    "region of ",
    "the state of ",
    "state of ",
    "the country of ",
    "country of ",
    "the province of ",
    "province of ",
    "the county of ",
    "county of ",
    "the municipality of ",
    "municipality of ",
    "the town of ",
    "town of ",
    "the village of ",
    "village of ",
)
TIMEZONE_PREFIXES = ("in the ", "in ", "the ")
NUMERIC_CONTEXT_TOKENS = GENERIC_ANSWER_SUFFIX_TOKENS | {
    "approximately",
    "about",
    "around",
}
RELATION_STOP_TOKENS = {
    "a",
    "an",
    "and",
    "has",
    "have",
    "in",
    "is",
    "of",
    "or",
    "related",
    "the",
    "to",
    "use",
    "used",
    "uses",
}
ORDINAL_TOKENS = {
    "1st",
    "2nd",
    "3rd",
    "4th",
    "5th",
    "6th",
    "7th",
    "8th",
    "9th",
    "10th",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
}
RELATION_TOKEN_ALIASES = {
    "called": "name",
    "operated": "operate",
    "operating": "operate",
    "operator": "operate",
    "organisation": "organization",
    "owned": "own",
    "owner": "own",
    "owners": "own",
    "serves": "serve",
    "served": "serve",
    "serving": "serve",
    "signed": "sign",
}
RELATION_QUERY_EXPANSIONS = {
    "city_served": {"serve"},
    "record_label": {"sign"},
    "region_served": {"serve"},
}
GENERIC_RELATION_VALUES = {"are", "be", "been", "being", "has", "have", "is", "was", "were"}


@dataclass
class QASample:
    qa_id: str
    sample_id: str
    question: str
    answer: str
    subject: str
    relation: str
    source_text: str
    supporting_triple: tuple[str, str, str]
    relation_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "qa_id": self.qa_id,
            "sample_id": self.sample_id,
            "question": self.question,
            "answer": self.answer,
            "subject": self.subject,
            "relation": self.relation,
            "source_text": self.source_text,
            "supporting_triple": list(self.supporting_triple),
            "relation_text": self.relation_text,
        }


@dataclass
class ClaimSample:
    claim_id: str
    sample_id: str
    claim: str
    label: str
    subject: str
    relation: str
    object: str
    source_text: str
    witness_triple: tuple[str, str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "sample_id": self.sample_id,
            "claim": self.claim,
            "label": self.label,
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "source_text": self.source_text,
            "witness_triple": list(self.witness_triple) if self.witness_triple else None,
        }


@dataclass
class EvidenceItem:
    evidence_id: str
    source_type: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_type": self.source_type,
            "content": self.content,
            "score": float(self.score),
            "metadata": dict(self.metadata),
        }


@dataclass
class QAResponse:
    answer: str
    abstained: bool
    confidence: float
    citations: list[str]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "abstained": bool(self.abstained),
            "confidence": float(self.confidence),
            "citations": list(self.citations),
            "reason": self.reason,
        }


@dataclass
class ClaimResponse:
    label: str
    confidence: float
    citations: list[str]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": float(self.confidence),
            "citations": list(self.citations),
            "reason": self.reason,
        }


@dataclass
class KGRecord:
    evidence_id: str
    sample_id: str
    subject: str
    relation: str
    object: str
    extraction_confidence: float
    raw_score: float
    calibrated_confidence: float
    decision: str
    state: str
    semantic_refute_score: float
    contradiction_score: float
    notes: list[str] = field(default_factory=list)

    def triple_text(self) -> str:
        relation_text = verbalize_relation(self.relation)
        return f"({self.subject}; {relation_text}; {self.object})"


def build_factoid_qa_benchmark(
    samples: list[DataSample],
    *,
    max_questions: int | None = None,
    seed: int = 42,
    skip_complex_answers: bool = True,
    max_answer_tokens: int = 8,
) -> list[QASample]:
    items: list[QASample] = []
    for sample in samples:
        for index, triple in enumerate(sample.triples, start=1):
            subject, relation, answer = triple
            relation_norm = normalize_relation(relation)
            if not relation_norm:
                continue
            if skip_complex_answers and _is_complex_answer(answer, max_answer_tokens=max_answer_tokens):
                continue
            relation_text = verbalize_relation(relation_norm)
            question = render_question(subject, relation_norm)
            items.append(
                QASample(
                    qa_id=f"{sample.sample_id}::qa::{index}",
                    sample_id=sample.sample_id,
                    question=question,
                    answer=str(answer),
                    subject=str(subject),
                    relation=relation_norm,
                    source_text=sample.text,
                    supporting_triple=(str(subject), relation_norm, str(answer)),
                    relation_text=relation_text,
                )
            )
    if max_questions is None or len(items) <= max_questions:
        return items
    return _sample_relation_diverse(items, max_questions=max_questions, seed=seed)


def build_claim_verification_benchmark(
    samples: list[DataSample],
    *,
    max_claims: int | None = None,
    seed: int = 42,
    include_insufficient: bool = True,
) -> list[ClaimSample]:
    rng = random.Random(seed)
    relation_to_objects: dict[str, list[str]] = defaultdict(list)
    all_relations: list[str] = []
    for sample in samples:
        for subject, relation, obj in sample.triples:
            relation_norm = normalize_relation(relation)
            if not relation_norm:
                continue
            relation_to_objects[relation_norm].append(str(obj))
            all_relations.append(relation_norm)

    items: list[ClaimSample] = []
    seen_keys = set()
    for sample in samples:
        sample_relations = {normalize_relation(triple[1]) for triple in sample.triples}
        for index, triple in enumerate(sample.triples, start=1):
            subject, relation, obj = triple
            relation_norm = normalize_relation(relation)
            if not relation_norm:
                continue
            supported = ClaimSample(
                claim_id=f"{sample.sample_id}::claim::supported::{index}",
                sample_id=sample.sample_id,
                claim=render_claim(subject, relation_norm, obj),
                label="supported",
                subject=str(subject),
                relation=relation_norm,
                object=str(obj),
                source_text=sample.text,
                witness_triple=(str(subject), relation_norm, str(obj)),
            )
            key = (supported.sample_id, supported.label, supported.subject, supported.relation, supported.object)
            if key not in seen_keys:
                seen_keys.add(key)
                items.append(supported)

            candidates = [
                candidate
                for candidate in relation_to_objects.get(relation_norm, [])
                if normalize_text(candidate) != normalize_text(obj)
            ]
            if candidates:
                alt_object = rng.choice(candidates)
                refuted = ClaimSample(
                    claim_id=f"{sample.sample_id}::claim::refuted::{index}",
                    sample_id=sample.sample_id,
                    claim=render_claim(subject, relation_norm, alt_object),
                    label="refuted",
                    subject=str(subject),
                    relation=relation_norm,
                    object=str(alt_object),
                    source_text=sample.text,
                    witness_triple=(str(subject), relation_norm, str(obj)),
                )
                key = (refuted.sample_id, refuted.label, refuted.subject, refuted.relation, refuted.object)
                if key not in seen_keys:
                    seen_keys.add(key)
                    items.append(refuted)

        if include_insufficient:
            unavailable_relations = [rel for rel in relation_to_objects.keys() if rel not in sample_relations]
            if unavailable_relations and sample.triples:
                base_subject = str(sample.triples[0][0])
                relation_norm = rng.choice(sorted(unavailable_relations))
                obj = rng.choice(relation_to_objects[relation_norm])
                insufficient = ClaimSample(
                    claim_id=f"{sample.sample_id}::claim::insufficient",
                    sample_id=sample.sample_id,
                    claim=render_claim(base_subject, relation_norm, obj),
                    label="insufficient",
                    subject=base_subject,
                    relation=relation_norm,
                    object=str(obj),
                    source_text=sample.text,
                    witness_triple=None,
                )
                key = (
                    insufficient.sample_id,
                    insufficient.label,
                    insufficient.subject,
                    insufficient.relation,
                    insufficient.object,
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    items.append(insufficient)

    if max_claims is None or len(items) <= max_claims:
        return items
    return _sample_claim_diverse(items, max_claims=max_claims, seed=seed)


def build_text_corpus(samples: list[DataSample]) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    for sample in samples:
        for index, chunk in enumerate(split_text_chunks(sample.text), start=1):
            items.append(
                EvidenceItem(
                    evidence_id=f"text:{sample.sample_id}:{index}",
                    source_type="text",
                    content=chunk,
                    score=0.0,
                    metadata={"sample_id": sample.sample_id},
                )
            )
    return items


def build_kg_records(sample_outputs: list[dict[str, Any]]) -> list[KGRecord]:
    records: list[KGRecord] = []
    for sample_row in sample_outputs:
        sample_id = str(sample_row.get("sample_id", ""))
        for index, decision in enumerate(sample_row.get("decisions", []), start=1):
            triple = decision.get("triple", {}) if isinstance(decision, dict) else {}
            evidence = decision.get("evidence_vector", {}) if isinstance(decision, dict) else {}
            subject = str(triple.get("subject", "")).strip()
            relation = normalize_relation(triple.get("relation", ""))
            obj = str(triple.get("object", "")).strip()
            if not subject or not relation or not obj:
                continue
            records.append(
                KGRecord(
                    evidence_id=f"triple:{sample_id}:{index}",
                    sample_id=sample_id,
                    subject=subject,
                    relation=relation,
                    object=obj,
                    extraction_confidence=_clamp_prob(triple.get("extraction_confidence", 0.0)),
                    raw_score=_clamp_prob(decision.get("raw_score", 0.0)),
                    calibrated_confidence=_clamp_prob(decision.get("calibrated_confidence", 0.0)),
                    decision=str(decision.get("decision", "")).strip().lower(),
                    state=str(decision.get("state", "")).strip().upper(),
                    semantic_refute_score=_clamp_prob(evidence.get("semantic_refute_score", 0.0)),
                    contradiction_score=_clamp_prob(evidence.get("contradiction_score", 0.0)),
                    notes=[str(item) for item in decision.get("notes", []) if str(item).strip()],
                )
            )
    return records


class QAAnswerer:
    def __init__(self, config: LLMConfig, *, mode: str = "auto"):
        self.config = copy.deepcopy(config)
        forced_mode = str(mode or "auto").strip().lower()
        if forced_mode in {"api", "mock"}:
            self.config.mode = forced_mode
        self.mode = str(self.config.mode or "mock").strip().lower()
        self.client = None
        self.cache_enabled = bool(getattr(self.config, "cache_enabled", True))
        self.cache_dir = Path(getattr(self.config, "cache_dir", "results/llm_cache")) / "qa"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.mode == "api" and self.config.api_key:
            self.client = self._build_client(self.config)
            if self.client is None:
                self.mode = "mock"
        else:
            self.mode = "mock"

    @staticmethod
    def _build_client(config: LLMConfig):
        try:
            from openai import OpenAI
        except Exception:
            logger.warning("openai package unavailable, fallback to mock answerer.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("OpenAI QA init failed (%s), fallback to mock mode.", exc)
            return None

    def answer(
        self,
        qa: QASample,
        evidence_items: list[EvidenceItem],
        *,
        allow_external_knowledge: bool,
    ) -> QAResponse:
        if self.mode == "api" and self.client is not None:
            cached = self._load_cache(
                qa=qa,
                evidence_items=evidence_items,
                allow_external_knowledge=allow_external_knowledge,
            )
            if cached is not None:
                return cached
            try:
                response = self._api_answer(
                    qa=qa,
                    evidence_items=evidence_items,
                    allow_external_knowledge=allow_external_knowledge,
                )
                self._save_cache(
                    qa=qa,
                    evidence_items=evidence_items,
                    allow_external_knowledge=allow_external_knowledge,
                    response=response,
                )
                return response
            except Exception as exc:
                logger.warning("QA answerer failed (%s), fallback to mock answerer.", exc)
        return self._mock_answer(qa=qa, evidence_items=evidence_items)

    def verify_claim(
        self,
        claim: ClaimSample,
        evidence_items: list[EvidenceItem],
        *,
        allow_external_knowledge: bool,
    ) -> ClaimResponse:
        if self.mode == "api" and self.client is not None:
            cached = self._load_claim_cache(
                claim=claim,
                evidence_items=evidence_items,
                allow_external_knowledge=allow_external_knowledge,
            )
            if cached is not None:
                return cached
            try:
                response = self._api_verify_claim(
                    claim=claim,
                    evidence_items=evidence_items,
                    allow_external_knowledge=allow_external_knowledge,
                )
                self._save_claim_cache(
                    claim=claim,
                    evidence_items=evidence_items,
                    allow_external_knowledge=allow_external_knowledge,
                    response=response,
                )
                return response
            except Exception as exc:
                logger.warning("Claim verifier failed (%s), fallback to mock verifier.", exc)
        return self._mock_verify_claim(claim=claim, evidence_items=evidence_items)

    def _api_answer(
        self,
        *,
        qa: QASample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
    ) -> QAResponse:
        if evidence_items:
            system_prompt = (
                "You are a factual QA model. "
                "Answer strictly using the provided evidence. "
                "If the evidence is insufficient, conflicting, or does not directly support an answer, abstain. "
                "Return JSON only with keys: answer, abstain, confidence, citations, reason. "
                "confidence must be in [0,1]. citations must contain evidence ids."
            )
        else:
            system_prompt = (
                "You are a factual QA model. "
                "Answer the question as accurately as possible. "
                "If you are not confident, abstain instead of guessing. "
                "Return JSON only with keys: answer, abstain, confidence, citations, reason. "
                "confidence must be in [0,1]. citations must be an empty list."
            )

        user_lines = [f"Question: {qa.question}"]
        if evidence_items:
            user_lines.append("")
            user_lines.append("Evidence:")
            for item in evidence_items:
                user_lines.append(
                    f"- id={item.evidence_id} | type={item.source_type} | score={item.score:.4f} | content={item.content}"
                )
            if allow_external_knowledge:
                user_lines.append("")
                user_lines.append("You may use external knowledge only to disambiguate phrasing, not to add unsupported facts.")
            else:
                user_lines.append("")
                user_lines.append("Use only the evidence above. Do not add outside facts.")
        else:
            user_lines.append("")
            user_lines.append("No external evidence is provided.")
        user_lines.append("")
        user_lines.append("Return JSON only.")

        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n".join(user_lines)},
            ],
            temperature=0.0,
            max_tokens=min(480, max(200, self.config.max_tokens // 2)),
        )
        content = (response.choices[0].message.content or "").strip()
        data = _safe_json_load(content)
        if not isinstance(data, dict):
            return self._mock_answer(qa=qa, evidence_items=evidence_items)

        available_ids = {item.evidence_id for item in evidence_items}
        citations = []
        for value in data.get("citations", []):
            citation = str(value).strip()
            if citation and citation in available_ids and citation not in citations:
                citations.append(citation)
        answer = str(data.get("answer", "")).strip()
        abstained = bool(data.get("abstain", False))
        confidence = _clamp_prob(data.get("confidence", 0.0))
        reason = str(data.get("reason", "")).strip()
        if abstained:
            answer = ""
            citations = []
        return QAResponse(
            answer=answer,
            abstained=abstained,
            confidence=confidence,
            citations=citations,
            reason=reason,
        )

    def _api_verify_claim(
        self,
        *,
        claim: ClaimSample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
    ) -> ClaimResponse:
        if evidence_items:
            system_prompt = (
                "You are a claim verification model. "
                "Judge whether the claim is supported, refuted, or insufficiently supported by the provided evidence. "
                "Use only the evidence unless explicitly allowed otherwise. "
                "Never use outside world knowledge to refute a claim. "
                "If the evidence is about a different subject or a different relation, return insufficient. "
                "Only output refuted when the evidence explicitly gives a conflicting value for the same subject and relation, "
                "or directly states the negation of the claim. "
                "Missing evidence, indirect evidence, or neighboring facts should be labeled insufficient. "
                "Return JSON only with keys: label, confidence, citations, reason. "
                "label must be one of supported, refuted, insufficient. "
                "confidence must be in [0,1]. citations must contain evidence ids."
            )
        else:
            system_prompt = (
                "You are a claim verification model. "
                "Judge whether the claim is supported, refuted, or insufficient based on your own knowledge. "
                "If you are unsure, return insufficient. "
                "Return JSON only with keys: label, confidence, citations, reason. "
                "label must be one of supported, refuted, insufficient. citations must be an empty list."
            )

        user_lines = [f"Claim: {claim.claim}"]
        if evidence_items:
            user_lines.append("")
            user_lines.append("Evidence:")
            for item in evidence_items:
                user_lines.append(
                    f"- id={item.evidence_id} | type={item.source_type} | score={item.score:.4f} | content={item.content}"
                )
            if allow_external_knowledge:
                user_lines.append("")
                user_lines.append("You may use external knowledge only to disambiguate wording, not to override the evidence.")
            else:
                user_lines.append("")
                user_lines.append(
                    "Use only the evidence above. "
                    "If the evidence does not explicitly ground the same subject and relation, answer insufficient."
                )
        else:
            user_lines.append("")
            user_lines.append("No external evidence is provided.")
        user_lines.append("")
        user_lines.append("Return JSON only.")

        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n".join(user_lines)},
            ],
            temperature=0.0,
            max_tokens=min(420, max(180, self.config.max_tokens // 2)),
        )
        content = (response.choices[0].message.content or "").strip()
        data = _safe_json_load(content)
        if not isinstance(data, dict):
            return self._mock_verify_claim(claim=claim, evidence_items=evidence_items)
        available_ids = {item.evidence_id for item in evidence_items}
        citations = []
        for value in data.get("citations", []):
            citation = str(value).strip()
            if citation and citation in available_ids and citation not in citations:
                citations.append(citation)
        label = normalize_claim_label(data.get("label", "insufficient"))
        confidence = _clamp_prob(data.get("confidence", 0.0))
        reason = str(data.get("reason", "")).strip()
        return ClaimResponse(
            label=label,
            confidence=confidence,
            citations=citations,
            reason=reason,
        )

    def _mock_answer(self, *, qa: QASample, evidence_items: list[EvidenceItem]) -> QAResponse:
        if not evidence_items:
            return QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="mock_no_evidence")
        top = evidence_items[0]
        if top.source_type == "triple":
            answer = str(top.metadata.get("object", "")).strip()
            if not answer:
                return QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="mock_empty_triple")
            return QAResponse(
                answer=answer,
                abstained=False,
                confidence=_clamp_prob(top.score),
                citations=[top.evidence_id],
                reason="mock_top_triple",
            )
        return QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="mock_text_abstain")

    def _mock_verify_claim(self, *, claim: ClaimSample, evidence_items: list[EvidenceItem]) -> ClaimResponse:
        if not evidence_items:
            return ClaimResponse(label="insufficient", confidence=0.0, citations=[], reason="mock_no_evidence")
        for item in evidence_items:
            if item.source_type == "triple":
                subject = str(item.metadata.get("subject", ""))
                relation = str(item.metadata.get("relation", ""))
                obj = str(item.metadata.get("object", ""))
                if _token_f1(claim.subject, subject) >= 0.8 and _token_f1(claim.relation, relation) >= 0.6:
                    if answer_match_f1(claim.object, obj) >= 0.85:
                        return ClaimResponse(
                            label="supported",
                            confidence=_clamp_prob(item.score),
                            citations=[item.evidence_id],
                            reason="mock_supporting_triple",
                        )
                    return ClaimResponse(
                        label="refuted",
                        confidence=_clamp_prob(item.score),
                        citations=[item.evidence_id],
                        reason="mock_conflicting_triple",
                    )
        top = evidence_items[0]
        if _content_supports_answer(claim.object, top.content) and _token_f1(claim.subject, top.content) >= 0.5:
            return ClaimResponse(
                label="supported",
                confidence=_clamp_prob(top.score),
                citations=[top.evidence_id],
                reason="mock_supporting_text",
            )
        return ClaimResponse(
            label="insufficient",
            confidence=0.0,
            citations=[],
            reason="mock_insufficient",
        )

    def _cache_path(
        self,
        *,
        qa: QASample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
    ) -> Path:
        payload = [
            self.config.model,
            "qa_answer_v1",
            qa.qa_id,
            qa.question,
            str(allow_external_knowledge),
            *[
                f"{item.evidence_id}\t{item.source_type}\t{item.score:.6f}\t{item.content}"
                for item in evidence_items
            ],
        ]
        return self.cache_dir / f"{stable_cache_key(*payload)}.json"

    def _load_cache(
        self,
        *,
        qa: QASample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
    ) -> QAResponse | None:
        if not self.cache_enabled:
            return None
        path = self._cache_path(
            qa=qa,
            evidence_items=evidence_items,
            allow_external_knowledge=allow_external_knowledge,
        )
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        return QAResponse(
            answer=str(raw.get("answer", "")).strip(),
            abstained=bool(raw.get("abstained", False)),
            confidence=_clamp_prob(raw.get("confidence", 0.0)),
            citations=[str(item) for item in raw.get("citations", []) if str(item).strip()],
            reason=str(raw.get("reason", "")).strip(),
        )

    def _save_cache(
        self,
        *,
        qa: QASample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
        response: QAResponse,
    ) -> None:
        if not self.cache_enabled:
            return
        path = self._cache_path(
            qa=qa,
            evidence_items=evidence_items,
            allow_external_knowledge=allow_external_knowledge,
        )
        try:
            path.write_text(json.dumps(response.to_dict(), ensure_ascii=False), encoding="utf-8")
        except Exception:
            return

    def _claim_cache_path(
        self,
        *,
        claim: ClaimSample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
    ) -> Path:
        payload = [
            self.config.model,
            "claim_verify_v2",
            claim.claim_id,
            claim.claim,
            str(allow_external_knowledge),
            *[
                f"{item.evidence_id}\t{item.source_type}\t{item.score:.6f}\t{item.content}"
                for item in evidence_items
            ],
        ]
        return self.cache_dir / f"{stable_cache_key(*payload)}.json"

    def _load_claim_cache(
        self,
        *,
        claim: ClaimSample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
    ) -> ClaimResponse | None:
        if not self.cache_enabled:
            return None
        path = self._claim_cache_path(
            claim=claim,
            evidence_items=evidence_items,
            allow_external_knowledge=allow_external_knowledge,
        )
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        return ClaimResponse(
            label=normalize_claim_label(raw.get("label", "insufficient")),
            confidence=_clamp_prob(raw.get("confidence", 0.0)),
            citations=[str(item) for item in raw.get("citations", []) if str(item).strip()],
            reason=str(raw.get("reason", "")).strip(),
        )

    def _save_claim_cache(
        self,
        *,
        claim: ClaimSample,
        evidence_items: list[EvidenceItem],
        allow_external_knowledge: bool,
        response: ClaimResponse,
    ) -> None:
        if not self.cache_enabled:
            return
        path = self._claim_cache_path(
            claim=claim,
            evidence_items=evidence_items,
            allow_external_knowledge=allow_external_knowledge,
        )
        try:
            path.write_text(json.dumps(response.to_dict(), ensure_ascii=False), encoding="utf-8")
        except Exception:
            return


def run_qa_experiment(
    *,
    samples: list[DataSample],
    sample_outputs: list[dict[str, Any]],
    benchmark: list[QASample],
    llm_config: LLMConfig,
    answer_mode: str,
    systems: list[str],
    retrieval_top_k: int,
    theta_low: float,
    theta_high: float,
    ece_bins: int = 10,
) -> dict[str, Any]:
    text_corpus = build_text_corpus(samples)
    kg_records = build_kg_records(sample_outputs)
    answerer = QAAnswerer(llm_config, mode=answer_mode)
    rows = []

    for qa in benchmark:
        for system in systems:
            row = _run_single_system(
                qa=qa,
                system=system,
                text_corpus=text_corpus,
                kg_records=kg_records,
                answerer=answerer,
                retrieval_top_k=retrieval_top_k,
                theta_low=theta_low,
                theta_high=theta_high,
            )
            rows.append(row)

    metrics_by_system: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["system"]].append(row)
    for system, items in grouped.items():
        metrics_by_system[system] = evaluate_system_rows(items, bins=ece_bins)

    return {
        "benchmark_size": len(benchmark),
        "systems": systems,
        "metrics_by_system": metrics_by_system,
        "details": rows,
    }


def run_claim_verification_experiment(
    *,
    samples: list[DataSample],
    sample_outputs: list[dict[str, Any]],
    benchmark: list[ClaimSample],
    llm_config: LLMConfig,
    answer_mode: str,
    systems: list[str],
    retrieval_top_k: int,
    theta_low: float,
    theta_high: float,
    ece_bins: int = 10,
) -> dict[str, Any]:
    text_corpus = build_text_corpus(samples)
    kg_records = build_kg_records(sample_outputs)
    answerer = QAAnswerer(llm_config, mode=answer_mode)
    rows = []

    for claim in benchmark:
        for system in systems:
            row = _run_single_claim_system(
                claim=claim,
                system=system,
                text_corpus=text_corpus,
                kg_records=kg_records,
                answerer=answerer,
                retrieval_top_k=retrieval_top_k,
                theta_low=theta_low,
                theta_high=theta_high,
            )
            rows.append(row)

    metrics_by_system: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["system"]].append(row)
    for system, items in grouped.items():
        metrics_by_system[system] = evaluate_claim_rows(items, bins=ece_bins)

    return {
        "benchmark_size": len(benchmark),
        "systems": systems,
        "metrics_by_system": metrics_by_system,
        "details": rows,
    }


def evaluate_system_rows(rows: list[dict[str, Any]], *, bins: int = 10) -> dict[str, Any]:
    total = len(rows)
    answered_rows = [row for row in rows if not row.get("abstained", False)]
    answered = len(answered_rows)
    correct_total = sum(1 for row in rows if row.get("correct", False))
    correct_answered = sum(1 for row in answered_rows if row.get("correct", False))
    answer_f1 = sum(float(row.get("answer_f1", 0.0)) for row in rows) / total if total else 0.0
    answer_f1_answered = (
        sum(float(row.get("answer_f1", 0.0)) for row in answered_rows) / answered
        if answered
        else 0.0
    )

    hallucinations = sum(1 for row in answered_rows if row.get("hallucinated", False))
    unsupported_errors = sum(1 for row in answered_rows if row.get("unsupported_error", False))
    supported_errors = sum(1 for row in answered_rows if row.get("supported_but_wrong", False))
    traceable = sum(1 for row in answered_rows if row.get("citation_present", False))
    supported_traceable = sum(1 for row in answered_rows if row.get("answer_supported", False))
    gold_support_hits = sum(1 for row in answered_rows if row.get("gold_support_hit", False))
    citation_precision = (
        sum(float(row.get("citation_precision", 0.0)) for row in answered_rows) / answered
        if answered
        else 0.0
    )

    conf_scores = [float(row.get("confidence", 0.0)) for row in answered_rows]
    conf_labels = [1 if row.get("correct", False) else 0 for row in answered_rows]
    ece = _ece(conf_scores, conf_labels, bins=max(1, bins)) if conf_scores else 0.0
    brier = _brier(conf_scores, conf_labels) if conf_scores else 0.0

    return {
        "questions": total,
        "answered": answered,
        "coverage": answered / total if total else 0.0,
        "overall_accuracy": correct_total / total if total else 0.0,
        "answered_accuracy": correct_answered / answered if answered else 0.0,
        "answer_f1": answer_f1,
        "answered_answer_f1": answer_f1_answered,
        "hallucination_rate": hallucinations / answered if answered else 0.0,
        "unsupported_error_rate": unsupported_errors / answered if answered else 0.0,
        "supported_but_wrong_rate": supported_errors / answered if answered else 0.0,
        "traceability_rate": traceable / answered if answered else 0.0,
        "supported_traceability_rate": supported_traceable / answered if answered else 0.0,
        "gold_support_hit_rate": gold_support_hits / answered if answered else 0.0,
        "citation_precision": citation_precision,
        "ece_answered": ece,
        "brier_answered": brier,
    }


def evaluate_claim_rows(rows: list[dict[str, Any]], *, bins: int = 10) -> dict[str, Any]:
    total = len(rows)
    labels = ["supported", "refuted", "insufficient"]
    correct_total = sum(1 for row in rows if row.get("correct", False))
    pred_non_insufficient = [row for row in rows if row.get("prediction") in {"supported", "refuted"}]
    supported_traceable = sum(1 for row in pred_non_insufficient if row.get("prediction_supported", False))
    citation_precision = (
        sum(float(row.get("citation_precision", 0.0)) for row in pred_non_insufficient) / len(pred_non_insufficient)
        if pred_non_insufficient
        else 0.0
    )
    hallucinations = sum(1 for row in pred_non_insufficient if not row.get("prediction_supported", False))

    conf_scores = [float(row.get("confidence", 0.0)) for row in rows]
    conf_labels = [1 if row.get("correct", False) else 0 for row in rows]
    ece = _ece(conf_scores, conf_labels, bins=max(1, bins)) if conf_scores else 0.0
    brier = _brier(conf_scores, conf_labels) if conf_scores else 0.0

    by_label = {}
    macro_f1 = 0.0
    for label in labels:
        tp = sum(1 for row in rows if row.get("gold_label") == label and row.get("prediction") == label)
        fp = sum(1 for row in rows if row.get("gold_label") != label and row.get("prediction") == label)
        fn = sum(1 for row in rows if row.get("gold_label") == label and row.get("prediction") != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        by_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for row in rows if row.get("gold_label") == label),
        }
        macro_f1 += f1
    macro_f1 /= len(labels)

    return {
        "claims": total,
        "overall_accuracy": correct_total / total if total else 0.0,
        "macro_f1": macro_f1,
        "hallucination_rate": hallucinations / len(pred_non_insufficient) if pred_non_insufficient else 0.0,
        "prediction_traceability_rate": supported_traceable / len(pred_non_insufficient) if pred_non_insufficient else 0.0,
        "citation_precision": citation_precision,
        "ece": ece,
        "brier": brier,
        "by_label": by_label,
    }


def load_sample_outputs_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    file_path = Path(path)
    for line in file_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def save_json(path: str | Path, payload: Any) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def render_question(subject: str, relation: str) -> str:
    relation_norm = normalize_relation(relation)
    if relation_norm in QUESTION_TEMPLATES:
        return QUESTION_TEMPLATES[relation_norm].format(subject=subject)
    phrase = verbalize_relation(relation_norm)
    if relation_norm in PERSON_RELATION_HINTS:
        return f"Who is the {phrase} of {subject}?"
    if relation_norm in PLACE_RELATION_HINTS:
        return f"What is the {phrase} of {subject}?"
    if relation_norm in TIME_RELATION_HINTS:
        return f"What is the {phrase} of {subject}?"
    if phrase.startswith("number of "):
        return f"What is the {phrase} for {subject}?"
    return f"What is the {phrase} of {subject}?"


def render_claim(subject: str, relation: str, obj: str) -> str:
    return f"({subject}; {verbalize_relation(relation)}; {obj})"


def verbalize_relation(relation: str) -> str:
    rel = normalize_relation(relation)
    if not rel:
        return ""
    phrase = rel.replace("/", " or ").replace("_", " ")
    phrase = re.sub(r"\s+", " ", phrase).strip()
    phrase = phrase.replace("icao location identifier", "ICAO location identifier")
    phrase = phrase.replace("isbn number", "ISBN number")
    phrase = phrase.replace("operating organisation", "operating organisation")
    phrase = phrase.replace("office worked at worked as", "office worked at or worked as")
    return phrase


def split_text_chunks(text: str) -> list[str]:
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    out = [part.strip() for part in parts if part.strip()]
    return out or [cleaned]


def _normalized_token_text(value: str) -> str:
    return " ".join(_tokenize(value))


def _subject_match_score(query_subject: str, candidate_subject: str) -> float:
    query_surface = _normalized_token_text(query_subject)
    candidate_surface = _normalized_token_text(candidate_subject)
    if not query_surface or not candidate_surface:
        return 0.0
    if query_surface == candidate_surface:
        return 1.0
    query_tokens = set(query_surface.split())
    candidate_tokens = set(candidate_surface.split())
    base = _token_f1(query_surface, candidate_surface)
    if query_surface in candidate_surface or candidate_surface in query_surface:
        overlap = len(query_tokens & candidate_tokens)
        if overlap > 0:
            overlap_ratio = overlap / max(1, min(len(query_tokens), len(candidate_tokens)))
            return max(base, min(1.0, 0.82 + 0.18 * overlap_ratio))
    return base


def _canonical_relation_token(token: str) -> str:
    token = RELATION_TOKEN_ALIASES.get(token, token)
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        if stem.endswith("at"):
            return stem + "e"
        return stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        if stem.endswith("at"):
            return stem + "e"
        return stem
    if token.endswith("es") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def _relation_tokens(value: str) -> set[str]:
    relation_norm = normalize_relation(value)
    tokens = {
        _canonical_relation_token(token)
        for token in _tokenize(verbalize_relation(relation_norm))
        if token not in RELATION_STOP_TOKENS
    }
    tokens.update({_canonical_relation_token(token) for token in RELATION_QUERY_EXPANSIONS.get(relation_norm, set())})
    return {token for token in tokens if token}


def _relation_match_score(query_relation: str, candidate_relation: str) -> float:
    query_tokens = _relation_tokens(query_relation)
    candidate_tokens = _relation_tokens(candidate_relation)
    if not query_tokens or not candidate_tokens:
        return _token_f1(query_relation, candidate_relation)
    overlap_tokens = query_tokens & candidate_tokens
    overlap = len(overlap_tokens)
    if overlap <= 0:
        return 0.0
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(query_tokens)
    score = 2 * precision * recall / (precision + recall)
    if overlap_tokens == {"name"} and query_tokens != candidate_tokens:
        score *= 0.2
    if ("name" in query_tokens) ^ ("name" in candidate_tokens):
        score *= 0.45
    if ("number" in query_tokens) ^ ("number" in candidate_tokens):
        score *= 0.5
    query_ordinals = query_tokens & ORDINAL_TOKENS
    candidate_ordinals = candidate_tokens & ORDINAL_TOKENS
    if (query_ordinals or candidate_ordinals) and query_ordinals != candidate_ordinals:
        score *= 0.35
    if "surface" in query_tokens and "surface" not in candidate_tokens:
        score *= 0.6
    return max(0.0, min(1.0, score))


def _relation_context_score(query_relation: str, candidate_relation: str, candidate_subject: str) -> float:
    direct = _relation_match_score(query_relation, candidate_relation)
    relation_norm = normalize_relation(candidate_relation)
    subject_hint = _relation_match_score(query_relation, candidate_subject)
    if relation_norm in GENERIC_RELATION_VALUES or direct < 0.25:
        if relation_norm in GENERIC_RELATION_VALUES:
            return subject_hint
        return max(direct, 0.9 * subject_hint)
    return direct


def _clean_kg_object_text(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    timezone_display = _timezone_display_value(text)
    if timezone_display is not None:
        return timezone_display
    lowered = text.lower()
    for prefix in GENERIC_OBJECT_WRAPPER_PREFIXES:
        if lowered.startswith(prefix):
            candidate = text[len(prefix):].strip()
            if candidate:
                return candidate
    return text


def _has_local_kg_relation_signal(claim: ClaimSample, records: list[KGRecord]) -> bool:
    for record in records:
        if record.sample_id != claim.sample_id:
            continue
        entity_match = max(
            _subject_match_score(claim.subject, record.subject),
            _subject_match_score(claim.subject, record.object),
        )
        if entity_match < 0.8:
            continue
        relation_signal = max(
            _relation_match_score(claim.relation, record.relation),
            _relation_match_score(claim.relation, record.subject),
            _relation_match_score(claim.relation, record.object),
        )
        if relation_signal >= 0.45:
            return True
    return False


def _trusted_record_score(
    *,
    record: KGRecord,
    subject_score: float,
    relation_score: float,
    theta_high: float,
) -> tuple[float, str] | None:
    if record.decision == "accept" and record.state == "HIGH_CONFIDENCE":
        return record.calibrated_confidence, "accept_high"
    if (
        record.decision == "correct"
        and record.calibrated_confidence >= max(theta_high, 0.6)
        and record.semantic_refute_score < 0.25
        and record.contradiction_score < 0.25
        and subject_score >= 0.85
        and relation_score >= 0.55
    ):
        return min(0.9, record.calibrated_confidence * 0.95), "correct_fallback"
    return None


def _structured_kg_answer(qa: QASample, evidence_items: list[EvidenceItem]) -> QAResponse | None:
    triple_items = [item for item in evidence_items if item.source_type == "triple"]
    if not triple_items:
        return None
    top = triple_items[0]
    subject_score = float(
        top.metadata.get("subject_score", _subject_match_score(qa.subject, str(top.metadata.get("subject", ""))))
    )
    relation_score = float(
        top.metadata.get(
            "relation_score",
            _relation_context_score(
                qa.relation,
                str(top.metadata.get("relation", "")),
                str(top.metadata.get("subject", "")),
            ),
        )
    )
    answer = _clean_kg_object_text(str(top.metadata.get("object", "")).strip())
    if not answer:
        return QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="kg_empty_object")
    if subject_score < 0.8 or relation_score < 0.45:
        return QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="kg_weak_match")

    top_ranking = float(top.metadata.get("ranking_score", top.score))
    conflicting = 0
    for item in triple_items[1:]:
        item_subject = float(
            item.metadata.get("subject_score", _subject_match_score(qa.subject, str(item.metadata.get("subject", ""))))
        )
        item_relation = float(
            item.metadata.get(
                "relation_score",
                _relation_context_score(
                    qa.relation,
                    str(item.metadata.get("relation", "")),
                    str(item.metadata.get("subject", "")),
                ),
            )
        )
        if item_subject < 0.8 or item_relation < 0.55:
            continue
        item_answer = _clean_kg_object_text(str(item.metadata.get("object", "")).strip())
        if not item_answer or answer_match_f1(answer, item_answer) >= 0.85:
            continue
        item_ranking = float(item.metadata.get("ranking_score", item.score))
        if item_ranking >= top_ranking - 0.04:
            conflicting += 1
    if conflicting > 0 and relation_score < 0.8:
        return QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="kg_ambiguous_evidence")

    confidence = _clamp_prob(0.55 * float(top.score) + 0.25 * relation_score + 0.2 * subject_score)
    return QAResponse(
        answer=answer,
        abstained=False,
        confidence=confidence,
        citations=[top.evidence_id],
        reason="kg_structured_lookup",
    )


def _structured_kg_claim_decision(claim: ClaimSample, evidence_items: list[EvidenceItem]) -> ClaimResponse | None:
    triple_items = [item for item in evidence_items if item.source_type == "triple"]
    if not triple_items:
        return None
    supporting: list[tuple[float, EvidenceItem]] = []
    refuting: list[tuple[float, EvidenceItem]] = []
    for item in triple_items:
        subject_score = float(
            item.metadata.get("subject_score", _subject_match_score(claim.subject, str(item.metadata.get("subject", ""))))
        )
        relation_score = float(
            item.metadata.get(
                "relation_score",
                _relation_context_score(
                    claim.relation,
                    str(item.metadata.get("relation", "")),
                    str(item.metadata.get("subject", "")),
                ),
            )
        )
        if subject_score < 0.8 or relation_score < 0.45:
            continue
        obj = _clean_kg_object_text(str(item.metadata.get("object", "")).strip())
        if not obj:
            continue
        ranking_score = float(item.metadata.get("ranking_score", item.score))
        match_score = answer_match_f1(claim.object, obj)
        if match_score >= 0.85:
            supporting.append((ranking_score, item))
        elif match_score < 0.5:
            refuting.append((ranking_score, item))
    if supporting:
        _, item = max(supporting, key=lambda row: row[0])
        confidence = _clamp_prob(0.6 * float(item.score) + 0.25 * float(item.metadata.get("relation_score", 0.0)) + 0.15)
        return ClaimResponse(
            label="supported",
            confidence=confidence,
            citations=[item.evidence_id],
            reason="kg_structured_support",
        )
    if refuting:
        _, item = max(refuting, key=lambda row: row[0])
        confidence = _clamp_prob(0.6 * float(item.score) + 0.25 * float(item.metadata.get("relation_score", 0.0)) + 0.1)
        return ClaimResponse(
            label="refuted",
            confidence=confidence,
            citations=[item.evidence_id],
            reason="kg_structured_refute",
        )
    return ClaimResponse(label="insufficient", confidence=0.0, citations=[], reason="kg_structured_insufficient")


def _merge_citations(*citation_groups: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in citation_groups:
        for citation in group:
            key = str(citation).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append(key)
    return merged


def _merge_evidence_items(*groups: list[EvidenceItem]) -> list[EvidenceItem]:
    merged: list[EvidenceItem] = []
    seen: set[str] = set()
    for group in groups:
        for item in group:
            if item.evidence_id in seen:
                continue
            seen.add(item.evidence_id)
            merged.append(item)
    return merged


def _run_rag_kg_constrained_qa(
    *,
    qa: QASample,
    kg_variant: str,
    text_corpus: list[EvidenceItem],
    kg_records: list[KGRecord],
    answerer: QAAnswerer,
    retrieval_top_k: int,
    theta_low: float,
    theta_high: float,
) -> tuple[QAResponse, list[EvidenceItem], float | None]:
    text_evidence = retrieve_text_evidence(qa, text_corpus, top_k=retrieval_top_k)
    text_response = answerer.answer(qa, text_evidence, allow_external_knowledge=False)

    kg_evidence = retrieve_kg_evidence(
        qa,
        kg_records,
        variant=kg_variant,
        top_k=max(3, retrieval_top_k),
        theta_low=theta_low,
        theta_high=theta_high,
    )
    if not kg_evidence:
        return text_response, text_evidence, None

    top_conf = _clamp_prob(kg_evidence[0].score)
    if top_conf < theta_low:
        return text_response, _merge_evidence_items(kg_evidence, text_evidence), None

    combined_evidence = _merge_evidence_items(kg_evidence, text_evidence)
    kg_response = _structured_kg_answer(qa, kg_evidence)
    if kg_response is None or kg_response.abstained or not str(kg_response.answer or "").strip():
        return text_response, combined_evidence, None

    text_answer = str(text_response.answer or "").strip()
    if text_answer and answer_match_f1(text_answer, kg_response.answer) >= 0.8:
        return (
            QAResponse(
                answer=text_response.answer,
                abstained=bool(text_response.abstained),
                confidence=max(text_response.confidence, kg_response.confidence, top_conf),
                citations=_merge_citations(text_response.citations, kg_response.citations),
                reason=f"{kg_variant}_rag_match",
            ),
            combined_evidence,
            top_conf,
        )

    hybrid_response = answerer.answer(qa, combined_evidence, allow_external_knowledge=False)
    hybrid_answer = str(hybrid_response.answer or "").strip()
    if hybrid_answer and answer_match_f1(hybrid_answer, kg_response.answer) >= 0.8:
        return (
            QAResponse(
                answer=hybrid_response.answer,
                abstained=bool(hybrid_response.abstained),
                confidence=max(hybrid_response.confidence, kg_response.confidence, top_conf),
                citations=_merge_citations(hybrid_response.citations, kg_response.citations),
                reason=f"{kg_variant}_rag_joint_match",
            ),
            combined_evidence,
            top_conf,
        )

    if not text_answer and not bool(text_response.abstained):
        text_response = QAResponse(
            answer="",
            abstained=True,
            confidence=_clamp_prob(text_response.confidence),
            citations=list(text_response.citations),
            reason=text_response.reason or "text_rag_empty_answer",
        )

    if text_response.abstained and not text_answer:
        return (
            QAResponse(
                answer=kg_response.answer,
                abstained=False,
                confidence=max(kg_response.confidence, top_conf),
                citations=_merge_citations(kg_response.citations, text_response.citations),
                reason=f"{kg_variant}_rag_fallback_kg",
            ),
            combined_evidence,
            top_conf,
        )

    return (
        QAResponse(
            answer="",
            abstained=True,
            confidence=0.0,
            citations=list(kg_response.citations),
            reason=f"{kg_variant}_rag_constraint_conflict",
        ),
        combined_evidence,
        top_conf,
    )


def _run_rag_kg_constrained_claim(
    *,
    claim: ClaimSample,
    kg_variant: str,
    text_corpus: list[EvidenceItem],
    kg_records: list[KGRecord],
    answerer: QAAnswerer,
    retrieval_top_k: int,
    theta_low: float,
    theta_high: float,
) -> tuple[ClaimResponse, list[EvidenceItem], float | None]:
    text_evidence = retrieve_text_evidence_for_claim(claim, text_corpus, top_k=retrieval_top_k)
    text_response = answerer.verify_claim(claim, text_evidence, allow_external_knowledge=False)

    kg_evidence = retrieve_kg_evidence_for_claim(
        claim,
        kg_records,
        variant=kg_variant,
        top_k=max(3, retrieval_top_k),
        theta_low=theta_low,
        theta_high=theta_high,
    )
    if not kg_evidence:
        return text_response, text_evidence, None

    top_conf = _clamp_prob(kg_evidence[0].score)
    if top_conf < theta_low:
        return text_response, _merge_evidence_items(kg_evidence, text_evidence), None

    combined_evidence = _merge_evidence_items(kg_evidence, text_evidence)
    kg_response = _structured_kg_claim_decision(claim, kg_evidence)
    kg_label = normalize_claim_label(kg_response.label if kg_response is not None else "insufficient")
    text_label = normalize_claim_label(text_response.label)
    local_kg_signal = _has_local_kg_relation_signal(claim, kg_records)

    if kg_label == "insufficient":
        return text_response, combined_evidence, None

    if text_label == "insufficient" and not local_kg_signal:
        return text_response, combined_evidence, None

    if text_label == kg_label:
        return (
            ClaimResponse(
                label=kg_label,
                confidence=max(text_response.confidence, kg_response.confidence if kg_response else 0.0, top_conf),
                citations=_merge_citations(text_response.citations, kg_response.citations if kg_response else []),
                reason=f"{kg_variant}_rag_match",
            ),
            combined_evidence,
            top_conf,
        )

    hybrid_response = answerer.verify_claim(claim, combined_evidence, allow_external_knowledge=False)
    hybrid_label = normalize_claim_label(hybrid_response.label)
    if hybrid_label == kg_label:
        return (
            ClaimResponse(
                label=kg_label,
                confidence=max(hybrid_response.confidence, kg_response.confidence if kg_response else 0.0, top_conf),
                citations=_merge_citations(hybrid_response.citations, kg_response.citations if kg_response else []),
                reason=f"{kg_variant}_rag_joint_match",
            ),
            combined_evidence,
            top_conf,
        )

    if text_label == "insufficient" and kg_response is not None:
        return (
            ClaimResponse(
                label=kg_label,
                confidence=max(kg_response.confidence, top_conf),
                citations=_merge_citations(kg_response.citations, text_response.citations),
                reason=f"{kg_variant}_rag_fallback_kg",
            ),
            combined_evidence,
            top_conf,
        )

    return (
        ClaimResponse(
            label="insufficient",
            confidence=0.0,
            citations=list(kg_response.citations if kg_response else []),
            reason=f"{kg_variant}_rag_constraint_conflict",
        ),
        combined_evidence,
        top_conf,
    )


def _run_single_system(
    *,
    qa: QASample,
    system: str,
    text_corpus: list[EvidenceItem],
    kg_records: list[KGRecord],
    answerer: QAAnswerer,
    retrieval_top_k: int,
    theta_low: float,
    theta_high: float,
) -> dict[str, Any]:
    evidence_items: list[EvidenceItem] = []
    response: QAResponse
    confidence_override: float | None = None

    if system == "vanilla":
        response = answerer.answer(qa, [], allow_external_knowledge=True)
    elif system == "text_rag":
        evidence_items = retrieve_text_evidence(qa, text_corpus, top_k=retrieval_top_k)
        response = answerer.answer(qa, evidence_items, allow_external_knowledge=False)
    elif system in {"rag_kg_raw", "rag_kg_verified", "rag_kg_trusted"}:
        response, evidence_items, confidence_override = _run_rag_kg_constrained_qa(
            qa=qa,
            kg_variant=system.replace("rag_", "", 1),
            text_corpus=text_corpus,
            kg_records=kg_records,
            answerer=answerer,
            retrieval_top_k=retrieval_top_k,
            theta_low=theta_low,
            theta_high=theta_high,
        )
    elif system in {"kg_raw", "kg_verified", "kg_trusted"}:
        evidence_items = retrieve_kg_evidence(
            qa,
            kg_records,
            variant=system,
            top_k=max(3, retrieval_top_k),
            theta_low=theta_low,
            theta_high=theta_high,
        )
        if not evidence_items:
            response = QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="no_kg_evidence")
        else:
            top_conf = _clamp_prob(evidence_items[0].score)
            if top_conf < theta_low:
                response = QAResponse(answer="", abstained=True, confidence=0.0, citations=[], reason="low_kg_confidence")
            else:
                response = _structured_kg_answer(qa, evidence_items) or answerer.answer(
                    qa,
                    evidence_items,
                    allow_external_knowledge=False,
                )
                if answerer.mode == "mock" or response.reason.startswith("kg_structured_"):
                    response.confidence = max(response.confidence, top_conf)
                confidence_override = top_conf
    else:
        raise ValueError(f"Unsupported QA system: {system}")

    evidence_by_id = {item.evidence_id: item for item in evidence_items}
    answer_text = str(response.answer or "").strip()
    answer_f1 = answer_match_f1(answer_text, qa.answer) if answer_text else 0.0
    correct = bool(answer_text) and (
        _normalize_answer_surface(answer_text) == _normalize_answer_surface(qa.answer) or answer_f1 >= 0.8
    )
    citation_present = bool(response.citations)
    answer_supported, citation_precision = assess_answer_support(
        qa=qa,
        answer=answer_text,
        citations=response.citations,
        evidence_by_id=evidence_by_id,
    )
    gold_support_hit = assess_gold_support_hit(
        qa=qa,
        citations=response.citations,
        evidence_by_id=evidence_by_id,
    )
    abstained = bool(response.abstained or not answer_text)
    if abstained:
        answer_text = ""
        citation_present = False
        answer_supported = False
        citation_precision = 0.0
        gold_support_hit = False
    confidence = _clamp_prob(confidence_override if confidence_override is not None else response.confidence)
    hallucinated = (not abstained) and (not answer_supported)
    unsupported_error = (not abstained) and (not correct) and (not answer_supported)
    supported_but_wrong = (not abstained) and (not correct) and answer_supported
    return {
        "qa_id": qa.qa_id,
        "sample_id": qa.sample_id,
        "system": system,
        "question": qa.question,
        "gold_answer": qa.answer,
        "supporting_triple": list(qa.supporting_triple),
        "answer": answer_text,
        "abstained": abstained,
        "confidence": confidence,
        "citations": list(response.citations if not abstained else []),
        "citation_present": citation_present,
        "answer_f1": answer_f1,
        "correct": correct,
        "answer_supported": answer_supported,
        "gold_support_hit": gold_support_hit,
        "citation_precision": citation_precision,
        "hallucinated": hallucinated,
        "unsupported_error": unsupported_error,
        "supported_but_wrong": supported_but_wrong,
        "reason": response.reason,
        "retrieved_evidence": [item.to_dict() for item in evidence_items],
    }


def _run_single_claim_system(
    *,
    claim: ClaimSample,
    system: str,
    text_corpus: list[EvidenceItem],
    kg_records: list[KGRecord],
    answerer: QAAnswerer,
    retrieval_top_k: int,
    theta_low: float,
    theta_high: float,
) -> dict[str, Any]:
    evidence_items: list[EvidenceItem] = []
    confidence_override: float | None = None

    if system == "vanilla":
        response = answerer.verify_claim(claim, [], allow_external_knowledge=True)
    elif system == "text_rag":
        evidence_items = retrieve_text_evidence_for_claim(claim, text_corpus, top_k=retrieval_top_k)
        response = answerer.verify_claim(claim, evidence_items, allow_external_knowledge=False)
    elif system in {"rag_kg_raw", "rag_kg_verified", "rag_kg_trusted"}:
        response, evidence_items, confidence_override = _run_rag_kg_constrained_claim(
            claim=claim,
            kg_variant=system.replace("rag_", "", 1),
            text_corpus=text_corpus,
            kg_records=kg_records,
            answerer=answerer,
            retrieval_top_k=retrieval_top_k,
            theta_low=theta_low,
            theta_high=theta_high,
        )
    elif system in {"kg_raw", "kg_verified", "kg_trusted"}:
        evidence_items = retrieve_kg_evidence_for_claim(
            claim,
            kg_records,
            variant=system,
            top_k=max(3, retrieval_top_k),
            theta_low=theta_low,
            theta_high=theta_high,
        )
        if not evidence_items:
            response = ClaimResponse(label="insufficient", confidence=0.0, citations=[], reason="no_kg_evidence")
        else:
            top_conf = _clamp_prob(evidence_items[0].score)
            if top_conf < theta_low:
                response = ClaimResponse(label="insufficient", confidence=0.0, citations=[], reason="low_kg_confidence")
            else:
                response = _structured_kg_claim_decision(claim, evidence_items) or answerer.verify_claim(
                    claim,
                    evidence_items,
                    allow_external_knowledge=False,
                )
                if answerer.mode == "mock" or response.reason.startswith("kg_structured_"):
                    response.confidence = max(response.confidence, top_conf)
                confidence_override = top_conf
    else:
        raise ValueError(f"Unsupported QA system: {system}")

    evidence_by_id = {item.evidence_id: item for item in evidence_items}
    prediction = normalize_claim_label(response.label)
    correct = prediction == claim.label
    prediction_supported, citation_precision = assess_claim_prediction_support(
        claim=claim,
        prediction=prediction,
        citations=response.citations,
        evidence_by_id=evidence_by_id,
    )
    confidence = _clamp_prob(confidence_override if confidence_override is not None else response.confidence)
    return {
        "claim_id": claim.claim_id,
        "sample_id": claim.sample_id,
        "system": system,
        "claim": claim.claim,
        "gold_label": claim.label,
        "prediction": prediction,
        "correct": correct,
        "confidence": confidence,
        "citations": list(response.citations),
        "prediction_supported": prediction_supported,
        "citation_precision": citation_precision,
        "reason": response.reason,
        "retrieved_evidence": [item.to_dict() for item in evidence_items],
    }


def retrieve_text_evidence(qa: QASample, text_corpus: list[EvidenceItem], *, top_k: int) -> list[EvidenceItem]:
    scored = []
    for item in text_corpus:
        subject_score = _token_f1(qa.subject, item.content)
        relation_score = _token_f1(qa.relation_text, item.content)
        question_score = _token_f1(qa.question, item.content)
        score = 0.5 * subject_score + 0.15 * relation_score + 0.35 * question_score
        if score <= 0.0:
            continue
        scored.append(
            EvidenceItem(
                evidence_id=item.evidence_id,
                source_type=item.source_type,
                content=item.content,
                score=score,
                metadata=dict(item.metadata),
            )
        )
    scored.sort(key=lambda row: row.score, reverse=True)
    return scored[: max(1, top_k)]


def retrieve_text_evidence_for_claim(
    claim: ClaimSample,
    text_corpus: list[EvidenceItem],
    *,
    top_k: int,
) -> list[EvidenceItem]:
    scored = []
    for item in text_corpus:
        subject_score = _token_f1(claim.subject, item.content)
        relation_score = _token_f1(verbalize_relation(claim.relation), item.content)
        object_score = _token_f1(claim.object, item.content)
        claim_score = _token_f1(claim.claim, item.content)
        score = 0.35 * subject_score + 0.2 * relation_score + 0.15 * object_score + 0.3 * claim_score
        if score <= 0.0:
            continue
        scored.append(
            EvidenceItem(
                evidence_id=item.evidence_id,
                source_type=item.source_type,
                content=item.content,
                score=score,
                metadata=dict(item.metadata),
            )
        )
    scored.sort(key=lambda row: row.score, reverse=True)
    return scored[: max(1, top_k)]


def retrieve_kg_evidence(
    qa: QASample,
    records: list[KGRecord],
    *,
    variant: str,
    top_k: int,
    theta_low: float,
    theta_high: float,
) -> list[EvidenceItem]:
    rows = []
    for record in records:
        subject_score = _subject_match_score(qa.subject, record.subject)
        relation_score = _relation_context_score(qa.relation, record.relation, record.subject)
        question_score = _token_f1(qa.question, f"{record.subject} {verbalize_relation(record.relation)} {record.object}")
        if subject_score <= 0.0 or relation_score < 0.15:
            continue
        if variant == "kg_trusted":
            trusted_score = _trusted_record_score(
                record=record,
                subject_score=subject_score,
                relation_score=relation_score,
                theta_high=theta_high,
            )
            if trusted_score is None:
                continue
            base_score, trusted_tier = trusted_score
        elif variant == "kg_verified":
            if record.contradiction_score >= 0.8 or record.semantic_refute_score >= 0.85:
                continue
            base_score = record.raw_score
            trusted_tier = "verified"
        elif variant == "kg_raw":
            base_score = record.extraction_confidence
            trusted_tier = "raw"
        else:
            raise ValueError(f"Unsupported KG variant: {variant}")
        relevance = 0.35 * subject_score + 0.5 * relation_score + 0.15 * question_score
        ranking_score = relevance * (0.7 + 0.3 * base_score)
        if variant == "kg_raw" and base_score < 0.05 and relevance < 0.45:
            continue
        if variant == "kg_verified" and base_score < min(theta_low, 0.2) and relevance < 0.45:
            continue
        if variant == "kg_trusted" and base_score < min(theta_high, 0.35) and relevance < 0.45:
            continue
        rows.append(
            EvidenceItem(
                evidence_id=record.evidence_id,
                source_type="triple",
                content=record.triple_text(),
                score=base_score,
                metadata={
                    "sample_id": record.sample_id,
                    "subject": record.subject,
                    "relation": record.relation,
                    "object": record.object,
                    "decision": record.decision,
                    "state": record.state,
                    "trusted_tier": trusted_tier,
                    "subject_score": subject_score,
                    "relation_score": relation_score,
                    "question_score": question_score,
                    "ranking_score": ranking_score,
                    "theta_low": theta_low,
                    "theta_high": theta_high,
                },
            )
        )
    rows.sort(key=lambda item: float(item.metadata.get("ranking_score", item.score)), reverse=True)
    return rows[: max(1, top_k)]


def retrieve_kg_evidence_for_claim(
    claim: ClaimSample,
    records: list[KGRecord],
    *,
    variant: str,
    top_k: int,
    theta_low: float,
    theta_high: float,
) -> list[EvidenceItem]:
    rows = []
    for record in records:
        subject_score = _subject_match_score(claim.subject, record.subject)
        relation_score = _relation_context_score(claim.relation, record.relation, record.subject)
        if subject_score <= 0.0 or relation_score < 0.15:
            continue
        object_score = answer_match_f1(claim.object, record.object)
        if variant == "kg_trusted":
            trusted_score = _trusted_record_score(
                record=record,
                subject_score=subject_score,
                relation_score=relation_score,
                theta_high=theta_high,
            )
            if trusted_score is None:
                continue
            base_score, trusted_tier = trusted_score
        elif variant == "kg_verified":
            if record.contradiction_score >= 0.8 or record.semantic_refute_score >= 0.85:
                continue
            base_score = record.raw_score
            trusted_tier = "verified"
        elif variant == "kg_raw":
            base_score = record.extraction_confidence
            trusted_tier = "raw"
        else:
            raise ValueError(f"Unsupported KG variant: {variant}")
        ranking_score = 0.45 * subject_score + 0.35 * relation_score + 0.2 * object_score
        ranking_score *= 0.7 + 0.3 * base_score
        if variant == "kg_raw" and base_score < 0.05 and subject_score + relation_score < 1.2:
            continue
        if variant == "kg_verified" and base_score < min(theta_low, 0.2) and subject_score + relation_score < 1.2:
            continue
        if variant == "kg_trusted" and base_score < min(theta_high, 0.35) and subject_score + relation_score < 1.2:
            continue
        rows.append(
            EvidenceItem(
                evidence_id=record.evidence_id,
                source_type="triple",
                content=record.triple_text(),
                score=base_score,
                metadata={
                    "sample_id": record.sample_id,
                    "subject": record.subject,
                    "relation": record.relation,
                    "object": record.object,
                    "decision": record.decision,
                    "state": record.state,
                    "trusted_tier": trusted_tier,
                    "subject_score": subject_score,
                    "relation_score": relation_score,
                    "object_score": object_score,
                    "ranking_score": ranking_score,
                },
            )
        )
    rows.sort(key=lambda item: float(item.metadata.get("ranking_score", item.score)), reverse=True)
    return rows[: max(1, top_k)]


def assess_answer_support(
    *,
    qa: QASample,
    answer: str,
    citations: list[str],
    evidence_by_id: dict[str, EvidenceItem],
) -> tuple[bool, float]:
    if not answer or not citations:
        return False, 0.0
    supported = 0
    total = 0
    for citation in citations:
        item = evidence_by_id.get(citation)
        if item is None:
            continue
        total += 1
        if item.source_type == "triple":
            subject_score = _subject_match_score(qa.subject, str(item.metadata.get("subject", "")))
            relation_score = _relation_context_score(
                qa.relation,
                str(item.metadata.get("relation", "")),
                str(item.metadata.get("subject", "")),
            )
            answer_score = answer_match_f1(answer, str(item.metadata.get("object", "")))
            content_subject = _token_f1(qa.subject, item.content)
            content_relation = _relation_match_score(qa.relation, str(item.metadata.get("relation", "")))
            content_answer = _content_supports_answer(answer, item.content)
            if subject_score >= 0.8 and relation_score >= 0.6 and answer_score >= 0.85:
                supported += 1
            elif content_subject >= 0.5 and content_relation >= 0.2 and content_answer:
                supported += 1
        elif item.source_type == "text":
            subject_score = _token_f1(qa.subject, item.content)
            relation_score = _token_f1(qa.relation_text, item.content)
            if subject_score >= 0.5 and relation_score >= 0.2 and _content_supports_answer(answer, item.content):
                supported += 1
    if total <= 0:
        return False, 0.0
    precision = supported / total
    return supported > 0, precision


def assess_gold_support_hit(
    *,
    qa: QASample,
    citations: list[str],
    evidence_by_id: dict[str, EvidenceItem],
) -> bool:
    gold_subject, gold_relation, gold_answer = qa.supporting_triple
    for citation in citations:
        item = evidence_by_id.get(citation)
        if item is None:
            continue
        if item.source_type == "triple":
            subject_score = _subject_match_score(gold_subject, str(item.metadata.get("subject", "")))
            relation_score = _relation_context_score(
                gold_relation,
                str(item.metadata.get("relation", "")),
                str(item.metadata.get("subject", "")),
            )
            answer_score = answer_match_f1(gold_answer, str(item.metadata.get("object", "")))
            content_subject = _token_f1(gold_subject, item.content)
            content_relation = _relation_match_score(gold_relation, str(item.metadata.get("relation", "")))
            if subject_score >= 0.8 and relation_score >= 0.6 and answer_score >= 0.85:
                return True
            if content_subject >= 0.5 and content_relation >= 0.2 and _content_supports_answer(gold_answer, item.content):
                return True
        elif item.source_type == "text":
            subject_score = _token_f1(gold_subject, item.content)
            relation_score = _token_f1(verbalize_relation(gold_relation), item.content)
            if subject_score >= 0.5 and relation_score >= 0.2 and _content_supports_answer(gold_answer, item.content):
                return True
    return False


def assess_claim_prediction_support(
    *,
    claim: ClaimSample,
    prediction: str,
    citations: list[str],
    evidence_by_id: dict[str, EvidenceItem],
) -> tuple[bool, float]:
    prediction = normalize_claim_label(prediction)
    if prediction == "insufficient":
        return (len(citations) == 0), 1.0 if not citations else 0.0
    if not citations:
        return False, 0.0

    supported = 0
    total = 0
    witness = claim.witness_triple
    for citation in citations:
        item = evidence_by_id.get(citation)
        if item is None:
            continue
        total += 1
        if item.source_type == "triple":
            subject = str(item.metadata.get("subject", ""))
            relation = str(item.metadata.get("relation", ""))
            obj = str(item.metadata.get("object", ""))
            subject_score = _subject_match_score(claim.subject, subject)
            relation_score = _relation_context_score(claim.relation, relation, subject)
            if subject_score < 0.8 or relation_score < 0.6:
                continue
            if prediction == "supported":
                if answer_match_f1(claim.object, obj) >= 0.85 or _content_supports_answer(claim.object, item.content):
                    supported += 1
            elif prediction == "refuted":
                if witness is not None and answer_match_f1(witness[2], obj) >= 0.85:
                    supported += 1
                elif answer_match_f1(claim.object, obj) < 0.5:
                    supported += 1
        elif item.source_type == "text":
            subject_score = _token_f1(claim.subject, item.content)
            relation_score = _token_f1(verbalize_relation(claim.relation), item.content)
            if subject_score < 0.5 or relation_score < 0.2:
                continue
            if prediction == "supported" and _content_supports_answer(claim.object, item.content):
                supported += 1
            elif prediction == "refuted" and witness is not None and _content_supports_answer(witness[2], item.content):
                supported += 1
    if total <= 0:
        return False, 0.0
    precision = supported / total
    return supported > 0, precision


def _normalize_answer_surface(value: str) -> str:
    text = normalize_text(value).replace("_", " ")
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    timezone_display = _timezone_display_value(text)
    if timezone_display is not None:
        return normalize_text(timezone_display)
    return text


def _trim_generic_answer_tokens(tokens: list[str]) -> list[str]:
    out = list(tokens)
    while len(out) > 1 and out[0] in GENERIC_ANSWER_PREFIX_TOKENS:
        out = out[1:]
    while len(out) > 1 and out[-1] in GENERIC_ANSWER_SUFFIX_TOKENS:
        out = out[:-1]
    return out


def _extract_single_numeric_value(value: str) -> float | None:
    text = _normalize_answer_surface(value).replace(",", "")
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if len(numbers) != 1:
        return None
    residue = re.sub(r"\d+(?:\.\d+)?", " ", text)
    residue_tokens = set(_tokenize(residue))
    if residue_tokens and not residue_tokens.issubset(NUMERIC_CONTEXT_TOKENS):
        return None
    try:
        return float(numbers[0])
    except Exception:
        return None


def _format_numeric_value(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _answer_variants(value: str) -> set[str]:
    surface = _normalize_answer_surface(value)
    if not surface:
        return set()
    variants = {surface}
    timezone_code = _timezone_code(value)
    if timezone_code is not None:
        variants.add(timezone_code)
    tokens = _tokenize(surface)
    if tokens:
        variants.add(" ".join(tokens))
        trimmed = _trim_generic_answer_tokens(tokens)
        if trimmed:
            variants.add(" ".join(trimmed))
    numeric_value = _extract_single_numeric_value(surface)
    if numeric_value is not None:
        variants.add(f"num:{_format_numeric_value(numeric_value)}")
    return {variant for variant in variants if variant}


def _strip_timezone_wrappers(value: str) -> str:
    text = normalize_text(value).replace("_", " ")
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    changed = True
    while changed and text:
        changed = False
        lowered = text.lower()
        for prefix in TIMEZONE_PREFIXES:
            if lowered.startswith(prefix):
                text = text[len(prefix):].strip()
                changed = True
                break
    lowered = text.lower()
    if lowered.endswith(" time zone"):
        if lowered.startswith("utc"):
            text = text[: -len(" time zone")].strip()
        else:
            text = text[: -len(" zone")].strip()
        lowered = text.lower()
    elif lowered.endswith(" timezone"):
        if lowered.startswith("utc"):
            text = text[: -len(" timezone")].strip()
        else:
            text = text[: -len("zone")].strip()
    return text


def _timezone_code(value: str) -> str | None:
    text = _strip_timezone_wrappers(value)
    if not text:
        return None
    lowered = text.lower()
    utc_match = re.search(r"utc\s*([+-])?\s*(\d{1,2})(?:\s*:\s*|\s+)?(\d{2})?", lowered)
    if utc_match:
        sign = utc_match.group(1) or "+"
        hour = int(utc_match.group(2))
        minute = int(utc_match.group(3) or "0")
        return f"tz:utc{sign}{hour:02d}:{minute:02d}"
    named_match = re.fullmatch(r"([a-z][a-z -]*time)", lowered)
    if named_match:
        return f"tz:{named_match.group(1).strip()}"
    return None


def _timezone_display_value(value: str) -> str | None:
    code = _timezone_code(value)
    if code is None:
        return None
    payload = code[3:]
    if payload.startswith("utc"):
        return payload.upper()
    words = [part.capitalize() for part in payload.split()]
    return " ".join(words)


def answer_match_f1(prediction: str, target: str) -> float:
    pred_variants = _answer_variants(prediction)
    target_variants = _answer_variants(target)
    if not pred_variants or not target_variants:
        return 0.0
    if pred_variants & target_variants:
        return 1.0
    best = 0.0
    for pred_variant in pred_variants:
        for target_variant in target_variants:
            if pred_variant.startswith("num:") and target_variant.startswith("num:"):
                if pred_variant == target_variant:
                    return 1.0
                continue
            best = max(best, _token_f1(pred_variant, target_variant))
    return best


def _sample_relation_diverse(items: list[QASample], *, max_questions: int, seed: int) -> list[QASample]:
    by_relation: dict[str, list[QASample]] = defaultdict(list)
    for item in items:
        by_relation[item.relation].append(item)
    rng = random.Random(seed)
    for rows in by_relation.values():
        rng.shuffle(rows)
    ordered_relations = sorted(by_relation.keys())
    queues = {relation: deque(rows) for relation, rows in by_relation.items()}
    selected: list[QASample] = []
    while len(selected) < max_questions:
        progressed = False
        for relation in ordered_relations:
            queue = queues[relation]
            if not queue:
                continue
            selected.append(queue.popleft())
            progressed = True
            if len(selected) >= max_questions:
                break
        if not progressed:
            break
    return selected


def _sample_claim_diverse(items: list[ClaimSample], *, max_claims: int, seed: int) -> list[ClaimSample]:
    by_bucket: dict[tuple[str, str], list[ClaimSample]] = defaultdict(list)
    for item in items:
        by_bucket[(item.label, item.relation)].append(item)

    rng = random.Random(seed)
    for rows in by_bucket.values():
        rng.shuffle(rows)

    labels = ["supported", "refuted", "insufficient"]
    queues = {key: deque(rows) for key, rows in by_bucket.items()}
    relations_by_label: dict[str, deque[tuple[str, str]]] = {}
    for label in labels:
        relation_keys = [key for key in sorted(by_bucket.keys()) if key[0] == label]
        rng.shuffle(relation_keys)
        relations_by_label[label] = deque(relation_keys)

    selected: list[ClaimSample] = []
    while len(selected) < max_claims:
        progressed = False
        for label in labels:
            relation_keys = relations_by_label[label]
            if not relation_keys:
                continue

            rounds = len(relation_keys)
            for _ in range(rounds):
                key = relation_keys[0]
                queue = queues[key]
                relation_keys.rotate(-1)
                if not queue:
                    continue
                selected.append(queue.popleft())
                progressed = True
                if len(selected) >= max_claims:
                    break
                break
            if len(selected) >= max_claims:
                break
        if not progressed:
            break
    return selected


def _is_complex_answer(value: str, *, max_answer_tokens: int) -> bool:
    text = normalize_text(value).replace("_", " ")
    tokens = _tokenize(text)
    if len(tokens) > max_answer_tokens:
        return True
    if "," in text or ";" in text:
        return True
    if " and " in text and len(tokens) > 4:
        return True
    if "|" in text:
        return True
    return False


def _tokenize(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_text(value))


def _token_f1(a: str, b: str) -> float:
    tok_a = set(_tokenize(a))
    tok_b = set(_tokenize(b))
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


def _content_supports_answer(answer: str, content: str) -> bool:
    answer_tokens = set(_tokenize(_normalize_answer_surface(answer)))
    content_tokens = set(_tokenize(content))
    if answer_tokens and answer_tokens.issubset(content_tokens):
        return True
    return answer_match_f1(answer, content) >= 0.4


def normalize_claim_label(value: Any) -> str:
    label = normalize_text(value).replace("-", "_").replace(" ", "_")
    if label in {"support", "supported", "entails", "true"}:
        return "supported"
    if label in {"refute", "refuted", "contradicted", "false"}:
        return "refuted"
    return "insufficient"


def _safe_json_load(content: str) -> Any:
    if not content:
        return None
    try:
        return json.loads(content)
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", content)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            return None
    direct = re.search(r"\{[\s\S]*\}", content)
    if direct:
        try:
            return json.loads(direct.group(0))
        except Exception:
            return None
    return None


def _ece(scores: list[float], labels: list[int], *, bins: int) -> float:
    total = len(scores)
    if total <= 0:
        return 0.0
    error = 0.0
    for bucket in range(bins):
        lower = bucket / bins
        upper = (bucket + 1) / bins
        idx = [
            i for i, score in enumerate(scores)
            if (lower <= score < upper) or (bucket == bins - 1 and score == 1.0)
        ]
        if not idx:
            continue
        avg_conf = sum(scores[i] for i in idx) / len(idx)
        avg_acc = sum(labels[i] for i in idx) / len(idx)
        error += (len(idx) / total) * abs(avg_acc - avg_conf)
    return error


def _brier(scores: list[float], labels: list[int]) -> float:
    if not scores:
        return 0.0
    return sum((score - label) ** 2 for score, label in zip(scores, labels)) / len(scores)


def _clamp_prob(value: Any) -> float:
    try:
        score = float(value)
    except Exception:
        score = 0.0
    if math.isnan(score) or math.isinf(score):
        return 0.0
    return max(0.0, min(1.0, score))
