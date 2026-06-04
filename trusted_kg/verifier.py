from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import LLMConfig, get_logger, stable_cache_key
from .types import TripleCandidate, normalize_relation, normalize_text

logger = get_logger("LLMVerifier")

REVIEW_RELATION_PREFIX_TOKENS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
}


class LLMConsistencyVerifier:
    """
    Sentence-level verifier.
    One API call evaluates all candidate triples for a sentence, so LLM serves
    as a verifier instead of the main extractor.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.mode = str(config.mode or "mock").strip().lower()
        self.enabled = bool(getattr(config, "llm_verifier_enabled", True))
        self.client = None
        self.cache_enabled = bool(getattr(config, "cache_enabled", True))
        self.cache_dir = Path(getattr(config, "cache_dir", "results/llm_cache")) / "verifier"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.enabled and self.mode == "api" and config.api_key:
            self.client = self._build_client(config)
            if self.client is None:
                self.mode = "mock"
        else:
            self.mode = "mock"

    @staticmethod
    def _build_client(config: LLMConfig):
        try:
            from openai import OpenAI
        except Exception:
            logger.warning("openai package unavailable, fallback to mock verifier.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("OpenAI verifier init failed (%s), fallback to mock mode.", exc)
            return None

    def verify(
        self,
        *,
        text: str,
        candidates: list[TripleCandidate],
    ) -> dict[tuple[str, str, str], tuple[float, float]]:
        if not candidates:
            return {}
        if not self.enabled:
            return {cand.key(): (0.0, 0.0) for cand in candidates}
        if self.mode == "api" and self.client is not None:
            cached = self._load_cache(text=text, candidates=candidates)
            if cached is not None:
                return cached
            try:
                verified = self._api_verify(text=text, candidates=candidates)
                self._save_cache(text=text, candidates=candidates, data=verified)
                return verified
            except Exception as exc:
                logger.warning("LLM verifier failed (%s), fallback to heuristic verifier.", exc)
        return self._mock_verify(text=text, candidates=candidates)

    def _api_verify(
        self,
        *,
        text: str,
        candidates: list[TripleCandidate],
    ) -> dict[tuple[str, str, str], tuple[float, float]]:
        system_prompt = (
            "You are an Open IE verification model. "
            "Given one sentence and a list of candidate triples, judge whether each triple is directly supported, "
            "refuted, or unsupported by the sentence. Be strict about relation direction and argument boundaries. "
            "Return JSON array only. Each item must be: "
            "{\"id\": int, \"support\": float, \"refute\": float}. "
            "support and refute must both be in [0,1]."
        )
        user_lines = [f"Sentence: {text}", "", "Candidate triples:"]
        for idx, cand in enumerate(candidates, start=1):
            user_lines.append(
                f"{idx}. ({cand.subject}; {cand.relation.replace('_', ' ')}; {cand.object})"
            )
        user_lines.append("")
        user_lines.append("Return JSON array only.")
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n".join(user_lines)},
            ],
            temperature=0.0,
            max_tokens=min(1400, max(256, self.config.max_tokens)),
        )
        content = (response.choices[0].message.content or "").strip()
        data = _safe_json_load(content)
        if not isinstance(data, list):
            return self._mock_verify(text=text, candidates=candidates)

        out: dict[tuple[str, str, str], tuple[float, float]] = {}
        for row in data:
            if not isinstance(row, dict):
                continue
            try:
                idx = int(row.get("id", 0)) - 1
            except Exception:
                continue
            if idx < 0 or idx >= len(candidates):
                continue
            support = _clamp_prob(row.get("support", 0.0))
            refute = _clamp_prob(row.get("refute", 0.0))
            out[candidates[idx].key()] = (support, refute)
        if not out:
            return self._mock_verify(text=text, candidates=candidates)
        return out

    def _mock_verify(
        self,
        *,
        text: str,
        candidates: list[TripleCandidate],
    ) -> dict[tuple[str, str, str], tuple[float, float]]:
        text_norm = normalize_text(text)
        out: dict[tuple[str, str, str], tuple[float, float]] = {}
        for cand in candidates:
            subject_norm = normalize_text(cand.subject)
            object_norm = normalize_text(cand.object)
            relation_tokens = [tok for tok in normalize_relation(cand.relation).replace("_", " ").split() if tok]

            support = 0.0
            if subject_norm and subject_norm in text_norm:
                support += 0.32
            if object_norm and object_norm in text_norm:
                support += 0.32
            if relation_tokens and any(tok in text_norm for tok in relation_tokens):
                support += 0.22
            if cand.metadata.get("tuple_style"):
                support += 0.06
            support = min(1.0, support)

            refute = 0.0
            if subject_norm and subject_norm not in text_norm:
                refute += 0.32
            if object_norm and object_norm not in text_norm:
                refute += 0.32
            if any(tok in {"not", "never", "no", "without"} for tok in text_norm.split()):
                refute += 0.18
            refute = min(1.0, refute)
            out[cand.key()] = (support, refute)
        return out

    def _cache_path(self, *, text: str, candidates: list[TripleCandidate]) -> Path:
        payload = [
            self.config.model,
            "verifier_v1",
            text,
            *[
                f"{cand.subject}\t{cand.relation}\t{cand.object}"
                for cand in candidates
            ],
        ]
        key = stable_cache_key(*payload)
        return self.cache_dir / f"{key}.json"

    def _load_cache(
        self,
        *,
        text: str,
        candidates: list[TripleCandidate],
    ) -> dict[tuple[str, str, str], tuple[float, float]] | None:
        if not self.cache_enabled:
            return None
        path = self._cache_path(text=text, candidates=candidates)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, list):
            return None
        out: dict[tuple[str, str, str], tuple[float, float]] = {}
        for row in raw:
            if not isinstance(row, dict):
                continue
            key = (
                normalize_text(row.get("subject", "")),
                normalize_relation(row.get("relation", "")),
                normalize_text(row.get("object", "")),
            )
            out[key] = (_clamp_prob(row.get("support", 0.0)), _clamp_prob(row.get("refute", 0.0)))
        return out if out else None

    def _save_cache(
        self,
        *,
        text: str,
        candidates: list[TripleCandidate],
        data: dict[tuple[str, str, str], tuple[float, float]],
    ) -> None:
        if not self.cache_enabled:
            return
        path = self._cache_path(text=text, candidates=candidates)
        rows = []
        for cand in candidates:
            support, refute = data.get(cand.key(), (0.0, 0.0))
            rows.append(
                {
                    "subject": cand.subject,
                    "relation": cand.relation,
                    "object": cand.object,
                    "support": support,
                    "refute": refute,
                }
            )
        try:
            path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return


class CorrectDecisionReviewer:
    """
    Second-pass reviewer for provisional `correct` candidates.
    API reviews can also return a normalized triple for boundary/relation cleanup.
    It is API-only by design; non-API runs keep the original `correct` label.
    """

    ALLOWED_DECISIONS = {"accept", "correct", "abstain", "reject"}

    def __init__(self, config: LLMConfig):
        self.config = config
        self.mode = str(config.mode or "mock").strip().lower()
        self.enabled = bool(getattr(config, "correct_review_enabled", True))
        self.client = None
        self.cache_enabled = bool(getattr(config, "cache_enabled", True))
        self.batch_size = max(1, int(getattr(config, "correct_review_batch_size", 12)))
        self.cache_dir = Path(getattr(config, "cache_dir", "results/llm_cache")) / "correct_review"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.enabled and self.mode == "api" and config.api_key:
            self.client = LLMConsistencyVerifier._build_client(config)
            if self.client is None:
                self.mode = "mock"
        else:
            self.mode = "mock"

    def review(
        self,
        *,
        text: str,
        candidates: list[TripleCandidate],
    ) -> dict[tuple[str, str, str], dict[str, Any]]:
        if not candidates:
            return {}

        api_active = self.enabled and self.mode == "api" and self.client is not None

        out: dict[tuple[str, str, str], dict[str, Any]] = {}
        pending: list[TripleCandidate] = []
        for candidate in candidates:
            cached = self._load_candidate_cache(text=text, candidate=candidate)
            if cached is not None:
                out[candidate.key()] = cached
            else:
                pending.append(candidate)

        if pending and api_active:
            for start in range(0, len(pending), self.batch_size):
                batch = pending[start : start + self.batch_size]
                reviewed: dict[tuple[str, str, str], dict[str, Any]] = {}
                try:
                    reviewed = self._api_review(text=text, candidates=batch)
                except Exception as exc:
                    logger.warning("Correct reviewer failed (%s), fallback to keep-correct.", exc)
                for candidate in batch:
                    row = reviewed.get(candidate.key()) or self._passthrough_review(reason="api_fallback", applied=False)
                    if bool(row.get("applied", False)):
                        self._save_candidate_cache(text=text, candidate=candidate, data=row)
                    out[candidate.key()] = row

        for candidate in pending:
            out.setdefault(candidate.key(), self._passthrough_review(reason="review_skipped", applied=False))
        return out

    def _api_review(
        self,
        *,
        text: str,
        candidates: list[TripleCandidate],
    ) -> dict[tuple[str, str, str], dict[str, Any]]:
        system_prompt = (
            "You are a second-pass Open IE fact reviewer. "
            "Each candidate triple was placed in a provisional correction bucket by a first-pass pipeline. "
            "Your job is to normalize the triple when the sentence supports the core fact: trim overly broad "
            "argument boundaries, resolve only explicit local mentions, and convert the relation to a concise "
            "snake_case KG predicate. Do not add information that is not in the sentence. "
            "For every triple, choose exactly one final action: "
            "accept, correct, abstain, or reject. "
            "accept means the normalized triple is directly supported by the sentence and is clean enough for KG write-back. "
            "correct means the core fact is probably present, but you cannot produce a clean supported triple. "
            "abstain means the sentence does not provide enough unambiguous evidence to promote it. "
            "reject means the triple is unsupported, contradicted, reversed, or materially wrong. "
            "Be conservative: only choose accept when the triple itself is directly supported. "
            "Return JSON array only. Each item must be "
            "{\"id\": int, \"decision\": str, \"subject\": str, \"relation\": str, \"object\": str, "
            "\"confidence\": float, \"reason\": str}. "
            "For accept/correct, subject/relation/object must contain your best normalized triple. "
            "Use snake_case for relation. For abstain/reject, echo the original triple fields. "
            "decision must be one of accept/correct/abstain/reject and confidence must be in [0,1]."
        )
        user_lines = [f"Sentence: {text}", "", "Candidate triples:"]
        for idx, cand in enumerate(candidates, start=1):
            user_lines.append(f"{idx}. ({cand.subject}; {cand.relation.replace('_', ' ')}; {cand.object})")
        user_lines.append("")
        user_lines.append("Return JSON array only.")
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "\n".join(user_lines)},
            ],
            temperature=0.0,
            max_tokens=min(1400, max(256, self.config.max_tokens)),
        )
        content = (response.choices[0].message.content or "").strip()
        data = _safe_json_load(content)
        if not isinstance(data, list):
            return {}

        out: dict[tuple[str, str, str], dict[str, Any]] = {}
        for row in data:
            if not isinstance(row, dict):
                continue
            try:
                idx = int(row.get("id", 0)) - 1
            except Exception:
                continue
            if idx < 0 or idx >= len(candidates):
                continue
            decision = str(row.get("decision", "")).strip().lower()
            if decision not in self.ALLOWED_DECISIONS:
                continue
            review_row = {
                "applied": True,
                "decision": decision,
                "confidence": _clamp_prob(row.get("confidence", 0.0)),
                "reason": str(row.get("reason", "")).strip()[:240],
            }
            normalized = _extract_review_triple(row)
            if normalized:
                review_row.update(normalized)
                review_row["normalized_triple"] = dict(normalized)
            out[candidates[idx].key()] = review_row
        return out

    def _candidate_cache_path(self, *, text: str, candidate: TripleCandidate) -> Path:
        key = stable_cache_key(
            self.config.model,
            "correct_review_v2",
            text,
            candidate.subject,
            candidate.relation,
            candidate.object,
        )
        return self.cache_dir / f"{key}.json"

    def _load_candidate_cache(
        self,
        *,
        text: str,
        candidate: TripleCandidate,
    ) -> dict[str, Any] | None:
        if not self.cache_enabled:
            return None
        path = self._candidate_cache_path(text=text, candidate=candidate)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        decision = str(raw.get("decision", "")).strip().lower()
        if decision not in self.ALLOWED_DECISIONS:
            return None
        row = {
            "applied": bool(raw.get("applied", True)),
            "decision": decision,
            "confidence": _clamp_prob(raw.get("confidence", 0.0)),
            "reason": str(raw.get("reason", "")).strip()[:240],
        }
        normalized = _extract_review_triple(raw)
        if normalized:
            row.update(normalized)
            row["normalized_triple"] = dict(normalized)
        return row

    def _save_candidate_cache(
        self,
        *,
        text: str,
        candidate: TripleCandidate,
        data: dict[str, Any],
    ) -> None:
        if not self.cache_enabled:
            return
        path = self._candidate_cache_path(text=text, candidate=candidate)
        try:
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return

    @staticmethod
    def _passthrough_review(*, reason: str, applied: bool) -> dict[str, Any]:
        return {"applied": applied, "decision": "correct", "confidence": 0.0, "reason": reason}


def _extract_review_triple(row: dict[str, Any]) -> dict[str, str]:
    nested = row.get("normalized_triple")
    source = nested if isinstance(nested, dict) else row
    subject = _clean_review_field(
        source.get("subject", "")
        or source.get("normalized_subject", "")
        or source.get("head", "")
    )
    relation = _clean_review_relation(
        source.get("relation", "")
        or source.get("normalized_relation", "")
        or source.get("predicate", "")
    )
    obj = _clean_review_field(
        source.get("object", "")
        or source.get("normalized_object", "")
        or source.get("tail", "")
    )
    if not subject or not relation or not obj:
        return {}
    return {"subject": subject, "relation": relation, "object": obj}


def _clean_review_field(value: Any, *, limit: int = 180) -> str:
    text = " ".join(str(value or "").strip().split())
    if len(text) > limit:
        text = text[:limit].strip()
    return text


def _clean_review_relation(value: Any) -> str:
    relation = normalize_relation(value)
    parts = [part for part in relation.split("_") if part]
    while len(parts) > 1 and parts[0] in REVIEW_RELATION_PREFIX_TOKENS:
        parts = parts[1:]
    return "_".join(parts)


def _safe_json_load(content: str) -> Any:
    if not content:
        return None
    try:
        return json.loads(content)
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*(\[[\s\S]*\])\s*```", content)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            return None
    direct = re.search(r"\[[\s\S]*\]", content)
    if direct:
        try:
            return json.loads(direct.group(0))
        except Exception:
            return None
    return None


def _clamp_prob(value: Any) -> float:
    try:
        score = float(value)
    except Exception:
        score = 0.0
    return max(0.0, min(1.0, score))
