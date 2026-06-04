from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..config import LLMConfig, get_logger, stable_cache_key
from ..types import TripleCandidate, normalize_relation

logger = get_logger("GroundedLLMExtractor")

ALLOWED_TYPES = {"person", "organization", "location", "work", "event", "date", "number", "unknown"}


class GroundedLLMExtractor:
    """
    Source-grounded auxiliary extractor for KG-oriented datasets.
    It only keeps triples whose head and tail can be aligned back to the sentence.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.enabled = bool(getattr(config, "grounded_llm_enabled", True))
        self.mode = str(config.mode or "mock").strip().lower()
        self.client = None
        self.cache_enabled = bool(getattr(config, "cache_enabled", True))
        self.cache_dir = Path(getattr(config, "cache_dir", "results/llm_cache")) / "grounded_llm_extractor"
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
            logger.warning("openai package unavailable, grounded extractor disabled.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("Grounded extractor client init failed (%s), disabled.", exc)
            return None

    def extract(self, sentences: list[str]) -> list[TripleCandidate]:
        if not self.enabled or self.mode != "api" or self.client is None:
            return []
        out: list[TripleCandidate] = []
        for sentence in sentences:
            out.extend(self._api_extract(sentence))
        return out

    def _api_extract(self, sentence: str) -> list[TripleCandidate]:
        cache_path = self._cache_path(sentence)
        cached = self._load_cache(cache_path)
        if cached is not None:
            return self._rows_to_candidates(cached, sentence)
        prompt = (
            "You are a source-grounded Open IE extractor for KG construction.\n"
            "Extract only atomic factual triples that are explicitly supported by the sentence.\n"
            "Rules:\n"
            "1. Copy subject and object spans verbatim from the sentence.\n"
            "2. Keep the relation short and faithful to the sentence wording.\n"
            "3. Split coordinated facts into separate triples.\n"
            "4. Do not invent entities or normalize pronouns.\n"
            "5. Skip uncertain facts instead of guessing.\n"
            "6. Return JSON array only. Each item must be "
            "{\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float,"
            "\"head_type\":str,\"tail_type\":str}.\n"
            "Allowed entity types: person, organization, location, work, event, date, number, unknown."
        )
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": sentence},
                ],
                temperature=0.0,
                max_tokens=min(1200, max(400, self.config.max_tokens)),
                timeout=90.0,
            )
            content = (response.choices[0].message.content or "").strip()
            data = _safe_json_load(content)
            if not isinstance(data, list):
                self._save_cache(cache_path, [])
                return []
            self._save_cache(cache_path, data)
            return self._rows_to_candidates(data, sentence)
        except Exception as exc:
            logger.warning("Grounded extraction failed (%s), skip sentence.", exc)
            self._save_cache(cache_path, [])
            return []

    def _rows_to_candidates(self, data: list[Any], sentence: str) -> list[TripleCandidate]:
        out: list[TripleCandidate] = []
        seen = set()
        min_conf = max(0.0, min(1.0, float(getattr(self.config, "grounded_llm_min_confidence", 0.55))))
        for row in data:
            if not isinstance(row, dict):
                continue
            subject = str(row.get("subject", "")).strip()
            relation = normalize_relation(row.get("relation", ""))
            obj = str(row.get("object", "")).strip()
            head_match = _find_char_span(sentence, subject)
            tail_match = _find_char_span(sentence, obj)
            if not subject or not relation or not obj or head_match is None or tail_match is None:
                continue
            try:
                conf = float(row.get("confidence", 0.7))
            except Exception:
                conf = 0.7
            conf = max(0.0, min(1.0, conf))
            if conf < min_conf:
                continue
            head_type = _coerce_type(row.get("head_type", "unknown"))
            tail_type = _coerce_type(row.get("tail_type", "unknown"))
            key = (subject.lower(), relation, obj.lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(
                TripleCandidate(
                    subject=subject,
                    relation=relation,
                    object=obj,
                    extraction_confidence=max(0.05, conf * 0.97),
                    extractor="grounded_llm",
                    sentence=sentence,
                    head_span=head_match,
                    tail_span=tail_match,
                    head_type=head_type,
                    tail_type=tail_type,
                    metadata={
                        "source_grounded": True,
                        "head_span": list(head_match),
                        "tail_span": list(tail_match),
                        "head_type": head_type,
                        "tail_type": tail_type,
                    },
                )
            )
        return out

    def _cache_path(self, sentence: str) -> Path:
        key = stable_cache_key(self.config.model, "grounded_llm_extractor_v1", sentence)
        return self.cache_dir / f"{key}.json"

    def _load_cache(self, path: Path) -> list[Any] | None:
        if not self.cache_enabled or not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return raw if isinstance(raw, list) else None

    def _save_cache(self, path: Path, payload: list[Any]) -> None:
        if not self.cache_enabled:
            return
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return


def _coerce_type(value: Any) -> str:
    entity_type = str(value or "unknown").strip().lower()
    return entity_type if entity_type in ALLOWED_TYPES else "unknown"


def _find_char_span(text: str, phrase: str) -> tuple[int, int] | None:
    raw_text = str(text or "")
    raw_phrase = _normalize_phrase(phrase)
    if not raw_text or not raw_phrase:
        return None
    for candidate in _phrase_variants(raw_phrase):
        start = raw_text.lower().find(candidate.lower())
        if start >= 0:
            return (start, start + len(candidate))
    return None


def _phrase_variants(phrase: str) -> list[str]:
    variants: list[str] = []
    seen = set()
    for candidate in (
        phrase,
        phrase.strip(" \"'"),
        phrase.rstrip(".,;:!?"),
        phrase.strip(" \"'").rstrip(".,;:!?"),
    ):
        key = candidate.lower()
        if not candidate or key in seen:
            continue
        seen.add(key)
        variants.append(candidate)
    return variants


def _normalize_phrase(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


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
