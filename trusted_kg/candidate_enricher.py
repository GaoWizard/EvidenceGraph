from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .config import LLMConfig, get_logger, stable_cache_key
from .types import TripleCandidate, normalize_relation, normalize_text

logger = get_logger("CandidateEnricher")

ALLOWED_TYPES = {"person", "organization", "location", "work", "event", "date", "number", "unknown"}


class CandidateEnricher:
    def __init__(self, config: LLMConfig):
        self.config = config
        self.enabled = bool(getattr(config, "entity_enrichment_enabled", True))
        self.mode = str(config.mode or "mock").strip().lower()
        self.client = None
        self.cache_enabled = bool(getattr(config, "cache_enabled", True))
        self.cache_dir = Path(getattr(config, "cache_dir", "results/llm_cache")) / "candidate_enricher"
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
            logger.warning("openai package unavailable, fallback to heuristic enrichment.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("OpenAI entity enricher init failed (%s), fallback to heuristic mode.", exc)
            return None

    def enrich_records(self, records: list[Any]) -> dict[str, int]:
        stats = {
            "enabled": int(self.enabled),
            "sample_count": 0,
            "entity_count": 0,
            "llm_samples": 0,
            "updated_candidates": 0,
        }
        if not self.enabled or not records:
            return stats

        grouped: dict[str, list[Any]] = {}
        for record in records:
            grouped.setdefault(record.sample.sample_id, []).append(record)

        stats["sample_count"] = len(grouped)
        for sample_id, rows in grouped.items():
            sample = rows[0].sample
            mentions = self._collect_mentions([row.candidate for row in rows])
            stats["entity_count"] += len(mentions)
            entity_rows = self._resolve_mentions(sample.text, mentions)
            if self.mode == "api" and self.client is not None:
                stats["llm_samples"] += 1
            for row in rows:
                candidate = row.candidate
                head = entity_rows.get(normalize_text(candidate.subject), self._heuristic_entity(candidate.subject))
                tail = entity_rows.get(normalize_text(candidate.object), self._heuristic_entity(candidate.object))
                candidate.head_span = tuple(head.get("span")) if head.get("span") is not None else None
                candidate.tail_span = tuple(tail.get("span")) if tail.get("span") is not None else None
                candidate.head_type = str(head.get("entity_type", "unknown"))
                candidate.tail_type = str(tail.get("entity_type", "unknown"))
                candidate.entity_id = {
                    "head": str(head.get("entity_id", self._entity_id(candidate.subject, candidate.head_type))),
                    "tail": str(tail.get("entity_id", self._entity_id(candidate.object, candidate.tail_type))),
                }
                candidate.coref_cluster_id = {
                    "head": str(head.get("coref_cluster_id", candidate.entity_id["head"])),
                    "tail": str(tail.get("coref_cluster_id", candidate.entity_id["tail"])),
                }
                if not candidate.canonical_relation and candidate.metadata.get("canonical_relation"):
                    candidate.canonical_relation = normalize_relation(candidate.metadata.get("canonical_relation", ""))
                candidate.metadata["head_span"] = list(candidate.head_span) if candidate.head_span is not None else None
                candidate.metadata["tail_span"] = list(candidate.tail_span) if candidate.tail_span is not None else None
                candidate.metadata["head_type"] = candidate.head_type
                candidate.metadata["tail_type"] = candidate.tail_type
                candidate.metadata["entity_id"] = dict(candidate.entity_id)
                candidate.metadata["coref_cluster_id"] = dict(candidate.coref_cluster_id)
                stats["updated_candidates"] += 1
        return stats

    def _collect_mentions(self, candidates: list[TripleCandidate]) -> list[str]:
        out: list[str] = []
        seen = set()
        for candidate in candidates:
            for value in (candidate.subject, candidate.object):
                key = normalize_text(value)
                if not key or key in seen:
                    continue
                seen.add(key)
                out.append(str(value))
        return out

    def _resolve_mentions(self, text: str, mentions: list[str]) -> dict[str, dict[str, Any]]:
        cached = self._load_cache(text, mentions)
        if cached is not None:
            return cached
        heuristic = {
            normalize_text(mention): self._heuristic_entity(mention, text=text)
            for mention in mentions
        }
        if self.mode != "api" or self.client is None or not mentions:
            self._save_cache(text, mentions, heuristic)
            return heuristic

        prompt = (
            "You enrich entity mentions for KG construction.\n"
            "For each mention, return:\n"
            "- entity_type in [person, organization, location, work, event, date, number, unknown]\n"
            "- canonical_name: the best canonical surface in the text; resolve simple pronouns if obvious\n"
            "- coref_cluster_id: a short snake_case identifier shared by coreferent mentions\n"
            "Return JSON array only. Each item must be "
            "{\"mention\": str, \"entity_type\": str, \"canonical_name\": str, \"coref_cluster_id\": str}."
        )
        user_payload = {"text": text, "mentions": mentions}
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                temperature=0.0,
                max_tokens=min(1200, max(300, self.config.max_tokens)),
            )
            content = (response.choices[0].message.content or "").strip()
            data = _safe_json_load(content)
        except Exception as exc:
            logger.warning("Entity enrichment failed (%s), fallback to heuristics.", exc)
            data = None

        enriched = dict(heuristic)
        if isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                mention_key = normalize_text(row.get("mention", ""))
                if not mention_key or mention_key not in enriched:
                    continue
                entity_type = str(row.get("entity_type", "unknown")).strip().lower()
                if entity_type not in ALLOWED_TYPES:
                    entity_type = "unknown"
                canonical_name = str(row.get("canonical_name", "")).strip() or row.get("mention", "")
                coref_cluster_id = normalize_relation(row.get("coref_cluster_id", "")) or self._entity_id(canonical_name, entity_type)
                span = _find_char_span(text, canonical_name) or enriched[mention_key].get("span")
                enriched[mention_key] = {
                    "entity_type": entity_type,
                    "canonical_name": canonical_name,
                    "entity_id": self._entity_id(canonical_name, entity_type),
                    "coref_cluster_id": coref_cluster_id,
                    "span": span,
                }
        self._save_cache(text, mentions, enriched)
        return enriched

    def _heuristic_entity(self, mention: str, *, text: str = "") -> dict[str, Any]:
        entity_type = self._infer_type(mention)
        canonical_name = str(mention or "").strip()
        return {
            "entity_type": entity_type,
            "canonical_name": canonical_name,
            "entity_id": self._entity_id(canonical_name, entity_type),
            "coref_cluster_id": self._entity_id(canonical_name, entity_type),
            "span": _find_char_span(text, mention) if text else None,
        }

    @staticmethod
    def _entity_id(value: str, entity_type: str) -> str:
        surface = normalize_relation(normalize_text(value).replace(" ", "_"))
        prefix = normalize_relation(entity_type or "unknown")
        return f"{prefix}:{surface}" if surface else f"{prefix}:unknown"

    @staticmethod
    def _infer_type(value: str) -> str:
        text = normalize_text(value)
        if not text:
            return "unknown"
        if re.search(r"\b\d{4}\b", text):
            return "date"
        if re.fullmatch(r"[\d.,%]+", text):
            return "number"
        tokens = set(re.findall(r"[a-z0-9]+", text))
        if any(token in {"inc", "corp", "ltd", "llc", "company", "university", "office"} for token in tokens):
            return "organization"
        if any(token in {"city", "country", "state", "province", "river", "mountain", "airport", "museum"} for token in tokens):
            return "location"
        if any(token in {"novel", "book", "album", "song", "film", "movie"} for token in tokens):
            return "work"
        if len(tokens) >= 2:
            return "person"
        return "unknown"

    def _cache_path(self, text: str, mentions: list[str]) -> Path:
        key = stable_cache_key(
            self.config.model,
            "candidate_enricher_v1",
            text,
            *mentions,
        )
        return self.cache_dir / f"{key}.json"

    def _load_cache(self, text: str, mentions: list[str]) -> dict[str, dict[str, Any]] | None:
        if not self.cache_enabled:
            return None
        path = self._cache_path(text, mentions)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        return raw

    def _save_cache(self, text: str, mentions: list[str], payload: dict[str, dict[str, Any]]) -> None:
        if not self.cache_enabled:
            return
        path = self._cache_path(text, mentions)
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return


def _find_char_span(text: str, phrase: str) -> list[int] | None:
    raw_text = str(text or "")
    raw_phrase = str(phrase or "").strip()
    if not raw_text or not raw_phrase:
        return None
    start = raw_text.lower().find(raw_phrase.lower())
    if start < 0:
        return None
    return [start, start + len(raw_phrase)]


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
