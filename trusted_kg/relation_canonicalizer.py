from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import LLMConfig, get_logger, stable_cache_key
from .types import TripleCandidate, normalize_relation

logger = get_logger("RelationCanonicalizer")

AUXILIARY_TOKENS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
}
FUNCTION_TOKENS = AUXILIARY_TOKENS | {
    "a", "an", "the", "to", "of", "for", "from", "with", "by", "as", "that",
}
GENERIC_RELATIONS = {"is", "are", "was", "were", "be", "has", "have", "had", "do", "does", "did"}


@dataclass
class _RelationGroup:
    key: str
    subject_type: str
    object_type: str
    relations: list[str]
    examples: list[TripleCandidate]


class RelationCanonicalizer:
    """
    EDC-style relation normalization:
    - define a stable canonical label per extracted relation signature
    - preserve the original surface relation for OpenIE evaluation
    - attach canonical_relation only for KG/evidence/reranking use
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.enabled = bool(getattr(config, "relation_canonicalization_enabled", True))
        self.mode = str(config.mode or "mock").strip().lower()
        self.client = None
        self.cache_enabled = bool(getattr(config, "cache_enabled", True))
        self.cache_dir = Path(getattr(config, "cache_dir", "results/llm_cache")) / "relation_canonicalizer"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = max(1, int(getattr(config, "relation_canonicalization_batch_size", 12)))
        self.min_confidence = max(
            0.0,
            min(1.0, float(getattr(config, "relation_canonicalization_min_confidence", 0.55))),
        )
        self.schema_relations: set[str] = set()
        self._refresh_schema_relations()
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
            logger.warning("openai package unavailable, fallback to heuristic canonicalizer.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("OpenAI canonicalizer init failed (%s), fallback to heuristic mode.", exc)
            return None

    def canonicalize_records(self, records: list[Any]) -> dict[str, int]:
        stats = {
            "enabled": int(self.enabled),
            "record_count": len(records),
            "group_count": 0,
            "heuristic_groups": 0,
            "llm_groups": 0,
            "llm_kept": 0,
            "surface_fallback_groups": 0,
            "updated_candidates": 0,
        }
        if not self.enabled or not records:
            return stats
        self._refresh_schema_relations()

        groups = self._build_groups(records)
        stats["group_count"] = len(groups)
        if not groups:
            return stats
        groups_by_key = {group.key: group for group in groups}

        resolved: dict[str, dict[str, Any]] = {}
        pending: list[_RelationGroup] = []
        for group in groups:
            heuristic = self._heuristic_result(group)
            if heuristic is not None:
                resolved[group.key] = heuristic
                stats["heuristic_groups"] += 1
                continue
            cached = self._load_cache(group)
            if cached is not None:
                resolved[group.key] = cached
                continue
            pending.append(group)

        if pending:
            if self.mode == "api" and self.client is not None:
                for start in range(0, len(pending), self.batch_size):
                    batch = pending[start : start + self.batch_size]
                    for item in self._api_batch(batch):
                        resolved[item["key"]] = item
                        self._save_cache(self._group_by_key(batch, item["key"]), item)
                        stats["llm_groups"] += 1
                        if item.get("used_llm_label"):
                            stats["llm_kept"] += 1
            else:
                for group in pending:
                    fallback = self._surface_fallback(group)
                    resolved[group.key] = fallback
                    stats["surface_fallback_groups"] += 1

        updated = 0
        for record in records:
            candidate = record.candidate
            group_key = self._group_key(candidate)
            group = groups_by_key.get(group_key) or self._group_from_candidate(candidate)
            row = resolved.get(group_key) or self._surface_fallback(group)
            locked_relation = self._schema_locked_relation(group)
            if locked_relation:
                canonical_relation = locked_relation
                definition = f"Preserved dataset schema relation {locked_relation}"
                confidence = max(0.99, float(row.get("confidence", 0.0)))
            else:
                canonical_relation = normalize_relation(row.get("canonical_relation", "")) or normalize_relation(candidate.relation)
                definition = str(row.get("definition", "")).strip()
                confidence = float(row.get("confidence", 0.0))
            candidate.canonical_relation = canonical_relation
            candidate.metadata["canonical_relation"] = canonical_relation
            candidate.metadata["canonical_relation_confidence"] = confidence
            candidate.metadata["canonical_relation_definition"] = definition
            candidate.metadata["relation_signature"] = group_key
            candidate.metadata["canonical_relation_locked"] = bool(locked_relation)
            if locked_relation:
                candidate.metadata["evaluation_relation"] = locked_relation
            elif canonical_relation in self.schema_relations:
                candidate.metadata["evaluation_relation"] = canonical_relation
            else:
                candidate.metadata.pop("evaluation_relation", None)
            updated += 1
        stats["updated_candidates"] = updated
        return stats

    def _build_groups(self, records: list[Any]) -> list[_RelationGroup]:
        buckets: dict[str, _RelationGroup] = {}
        for record in records:
            candidate = record.candidate
            key = self._group_key(candidate)
            subject_type = str(candidate.head_type or self._infer_entity_type(candidate.subject))
            object_type = str(candidate.tail_type or self._infer_entity_type(candidate.object))
            group = buckets.get(key)
            if group is None:
                group = _RelationGroup(
                    key=key,
                    subject_type=subject_type,
                    object_type=object_type,
                    relations=[],
                    examples=[],
                )
                buckets[key] = group
            relation = normalize_relation(candidate.relation)
            if relation and relation not in group.relations:
                group.relations.append(relation)
            if len(group.examples) < 3:
                group.examples.append(candidate)
        return list(buckets.values())

    @staticmethod
    def _group_by_key(groups: list[_RelationGroup], key: str) -> _RelationGroup:
        for group in groups:
            if group.key == key:
                return group
        raise KeyError(key)

    def _group_from_candidate(self, candidate: TripleCandidate) -> _RelationGroup:
        return _RelationGroup(
            key=self._group_key(candidate),
            subject_type=str(candidate.head_type or self._infer_entity_type(candidate.subject)),
            object_type=str(candidate.tail_type or self._infer_entity_type(candidate.object)),
            relations=[normalize_relation(candidate.relation)],
            examples=[candidate],
        )

    def _group_key(self, candidate: TripleCandidate) -> str:
        relation = normalize_relation(candidate.relation)
        tokens = [tok for tok in relation.split("_") if tok]
        reduced = [tok for tok in tokens if tok not in FUNCTION_TOKENS]
        if not reduced:
            reduced = tokens
        if not reduced:
            reduced = ["relation"]
        subject_type = str(candidate.head_type or self._infer_entity_type(candidate.subject))
        object_type = str(candidate.tail_type or self._infer_entity_type(candidate.object))
        return "_".join(reduced[:4] + [subject_type, object_type]).strip("_")

    def _heuristic_result(self, group: _RelationGroup) -> dict[str, Any] | None:
        example = group.examples[0]
        relation = normalize_relation(example.relation)
        subject_type = group.subject_type
        object_type = group.object_type
        object_text = str(example.object or "").lower()

        alias = ""
        if "born" in relation:
            alias = "birth_date" if self._looks_like_date(object_text) else "birth_place"
        elif "died" in relation or "death" in relation:
            alias = "death_date" if self._looks_like_date(object_text) else "death_place"
        elif any(token in relation for token in ("authored", "author", "wrote", "written")):
            alias = "author_of"
        elif any(token in relation for token in ("founded", "founder")):
            if subject_type == "organization" and object_type == "person":
                alias = "founded_by"
            else:
                alias = "founder_of"
        elif "capital" in relation:
            alias = "capital_of"
        elif "spouse" in relation or "married" in relation:
            alias = "spouse"
        elif relation in {"located", "located_in"} or relation.endswith("_located_in") or relation.endswith("_in"):
            if object_type == "location":
                alias = "located_in"
        elif "subsidiary" in relation:
            alias = "subsidiary_of"
        elif "part_of" in relation or "member_of" in relation or "belongs_to" in relation:
            alias = "part_of"
        elif "serve" in relation and object_type == "location":
            alias = "city_served"
        elif ("work" in relation or "employ" in relation) and object_type == "organization":
            alias = "works_for"
        elif any(token in relation for token in ("led", "lead", "chief_executive", "ceo")) and subject_type == "person" and object_type == "organization":
            alias = "ceo_of"
        elif any(token in relation for token in ("published", "released")):
            alias = "published"
        elif any(token in relation for token in ("uses", "used", "using")):
            alias = "uses"
        elif any(token in relation for token in ("contains", "include", "includes", "included")):
            alias = "includes"

        if not alias:
            compact = self._compact_relation_label(relation)
            if compact and relation not in GENERIC_RELATIONS and compact not in GENERIC_RELATIONS:
                alias = compact

        if not alias:
            return None
        return {
            "key": group.key,
            "canonical_relation": alias,
            "definition": f"Canonicalized from {relation}",
            "confidence": 0.99,
            "used_llm_label": False,
        }

    def _api_batch(self, groups: list[_RelationGroup]) -> list[dict[str, Any]]:
        system_prompt = (
            "You canonicalize OpenIE relation phrases into compact KG relation labels.\n"
            "Rules:\n"
            "1. Return a concise snake_case canonical_relation for each item.\n"
            "2. Preserve argument direction. Example: (Steve Jobs, founded, Apple) -> founder_of. "
            "(Apple, was founded by, Steve Jobs) -> founded_by.\n"
            "3. Normalize tense, auxiliaries, and passive/active variants.\n"
            "4. Prefer stable KG labels for common factual relations: birth_place, birth_date, death_place, "
            "death_date, author_of, founder_of, founded_by, located_in, capital_of, spouse, part_of, "
            "subsidiary_of, works_for, ceo_of, uses, published, includes.\n"
            "5. If there is no good schema label, return a compact verbal label close to the extraction, such as "
            "served_as, announced_that, returned_to, clashed_with.\n"
            "6. Be conservative. Do not infer a highly specific schema label unless the examples support it.\n"
            "7. Return JSON array only. Each item: "
            "{\"id\": str, \"canonical_relation\": str, \"definition\": str, \"confidence\": float}."
        )
        payload = []
        for group in groups:
            examples = []
            for example in group.examples:
                examples.append(
                    {
                        "subject": example.subject,
                        "relation": normalize_relation(example.relation),
                        "object": example.object,
                        "sentence": str(example.sentence or "")[:200],
                    }
                )
            payload.append(
                {
                    "id": group.key,
                    "subject_type": group.subject_type,
                    "object_type": group.object_type,
                    "surface_relations": group.relations,
                    "examples": examples,
                }
            )
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                temperature=0.0,
                max_tokens=min(1800, max(300, self.config.max_tokens)),
            )
            content = (response.choices[0].message.content or "").strip()
            data = _safe_json_load(content)
        except Exception as exc:
            logger.warning("Relation canonicalization failed (%s), fallback to compact labels.", exc)
            data = None

        rows: dict[str, dict[str, Any]] = {}
        if isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                key = str(row.get("id", "")).strip()
                if not key:
                    continue
                confidence = _clamp_prob(row.get("confidence", 0.0))
                canonical_relation = normalize_relation(row.get("canonical_relation", ""))
                if not canonical_relation:
                    continue
                rows[key] = {
                    "key": key,
                    "canonical_relation": canonical_relation,
                    "definition": str(row.get("definition", "")).strip()[:240],
                    "confidence": confidence,
                    "used_llm_label": confidence >= self.min_confidence,
                }

        out = []
        for group in groups:
            row = rows.get(group.key)
            if row is not None and row.get("used_llm_label") and row.get("canonical_relation"):
                out.append(row)
                continue
            out.append(self._surface_fallback(group))
        return out

    def _surface_fallback(self, group: _RelationGroup) -> dict[str, Any]:
        relation = normalize_relation(group.relations[0] if group.relations else group.key)
        compact = self._compact_relation_label(relation) or relation or "related_to"
        return {
            "key": group.key,
            "canonical_relation": compact,
            "definition": f"Fallback canonical label for {relation}",
            "confidence": 0.2,
            "used_llm_label": False,
        }

    def _schema_locked_relation(self, group: _RelationGroup) -> str:
        if not self.schema_relations:
            return ""
        matches = [relation for relation in group.relations if normalize_relation(relation) in self.schema_relations]
        if not matches:
            return ""
        matches = sorted({normalize_relation(item) for item in matches}, key=lambda item: (-len(item), item))
        return matches[0] if matches else ""

    def _refresh_schema_relations(self) -> None:
        self.schema_relations = {
            normalize_relation(item)
            for item in str(getattr(self.config, "schema_relation_hints", "") or "").split(",")
            if normalize_relation(item)
        }

    def _cache_path(self, group: _RelationGroup) -> Path:
        examples = [
            f"{normalize_relation(example.relation)}\t{example.subject}\t{example.object}\t{example.sentence}"
            for example in group.examples
        ]
        key = stable_cache_key(
            self.config.model,
            "relation_canonicalizer_v1",
            group.key,
            group.subject_type,
            group.object_type,
            *examples,
        )
        return self.cache_dir / f"{key}.json"

    def _load_cache(self, group: _RelationGroup) -> dict[str, Any] | None:
        if not self.cache_enabled:
            return None
        path = self._cache_path(group)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        canonical_relation = normalize_relation(raw.get("canonical_relation", ""))
        if not canonical_relation:
            return None
        return {
            "key": group.key,
            "canonical_relation": canonical_relation,
            "definition": str(raw.get("definition", "")).strip()[:240],
            "confidence": _clamp_prob(raw.get("confidence", 0.0)),
            "used_llm_label": bool(raw.get("used_llm_label", False)),
        }

    def _save_cache(self, group: _RelationGroup, row: dict[str, Any]) -> None:
        if not self.cache_enabled:
            return
        path = self._cache_path(group)
        try:
            path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return

    @staticmethod
    def _compact_relation_label(relation: str) -> str:
        tokens = [tok for tok in normalize_relation(relation).split("_") if tok]
        filtered = [tok for tok in tokens if tok not in AUXILIARY_TOKENS]
        if not filtered:
            filtered = tokens
        if not filtered:
            return ""
        if len(filtered) >= 3 and filtered[0] in {"according", "compared"}:
            return "_".join(filtered[:2])
        if len(filtered) >= 2 and filtered[0] in {"had", "has", "have"}:
            filtered = filtered[1:]
        return "_".join(filtered[:3]).strip("_")

    @staticmethod
    def _looks_like_date(text: str) -> bool:
        if re.search(r"\b\d{4}\b", text):
            return True
        return any(
            month in text
            for month in (
                "january", "february", "march", "april", "may", "june",
                "july", "august", "september", "october", "november", "december",
            )
        )

    @staticmethod
    def _infer_entity_type(entity: str) -> str:
        name = str(entity or "").strip().lower()
        if not name:
            return "unknown"
        tokens = set(re.findall(r"[a-z0-9]+", name))
        if any(token in {"inc", "corp", "ltd", "llc", "company", "university", "office"} for token in tokens):
            return "organization"
        if any(token in {"city", "country", "state", "province", "river", "mountain", "airport", "museum"} for token in tokens):
            return "location"
        if any(token in {"novel", "book", "album", "song", "film", "movie"} for token in tokens):
            return "work"
        if len(tokens) >= 2:
            return "person"
        return "unknown"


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
