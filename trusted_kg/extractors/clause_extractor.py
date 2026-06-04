from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import LLMConfig, get_logger, stable_cache_key
from ..text_segmenter import TextSegmenter

logger = get_logger("ClauseExtractor")

PRONOUN_GROUPS = {
    "person": {"he", "him", "his", "she", "her", "hers"},
    "entity": {"it", "its"},
    "plural": {"they", "them", "their", "theirs"},
}
VERB_STARTERS = {
    "is", "was", "were", "are", "has", "had", "have", "worked", "works", "founded", "founded",
    "served", "serves", "located", "born", "joined", "left", "won", "received", "developed",
    "created", "released", "said", "announced", "reported", "expects", "planned", "hopes",
    "uses", "contains", "includes", "formed", "built", "made", "supports", "backed",
}
ORG_HINTS = {"inc", "corp", "ltd", "llc", "company", "office", "university", "committee", "agency", "bank"}


@dataclass
class ClausePreparation:
    rewritten_text: str
    rewritten_sentences: list[str]
    atomic_units: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


class ClauseExtractor:
    """
    Pre-extraction sentence simplifier.
    It resolves straightforward coreference and decomposes complex sentences
    into atomic textual units before the actual extractors run.
    """

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self.segmenter = TextSegmenter()
        self.enabled = bool(getattr(self.config, "preprocess_enabled", True))
        self.mode = str(getattr(self.config, "mode", "mock") or "mock").strip().lower()
        self.clause_mode = str(getattr(self.config, "preprocess_clause_mode", "if_complex") or "if_complex").strip().lower()
        self.coref_mode = str(getattr(self.config, "preprocess_coref_mode", "if_pronoun") or "if_pronoun").strip().lower()
        self.cache_enabled = bool(getattr(self.config, "cache_enabled", True))
        self.cache_dir = Path(getattr(self.config, "cache_dir", "results/llm_cache")) / "clause_preprocessor"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = None
        if self.enabled and self.mode == "api" and self.config.api_key:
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
            logger.warning("openai package unavailable, clause preprocessor falls back to heuristics.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("Clause preprocessor init failed (%s), fallback to heuristics.", exc)
            return None

    def prepare(self, text: str, *, sentences: list[str] | None = None) -> ClausePreparation:
        cleaned = " ".join(str(text or "").split())
        original_sentences = sentences or self.segmenter.split_sentences(cleaned)
        if not cleaned or not original_sentences:
            return ClausePreparation("", [], [], metadata={"enabled": int(self.enabled)})

        run_coref = self.enabled and self._should_run_coref(cleaned, original_sentences)
        run_clause = self.enabled and self._should_run_clause(cleaned, original_sentences)
        if not run_coref and not run_clause:
            return ClausePreparation(
                rewritten_text=cleaned,
                rewritten_sentences=list(original_sentences),
                atomic_units=[],
                metadata={
                    "enabled": int(self.enabled),
                    "used_llm": 0,
                    "coref_applied": 0,
                    "coref_change_count": 0,
                    "decomposition_applied": 0,
                    "atomic_unit_count": 0,
                },
            )

        if self.mode == "api" and self.client is not None:
            cached = self._load_cache(cleaned, run_coref=run_coref, run_clause=run_clause)
            if cached is not None:
                return cached
            prepared = self._api_prepare(cleaned, original_sentences, run_coref=run_coref, run_clause=run_clause)
            if prepared is not None:
                self._save_cache(cleaned, run_coref=run_coref, run_clause=run_clause, payload=prepared)
                return prepared

        prepared = self._heuristic_prepare(cleaned, original_sentences, run_coref=run_coref, run_clause=run_clause)
        self._save_cache(cleaned, run_coref=run_coref, run_clause=run_clause, payload=prepared)
        return prepared

    def _should_run_coref(self, text: str, sentences: list[str]) -> bool:
        if self.coref_mode == "off":
            return False
        if self.coref_mode == "always":
            return True
        lowered = str(text or "").lower()
        return any(re.search(rf"\b{pronoun}\b", lowered) for values in PRONOUN_GROUPS.values() for pronoun in values)

    def _should_run_clause(self, text: str, sentences: list[str]) -> bool:
        if self.clause_mode == "off":
            return False
        if self.clause_mode == "always":
            return True
        if len(sentences) > 1:
            return True
        lowered = str(text or "").lower()
        return (
            len(re.findall(r"[A-Za-z0-9'\-]+", lowered)) >= 18
            or lowered.count(" and ") >= 1
            or any(token in lowered for token in {",", ";", " who ", " which ", " that ", " while ", " because "})
        )

    def _heuristic_prepare(
        self,
        text: str,
        sentences: list[str],
        *,
        run_coref: bool,
        run_clause: bool,
    ) -> ClausePreparation:
        antecedents: list[dict[str, str]] = []
        rewritten_sentences: list[str] = []
        atomic_units: list[str] = []
        coref_changes: list[dict[str, str]] = []
        for sentence in sentences:
            rewritten, changes = self._rewrite_sentence(sentence, antecedents, enable_coref=run_coref)
            rewritten_sentences.append(rewritten)
            coref_changes.extend(changes)
            antecedents = self._merge_antecedents(antecedents, self._extract_antecedents(rewritten))
            if run_clause:
                atomic_units.extend(self._decompose_sentence(rewritten))
        deduped_units = _dedupe_units(atomic_units, forbidden=set(rewritten_sentences))
        return ClausePreparation(
            rewritten_text=" ".join(rewritten_sentences),
            rewritten_sentences=rewritten_sentences,
            atomic_units=deduped_units,
            metadata={
                "enabled": int(self.enabled),
                "used_llm": 0,
                "coref_applied": int(bool(coref_changes)),
                "coref_change_count": len(coref_changes),
                "decomposition_applied": int(bool(deduped_units)),
                "atomic_unit_count": len(deduped_units),
            },
        )

    def _api_prepare(
        self,
        text: str,
        sentences: list[str],
        *,
        run_coref: bool,
        run_clause: bool,
    ) -> ClausePreparation | None:
        prompt = (
            "You simplify text before knowledge-graph extraction.\n"
            "Tasks:\n"
            "1. Resolve anaphoric pronouns only when the antecedent is explicit and unambiguous.\n"
            "2. Decompose complex sentences into short atomic factual units.\n"
            "Constraints:\n"
            "- Do not invent facts.\n"
            "- Keep wording close to the source.\n"
            "- If a pronoun is ambiguous, keep it unchanged.\n"
            "- Prefer explicit named subjects in atomic units.\n"
            "Return JSON object only with keys:\n"
            "{\"rewritten_sentences\": [str], \"atomic_units\": [str], "
            "\"coref_pairs\": [{\"pronoun\": str, \"antecedent\": str}]}."
        )
        user_payload = {
            "text": text,
            "sentences": sentences,
            "resolve_coref": run_coref,
            "decompose": run_clause,
        }
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
                temperature=0.0,
                max_tokens=min(1600, max(500, int(getattr(self.config, "max_tokens", 1200)))),
                timeout=90.0,
            )
            content = (response.choices[0].message.content or "").strip()
            data = _safe_json_load(content)
        except Exception as exc:
            logger.warning("Clause preprocessing failed (%s), fallback to heuristics.", exc)
            return None

        if not isinstance(data, dict):
            return None
        rewritten_sentences = [
            _clean_text(item)
            for item in data.get("rewritten_sentences", [])
            if _clean_text(item)
        ]
        if not rewritten_sentences:
            rewritten_sentences = list(sentences)
        atomic_units = [
            _clean_text(item)
            for item in data.get("atomic_units", [])
            if _clean_text(item)
        ]
        coref_pairs = data.get("coref_pairs", [])
        if not isinstance(coref_pairs, list):
            coref_pairs = []
        if run_clause and not atomic_units:
            heuristic = self._heuristic_prepare(
                text,
                rewritten_sentences,
                run_coref=False,
                run_clause=True,
            )
            atomic_units = heuristic.atomic_units
        atomic_units = _dedupe_units(atomic_units, forbidden=set(rewritten_sentences))
        return ClausePreparation(
            rewritten_text=" ".join(rewritten_sentences),
            rewritten_sentences=rewritten_sentences,
            atomic_units=atomic_units,
            metadata={
                "enabled": int(self.enabled),
                "used_llm": 1,
                "coref_applied": int(bool(coref_pairs)),
                "coref_change_count": len(coref_pairs),
                "decomposition_applied": int(bool(atomic_units)),
                "atomic_unit_count": len(atomic_units),
            },
        )

    def _rewrite_sentence(
        self,
        sentence: str,
        antecedents: list[dict[str, str]],
        *,
        enable_coref: bool,
    ) -> tuple[str, list[dict[str, str]]]:
        text = _clean_text(sentence)
        if not enable_coref or not antecedents:
            return text, []

        changes: list[dict[str, str]] = []

        def replace(match: re.Match[str]) -> str:
            pronoun = match.group(0)
            antecedent = self._pick_antecedent(pronoun, antecedents)
            if not antecedent:
                return pronoun
            replacement = _surface_for_pronoun(pronoun, antecedent["surface"])
            if replacement == pronoun:
                return pronoun
            changes.append({"pronoun": pronoun, "antecedent": antecedent["surface"]})
            return replacement

        rewritten = re.sub(r"\b(?:he|him|his|she|her|hers|they|them|their|theirs|it|its)\b", replace, text, flags=re.IGNORECASE)
        return _clean_text(rewritten), changes

    def _pick_antecedent(self, pronoun: str, antecedents: list[dict[str, str]]) -> dict[str, str] | None:
        lowered = str(pronoun or "").lower()
        if lowered in PRONOUN_GROUPS["person"]:
            for row in reversed(antecedents):
                if row["kind"] == "person":
                    return row
        elif lowered in PRONOUN_GROUPS["entity"]:
            for row in reversed(antecedents):
                if row["kind"] != "person":
                    return row
        elif lowered in PRONOUN_GROUPS["plural"]:
            for row in reversed(antecedents):
                if row["kind"] in {"plural", "entity"}:
                    return row
        return antecedents[-1] if antecedents else None

    def _extract_antecedents(self, sentence: str) -> list[dict[str, str]]:
        candidates: list[dict[str, str]] = []
        seen = set()
        patterns = [
            r"\b(?:[A-Z][A-Za-z0-9&'\-]+(?:\s+[A-Z][A-Za-z0-9&'\-]+){0,3})\b",
            r"\b(?:the|The)\s+[A-Z][A-Za-z0-9&'\-]+(?:\s+[A-Z][A-Za-z0-9&'\-]+){0,4}\b",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, sentence):
                surface = _clean_text(match.group(0))
                key = surface.lower()
                if not surface or key in seen:
                    continue
                seen.add(key)
                candidates.append({"surface": surface, "kind": _entity_kind(surface)})
        return candidates

    def _merge_antecedents(
        self,
        antecedents: list[dict[str, str]],
        additions: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        merged = list(antecedents)
        seen = {row["surface"].lower() for row in merged}
        for row in additions:
            key = row["surface"].lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(row)
        return merged[-6:]

    def _decompose_sentence(self, sentence: str) -> list[str]:
        parts = [
            _clean_text(part)
            for part in self.segmenter.split_clauses(sentence)
            if _clean_text(part)
        ]
        if len(parts) <= 1:
            return []

        subject = _leading_subject(parts[0])
        out: list[str] = []
        for index, part in enumerate(parts):
            lowered = part.lower()
            if index > 0 and subject:
                if lowered.startswith(("who ", "which ", "that ")):
                    part = f"{subject} {part.split(' ', 1)[1]}"
                elif lowered.split(" ", 1)[0] in {"born", "located", "based"}:
                    prefix = "was" if lowered.startswith("born ") else "is"
                    part = f"{subject} {prefix} {part}"
                elif _starts_with_relation(part):
                    part = f"{subject} {part}"
            part = _clean_text(part)
            if part and part.lower() != sentence.lower():
                out.append(part)
            maybe_subject = _leading_subject(part)
            if maybe_subject:
                subject = maybe_subject
        return out

    def _cache_path(self, text: str, *, run_coref: bool, run_clause: bool) -> Path:
        key = stable_cache_key(
            self.config.model,
            "clause_preprocessor_v2",
            self.mode,
            self.clause_mode,
            self.coref_mode,
            str(int(run_coref)),
            str(int(run_clause)),
            text,
        )
        return self.cache_dir / f"{key}.json"

    def _load_cache(self, text: str, *, run_coref: bool, run_clause: bool) -> ClausePreparation | None:
        if not self.cache_enabled:
            return None
        path = self._cache_path(text, run_coref=run_coref, run_clause=run_clause)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        rewritten_sentences = payload.get("rewritten_sentences", [])
        atomic_units = payload.get("atomic_units", [])
        if not isinstance(rewritten_sentences, list) or not isinstance(atomic_units, list):
            return None
        return ClausePreparation(
            rewritten_text=_clean_text(payload.get("rewritten_text", " ".join(str(item) for item in rewritten_sentences))),
            rewritten_sentences=[_clean_text(item) for item in rewritten_sentences if _clean_text(item)],
            atomic_units=[_clean_text(item) for item in atomic_units if _clean_text(item)],
            metadata=dict(payload.get("metadata", {})),
        )

    def _save_cache(
        self,
        text: str,
        *,
        run_coref: bool,
        run_clause: bool,
        payload: ClausePreparation,
    ) -> None:
        if not self.cache_enabled:
            return
        path = self._cache_path(text, run_coref=run_coref, run_clause=run_clause)
        try:
            path.write_text(
                json.dumps(
                    {
                        "rewritten_text": payload.rewritten_text,
                        "rewritten_sentences": payload.rewritten_sentences,
                        "atomic_units": payload.atomic_units,
                        "metadata": payload.metadata,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            return


def _safe_json_load(content: str) -> Any:
    if not content:
        return None
    try:
        return json.loads(content)
    except Exception:
        pass
    fenced = re.search(r"```(?:json)?\s*({[\s\S]*})\s*```", content)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except Exception:
            return None
    direct = re.search(r"{[\s\S]*}", content)
    if direct:
        try:
            return json.loads(direct.group(0))
        except Exception:
            return None
    return None


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split()).strip(" ,;")


def _entity_kind(surface: str) -> str:
    tokens = [token.strip(".,") for token in surface.split()]
    lowered = {token.lower() for token in tokens}
    if "and" in lowered:
        return "plural"
    if any(token.lower() in ORG_HINTS for token in tokens):
        return "entity"
    if len(tokens) >= 2 and all(token[:1].isupper() for token in tokens if token):
        return "person"
    return "entity"


def _surface_for_pronoun(pronoun: str, antecedent: str) -> str:
    lowered = str(pronoun or "").lower()
    if lowered in {"his", "her", "their", "its"}:
        suffix = "'" if antecedent.endswith("s") else "'s"
        return f"{antecedent}{suffix}"
    return antecedent


def _leading_subject(text: str) -> str:
    match = re.match(
        r"(?P<subject>(?:the\s+)?[A-Z][A-Za-z0-9&'\-]+(?:\s+[A-Z][A-Za-z0-9&'\-]+){0,4})\s+",
        str(text or ""),
    )
    if not match:
        return ""
    return _clean_text(match.group("subject"))


def _starts_with_relation(text: str) -> bool:
    first = str(text or "").split(" ", 1)[0].lower()
    return first in VERB_STARTERS or first.endswith("ed") or first.endswith("ing")


def _dedupe_units(units: list[str], *, forbidden: set[str]) -> list[str]:
    out: list[str] = []
    seen = {item.lower() for item in forbidden}
    for unit in units:
        text = _clean_text(unit)
        key = text.lower()
        if not text or len(text.split()) < 3 or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out
