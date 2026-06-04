from __future__ import annotations

from collections import defaultdict
import re

from .extractors import (
    BenchmarkReplayExtractor,
    ClauseExtractor,
    GroundedLLMExtractor,
    LLMExtractor,
    RuleExtractor,
    StructuredTupleExtractor,
)
from .paper_methods import CoDeKGMethod, EDCMethod
from .precision import candidate_has_precision_risk
from .text_segmenter import TextSegmenter
from .types import TripleCandidate, normalize_relation


class MultiGranularityExtractor:
    def __init__(self, llm_config):
        self.llm_config = llm_config
        self.segmenter = TextSegmenter()
        self.primary_backend = str(getattr(llm_config, "primary_backend", "structured") or "structured").strip().lower()
        self.auxiliary_backends = [
            item.strip().lower()
            for item in str(getattr(llm_config, "auxiliary_backends", "") or "").split(",")
            if item.strip()
        ]
        self.preprocess_integration_mode = str(
            getattr(llm_config, "preprocess_integration_mode", "primary_input") or "primary_input"
        ).strip().lower()
        self.max_candidate_keep = max(0, int(getattr(llm_config, "max_candidate_keep", 0) or 0))
        self.rule_extractor = RuleExtractor()
        self.structured_extractor = StructuredTupleExtractor(getattr(llm_config, "structured_mode", "default"))
        self.replay_extractor = self._build_replay_extractor()
        self.edc_extractor = None
        self.codekg_extractor = None
        self.llm_extractor = LLMExtractor(llm_config)
        self.grounded_llm_extractor = GroundedLLMExtractor(llm_config)
        self.clause_extractor = ClauseExtractor(llm_config)

    def extract(self, text: str, *, multigranularity: bool = True) -> tuple[list[TripleCandidate], dict]:
        sentences = self.segmenter.split_sentences(text)
        prepared = self.clause_extractor.prepare(text, sentences=sentences)
        working_text = prepared.rewritten_text or text
        working_sentences = prepared.rewritten_sentences or sentences
        primary_inputs = list(working_sentences)
        if multigranularity and self.preprocess_integration_mode == "primary_input" and prepared.atomic_units:
            primary_inputs.extend(prepared.atomic_units)
        primary_rows = self._extract_primary(text=working_text, sentences=primary_inputs)
        clause_mode = "off"
        if multigranularity:
            clause_inputs = list(prepared.atomic_units)
            rule_inputs = list(primary_inputs if self.preprocess_integration_mode == "primary_input" else working_sentences)
            rule = self.rule_extractor.extract(rule_inputs)
            auxiliary = self._extract_auxiliary(text=working_text, sentences=primary_inputs)
            clause_mode = str(getattr(self.llm_config, "clause_mode", "fallback") or "fallback").strip().lower()
            if self.preprocess_integration_mode == "primary_input" or clause_mode == "off":
                clause = []
            elif clause_mode == "always":
                clause = self._extract_clause_units(clause_inputs, working_text)
            else:
                clause = self._extract_clause_units(clause_inputs, working_text) if len(primary_rows) <= 1 else []
            grounded_llm = self._maybe_grounded_llm(
                text=working_text,
                sentences=primary_inputs,
                existing=rule + primary_rows + auxiliary + clause,
            )
            llm_fallback = self._maybe_llm_fallback(
                text=working_text,
                sentences=primary_inputs,
                existing=rule + primary_rows + auxiliary + clause + grounded_llm,
            )
        else:
            rule = []
            auxiliary = []
            clause = []
            grounded_llm = []
            llm_fallback = []
        sources = {
            "rule": rule,
            "primary": primary_rows,
            "auxiliary": auxiliary,
            "clause": clause,
            "grounded_llm": grounded_llm,
            "llm_fallback": llm_fallback,
        }

        merged = self._merge(sources)
        merged = self._expand_relation_variants(merged)
        merged = self._apply_profile_filters(merged)
        # Keep a compact candidate set per sample to reduce long-tail noise.
        max_keep = 8 if len(sentences) <= 2 else 10
        punctuation_load = sum(sentence.count(",") + sentence.count(";") for sentence in sentences)
        coordination_load = sum(sentence.lower().count(" and ") for sentence in sentences)
        if clause_mode == "always":
            max_keep += 4
        if self.preprocess_integration_mode == "primary_input" and prepared.atomic_units:
            max_keep += 2
        if punctuation_load >= 4 or coordination_load >= 2:
            max_keep += 4
        if grounded_llm:
            max_keep += 2
        if self.max_candidate_keep > 0:
            max_keep = min(max_keep, self.max_candidate_keep)
        merged = self._prune_candidates(merged, max_keep=max_keep)
        stats = self._complementarity_stats(sources, merged)
        stats.update(prepared.metadata)
        stats["preprocess_integration_mode"] = self.preprocess_integration_mode
        stats["primary_input_count"] = len(primary_inputs)
        return merged, stats

    def _build_replay_extractor(self) -> BenchmarkReplayExtractor | None:
        if self.primary_backend != "replay":
            return None
        path = str(getattr(self.llm_config, "primary_backend_path", "") or "").strip()
        if not path:
            raise ValueError("PRIMARY_EXTRACTOR_BACKEND=replay requires PRIMARY_EXTRACTOR_BACKEND_PATH")
        fmt = str(getattr(self.llm_config, "primary_backend_format", "auto") or "auto").strip().lower()
        name = re.sub(r"[^a-z0-9]+", "_", re.sub(r"\.[^.]+$", "", path.split("\\")[-1].split("/")[-1]).lower()).strip("_")
        return BenchmarkReplayExtractor(path=path, fmt=fmt, name=name or "benchmark_replay")

    def _extract_primary(self, *, text: str, sentences: list[str]) -> list[TripleCandidate]:
        return self._extract_backend(self.primary_backend, text=text, sentences=sentences)

    def _extract_backend(self, backend: str, *, text: str, sentences: list[str]) -> list[TripleCandidate]:
        backend_name = str(backend or "structured").strip().lower()
        if backend_name == "replay" and self.replay_extractor is not None:
            return self.replay_extractor.extract(text)
        if backend_name == "edc":
            if self.edc_extractor is None:
                self.edc_extractor = EDCMethod(self.llm_config, dataset=str(getattr(self.llm_config, "dataset_hint", "")))
            return self.edc_extractor.predict_text(text)
        if backend_name == "codekg":
            if self.codekg_extractor is None:
                self.codekg_extractor = CoDeKGMethod(self.llm_config)
            return self.codekg_extractor.predict_text(text)
        if backend_name == "llm":
            return self.llm_extractor.extract(sentences)
        return self.structured_extractor.extract(sentences)

    def _extract_auxiliary(self, *, text: str, sentences: list[str]) -> list[TripleCandidate]:
        if not self.auxiliary_backends:
            return []
        rows: list[TripleCandidate] = []
        for backend in self.auxiliary_backends:
            if backend == self.primary_backend:
                continue
            for item in self._extract_backend(backend, text=text, sentences=sentences):
                item.metadata["auxiliary_backend"] = backend
                item.metadata["auxiliary_source"] = True
                item.metadata.setdefault("primary_extractor", backend)
                rows.append(item)
        return rows

    def _extract_clause_units(self, clause_inputs: list[str], text: str) -> list[TripleCandidate]:
        if not clause_inputs:
            return []
        rows = self._extract_primary(text=text, sentences=clause_inputs)
        for item in rows:
            item.metadata["clause_preprocessed"] = True
            item.metadata["clause_source_type"] = "pre_extraction"
            item.extraction_confidence = max(0.0, min(1.0, item.extraction_confidence * 0.98))
        return rows

    @staticmethod
    def _merge(sources: dict[str, list[TripleCandidate]]) -> list[TripleCandidate]:
        buckets: dict[tuple[str, str, str], list[TripleCandidate]] = defaultdict(list)
        for source_name, rows in sources.items():
            for item in rows:
                item.metadata.setdefault("primary_extractor", source_name)
                buckets[item.key()].append(item)

        merged = []
        for _, group in buckets.items():
            best = max(group, key=lambda x: x.extraction_confidence)
            source_extractors = sorted({candidate.extractor for candidate in group})
            best.metadata["source_extractors"] = source_extractors
            best.metadata["extractor_count"] = len(source_extractors)
            best.metadata["mean_extraction_confidence"] = sum(
                c.extraction_confidence for c in group
            ) / len(group)
            merged.append(best)
        merged.sort(
            key=lambda x: (
                _source_priority(x.metadata.get("source_extractors", [])),
                x.extraction_confidence,
                int(x.metadata.get("extractor_count", 1)),
                len(str(x.subject)) + len(str(x.object)),
            ),
            reverse=True,
        )
        # Semantic near-duplicate suppression.
        deduped: list[TripleCandidate] = []
        for cand in merged:
            duplicate = False
            for kept in deduped:
                if _is_semantic_duplicate(cand, kept) or _is_subsumed_candidate(cand, kept):
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(cand)
        return deduped

    @staticmethod
    def _prune_candidates(
        candidates: list[TripleCandidate],
        *,
        max_keep: int,
    ) -> list[TripleCandidate]:
        if not candidates:
            return []
        ranked = sorted(
            candidates,
            key=lambda c: (
                0 if c.metadata.get("relation_variant") else 1,
                _source_priority(c.metadata.get("source_extractors", [c.extractor])),
                int(c.metadata.get("extractor_count", 1)),
                c.extraction_confidence,
                len(str(c.subject)) + len(str(c.object)),
            ),
            reverse=True,
        )
        return ranked[:max_keep]

    def _apply_profile_filters(self, candidates: list[TripleCandidate]) -> list[TripleCandidate]:
        if not candidates:
            return []
        variant = str(getattr(self.llm_config, "prompt_variant", "") or "").strip().lower()
        structured_mode = str(getattr(self.llm_config, "structured_mode", "") or "").strip().lower()
        precision_profile = str(getattr(self.llm_config, "precision_profile", "") or "").strip().lower()
        filtered = candidates
        if precision_profile == "benchmark_strict":
            precision_filtered = _suppress_precision_noise(filtered)
            if precision_filtered:
                filtered = precision_filtered
        if variant.startswith("lsoie_explicit") or structured_mode.startswith("lsoie_explicit"):
            lsoie_filtered = _suppress_generic_relation_noise(filtered)
            if lsoie_filtered:
                filtered = lsoie_filtered
        return filtered

    def _maybe_llm_fallback(
        self,
        *,
        text: str,
        sentences: list[str],
        existing: list[TripleCandidate],
    ) -> list[TripleCandidate]:
        mode = str(getattr(self.llm_config, "llm_fallback_mode", "if_sparse") or "if_sparse").strip().lower()
        if mode == "off":
            return []
        should_run = False
        if mode == "always":
            should_run = True
        elif mode == "if_sparse":
            should_run = len(existing) <= 1
        elif mode == "if_complex":
            should_run = _is_complex_text(text)
        elif mode == "hybrid":
            should_run = len(existing) <= 2 or _is_complex_text(text)
        if not should_run:
            return []

        rows = self.llm_extractor.extract(sentences)
        for item in rows:
            item.extractor = "llm_fallback"
            item.extraction_confidence = max(0.0, min(1.0, item.extraction_confidence * 0.94))
            item.metadata["fallback_only"] = True
        return rows

    def _maybe_grounded_llm(
        self,
        *,
        text: str,
        sentences: list[str],
        existing: list[TripleCandidate],
    ) -> list[TripleCandidate]:
        if self.primary_backend != "structured":
            return []
        if not bool(getattr(self.llm_config, "grounded_llm_enabled", True)):
            return []
        mode = str(getattr(self.llm_config, "grounded_llm_mode", "hybrid") or "hybrid").strip().lower()
        if mode == "off":
            return []
        should_run = False
        if mode == "always":
            should_run = True
        elif mode == "if_sparse":
            should_run = len(existing) <= 2
        elif mode == "if_complex":
            should_run = _is_complex_text(text)
        elif mode == "hybrid":
            should_run = len(existing) <= 3 or _is_complex_text(text)
        if not should_run:
            return []
        rows = self.grounded_llm_extractor.extract(sentences)
        for item in rows:
            item.extractor = "grounded_llm"
            item.metadata["grounded_auxiliary"] = True
        return rows

    def _expand_relation_variants(self, candidates: list[TripleCandidate]) -> list[TripleCandidate]:
        if not candidates or not bool(getattr(self.llm_config, "relation_variant_expansion", False)):
            return candidates
        max_variants = max(0, int(getattr(self.llm_config, "max_relation_variants", 2)))
        if max_variants <= 0:
            return candidates
        expanded = list(candidates)
        seen = {cand.key() for cand in candidates}
        for cand in candidates:
            for rank, relation in enumerate(_relation_variants(cand.relation)[:max_variants], start=1):
                variant = TripleCandidate(
                    subject=cand.subject,
                    relation=relation,
                    object=cand.object,
                    extraction_confidence=max(0.05, cand.extraction_confidence * (0.9 - 0.06 * (rank - 1))),
                    extractor=cand.extractor,
                    sentence=cand.sentence,
                    metadata=dict(cand.metadata),
                )
                variant.metadata["relation_variant"] = True
                variant.metadata["relation_variant_of"] = cand.relation
                variant.metadata["relation_variant_rank"] = rank
                key = variant.key()
                if key in seen:
                    continue
                seen.add(key)
                expanded.append(variant)
        return expanded

    @staticmethod
    def _complementarity_stats(sources: dict[str, list[TripleCandidate]], merged: list[TripleCandidate]) -> dict:
        source_keys = {name: {cand.key() for cand in rows} for name, rows in sources.items()}
        stats = {"merged_count": len(merged)}
        for name, keys in source_keys.items():
            stats[f"{name}_count"] = len(keys)
        for name, keys in source_keys.items():
            others = set()
            for other_name, other_keys in source_keys.items():
                if other_name == name:
                    continue
                others |= other_keys
            stats[f"{name}_unique"] = len(keys - others)

        main_names = [name for name in ("rule", "primary", "clause") if name in source_keys]
        if len(main_names) == 3:
            overlap = source_keys[main_names[0]] & source_keys[main_names[1]] & source_keys[main_names[2]]
            stats["main_three_overlap"] = len(overlap)
        else:
            stats["main_three_overlap"] = 0
        return stats


def _token_f1(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", str(a).lower()))
    tb = set(re.findall(r"[a-z0-9]+", str(b).lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    overlap = len(ta & tb)
    if overlap <= 0:
        return 0.0
    p = overlap / len(ta)
    r = overlap / len(tb)
    return 2 * p * r / (p + r)


def _is_semantic_duplicate(a: TripleCandidate, b: TripleCandidate) -> bool:
    head_sim = _token_f1(a.subject, b.subject)
    rel_sim = _token_f1(a.relation.replace("_", " "), b.relation.replace("_", " "))
    tail_sim = _token_f1(a.object, b.object)
    return head_sim >= 0.85 and tail_sim >= 0.85 and rel_sim >= 0.6


def _is_subsumed_candidate(candidate: TripleCandidate, kept: TripleCandidate) -> bool:
    head_sim = _token_f1(candidate.subject, kept.subject)
    rel_sim = _token_f1(candidate.relation.replace("_", " "), kept.relation.replace("_", " "))
    if head_sim < 0.85 or rel_sim < 0.7:
        return False
    cand_tokens = set(re.findall(r"[a-z0-9]+", str(candidate.object).lower()))
    kept_tokens = set(re.findall(r"[a-z0-9]+", str(kept.object).lower()))
    if not cand_tokens or not kept_tokens:
        return False
    if len(cand_tokens) >= len(kept_tokens):
        return False
    return cand_tokens.issubset(kept_tokens)


AUXILIARY_TOKENS = {
    "am", "is", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
}
FUNCTION_TOKENS = AUXILIARY_TOKENS | {"a", "an", "the", "that", "this", "these", "those"}
PREP_TOKENS = {
    "to", "for", "from", "by", "with", "in", "on", "at", "of", "as",
    "into", "onto", "over", "under", "about", "after", "before", "against", "according",
}
GENERIC_RELATIONS = {
    "is", "are", "was", "were", "be", "being", "been",
    "has", "have", "had", "do", "does", "did",
}


def _relation_variants(relation: str) -> list[str]:
    tokens = [tok for tok in str(relation or "").split("_") if tok]
    if len(tokens) < 2:
        return []
    if len(tokens) == 2:
        if tokens[0] in AUXILIARY_TOKENS and _looks_like_relation_verb(tokens[1]):
            return [tokens[1]]
        if tokens[0] == "to" and _looks_like_relation_verb(tokens[1]):
            return [tokens[1]]
        return []
    if len(tokens) == 3:
        if tokens[0] in AUXILIARY_TOKENS and _looks_like_relation_verb(tokens[1]) and tokens[2] in PREP_TOKENS:
            return ["_".join([tokens[1], tokens[2]])]
        if tokens[0] in AUXILIARY_TOKENS and tokens[1] in AUXILIARY_TOKENS and _looks_like_relation_verb(tokens[2]):
            return ["_".join([tokens[1], tokens[2]])]
        if tokens[0] == "to" and _looks_like_relation_verb(tokens[1]):
            return [tokens[1]]
        return []
    if len(tokens) == 4:
        if tokens[0] in AUXILIARY_TOKENS and tokens[1] in AUXILIARY_TOKENS and _looks_like_relation_verb(tokens[2]) and tokens[3] in PREP_TOKENS:
            return ["_".join([tokens[1], tokens[2], tokens[3]])]
        if tokens[0] in AUXILIARY_TOKENS and _looks_like_relation_verb(tokens[1]) and tokens[2] == "to" and _looks_like_relation_verb(tokens[3]):
            return [tokens[3]]
        return []
    return []


def _maybe_add_variant(store: list[str], parts: list[str], *, original: list[str]) -> None:
    clean = [part for part in parts if part]
    if not clean or clean == original:
        return
    if len(clean) > len(original):
        return
    if len(clean) == 1 and not _looks_like_relation_verb(clean[0]):
        return
    if not _has_relation_signal(clean):
        return
    relation = "_".join(clean).strip("_")
    if not relation or relation in store:
        return
    store.append(relation)


def _strip_leading_function_tokens(tokens: list[str]) -> list[str]:
    i = 0
    while i < len(tokens) - 1 and tokens[i] in FUNCTION_TOKENS:
        i += 1
    return tokens[i:]


def _focus_on_first_content_verb(tokens: list[str]) -> list[str]:
    for i, tok in enumerate(tokens):
        if _looks_like_relation_verb(tok):
            start = max(0, i - 1) if i > 0 and tokens[i - 1] in AUXILIARY_TOKENS else i
            end = i + 1
            while end < len(tokens) and tokens[end] in PREP_TOKENS:
                end += 1
            return tokens[start:end]
    return []


def _focus_on_tail_verb(tokens: list[str]) -> list[str]:
    for i in range(len(tokens) - 1, -1, -1):
        tok = tokens[i]
        if _looks_like_relation_verb(tok):
            start = i
            while start > 0 and tokens[start - 1] in AUXILIARY_TOKENS:
                start -= 1
            end = i + 1
            while end < len(tokens) and tokens[end] in PREP_TOKENS:
                end += 1
            return tokens[start:end]
    return []


def _looks_like_relation_verb(token: str) -> bool:
    if token in AUXILIARY_TOKENS:
        return False
    if len(token) <= 2:
        return False
    return bool(
        re.fullmatch(r"[a-z]+", token)
        and (
            token.endswith("ed")
            or token.endswith("ing")
            or token.endswith("es")
            or token.endswith("s")
            or token in {
                "jump", "make", "transform", "use", "uses", "hold", "holds",
                "discuss", "treat", "provide", "carry", "according", "compare",
                "moving", "started", "start", "take", "drinking", "taking",
                "expect", "expected", "charge", "charged", "employing", "producing",
                "accused", "given", "phoned", "continued", "extended", "affect",
                "undermined", "banned", "launched", "launching", "contains", "included",
            }
        )
    )


def _has_relation_signal(tokens: list[str]) -> bool:
    banned_singletons = {"so", "of", "to", "with", "by", "from", "as"}
    if len(tokens) == 1 and tokens[0] in banned_singletons:
        return False
    return any(
        _looks_like_relation_verb(tok) or tok in {"according", "compared", "comparison"}
        for tok in tokens
    )


def _suppress_generic_relation_noise(candidates: list[TripleCandidate]) -> list[TripleCandidate]:
    if len(candidates) <= 1:
        return candidates
    kept: list[TripleCandidate] = []
    for cand in candidates:
        relation = normalize_relation(cand.relation)
        if relation not in GENERIC_RELATIONS:
            kept.append(cand)
            continue
        has_stronger_neighbor = False
        for other in candidates:
            if other is cand:
                continue
            other_relation = normalize_relation(other.relation)
            if other_relation in GENERIC_RELATIONS:
                continue
            if max(
                _token_f1(cand.subject, other.subject),
                _token_f1(cand.subject, other.object),
                _token_f1(cand.object, other.subject),
            ) >= 0.72:
                has_stronger_neighbor = True
                break
        if not has_stronger_neighbor:
            kept.append(cand)
    return kept


def _suppress_precision_noise(candidates: list[TripleCandidate]) -> list[TripleCandidate]:
    if len(candidates) <= 1:
        return candidates
    kept = [
        cand for cand in candidates
        if not candidate_has_precision_risk(
            cand,
            extractor_count=int(cand.metadata.get("extractor_count", 1)),
        )
    ]
    return kept or candidates


def _source_priority(source_extractors: list[str] | tuple[str, ...] | str) -> int:
    if isinstance(source_extractors, str):
        names = [source_extractors]
    else:
        names = list(source_extractors or [])
    if any(name.endswith("_replay") or name == "benchmark_replay" for name in names):
        return 5
    if any(name in {"edc", "codekg", "llm"} for name in names):
        return 4
    if any(name == "grounded_llm" for name in names):
        return 4
    if any(name == "structured" for name in names):
        return 4
    if any(name == "llm_fallback" for name in names):
        return 3
    if any(name == "rule" for name in names):
        return 2
    if any(name == "clause" for name in names):
        return 1
    return 0


def _is_complex_text(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    token_count = len(re.findall(r"[A-Za-z0-9'\-]+", raw))
    if token_count >= 20:
        return True
    lowered = raw.lower()
    cues = [",", ";", " which ", " who ", " that ", " while ", " because ", " although "]
    if any(cue in lowered for cue in cues):
        return True
    if lowered.count(" and ") >= 2:
        return True
    return False
