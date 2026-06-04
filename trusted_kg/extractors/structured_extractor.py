from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

from ..types import TripleCandidate, normalize_relation


VERB_CUES = {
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
    "did",
    "does",
    "become",
    "became",
    "becomes",
    "born",
    "founded",
    "served",
    "serve",
    "include",
    "includes",
    "included",
    "contains",
    "contain",
    "created",
    "create",
    "wrote",
    "write",
    "authored",
    "author",
    "released",
    "release",
    "located",
    "lead",
    "led",
    "works",
    "worked",
    "work",
    "joined",
    "left",
    "won",
    "received",
    "uses",
    "used",
    "built",
    "developed",
    "develop",
    "produced",
    "produce",
    "made",
    "make",
    "form",
    "forms",
    "formed",
    "said",
    "says",
    "reported",
    "reports",
    "announced",
    "announces",
    "claimed",
    "claims",
    "revealed",
    "reveals",
    "expects",
    "expected",
    "plans",
    "planned",
    "hopes",
    "hoped",
    "agreed",
    "decided",
    "started",
    "began",
    "moving",
    "arriving",
    "departing",
    "posting",
    "following",
    "using",
    "including",
}
RELATION_PREP_TOKENS = {"to", "for", "from", "with", "into", "onto", "over", "under", "of", "as", "by"}
ARG_PREP_TOKENS = {"in", "on", "at", "by", "as", "with", "for", "from", "to", "during", "after", "before"}
BOUNDARY_TOKENS = {
    "and",
    "but",
    "or",
    "which",
    "that",
    "who",
    "whom",
    "whose",
    "while",
    "where",
    "when",
    "if",
    "because",
    "although",
    "though",
}
STOP_TOKENS = {
    "the",
    "a",
    "an",
    "this",
    "that",
    "these",
    "those",
    "its",
    "his",
    "her",
    "their",
    "our",
    "my",
    "your",
}
PASSIVE_AUX = {"is", "are", "was", "were", "been", "be", "being"}
CONTROL_VERBS = {"plans", "planned", "hopes", "hoped", "agreed", "decided", "expects", "expected", "wants", "wanted"}
REPORTING_VERBS = {"said", "says", "reported", "reports", "announced", "announces", "claimed", "claims", "revealed", "reveals"}
EVENTIVE_PARTICIPLES = {"using", "including", "following", "arriving", "departing", "posting", "calling"}
DEFAULT_PATTERN_CONF = 0.72
PHRASAL_PARTICLES = {"up", "out", "off", "over", "back", "away", "apart", "along"}
TRAILING_ADJUNCT_PREPS = {"in", "on", "at", "during", "after", "before", "since"}
PRONOUNS = {"he", "she", "they", "it", "we", "i", "you", "him", "her", "them"}
TIME_WORDS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "today",
    "yesterday",
    "tomorrow",
}
IRREGULAR_VERBS = {
    "won",
    "left",
    "led",
    "made",
    "built",
    "held",
    "sold",
    "grew",
    "ran",
    "took",
    "gave",
    "fell",
    "rose",
    "put",
    "set",
    "cut",
}
VERB_BASES = {
    "be",
    "have",
    "do",
    "become",
    "born",
    "found",
    "serve",
    "include",
    "contain",
    "create",
    "write",
    "author",
    "release",
    "locate",
    "lead",
    "work",
    "join",
    "leave",
    "win",
    "receive",
    "use",
    "build",
    "develop",
    "produce",
    "make",
    "form",
    "say",
    "report",
    "announce",
    "claim",
    "reveal",
    "expect",
    "plan",
    "hope",
    "agree",
    "decide",
    "start",
    "begin",
    "move",
    "arrive",
    "depart",
    "post",
    "follow",
    "call",
    "support",
    "back",
    "sell",
    "lease",
    "hold",
}
TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|%|'s|[A-Za-z]+(?:[-'][A-Za-z]+)*")


class StructuredTupleExtractor:
    """
    Main Stage-1 extractor.
    Uses predicate-centric heuristics with explicit boundary control instead of
    relying on generative LLM extraction as the primary path.
    """

    def __init__(self, mode: str = "default"):
        # 模式有三种：default,carb_balanced_v1,oie_coverage_v1
        self.mode = str(mode or "default").strip().lower()

    def extract(self, sentences: Iterable[str]) -> list[TripleCandidate]:
        out: list[TripleCandidate] = []
        seen = set()
        for sentence in sentences:
            text = " ".join(str(sentence or "").split())
            if not text:
                continue
            sentence_rows = []
            # 显式模式
            sentence_rows.extend(self._extract_explicit_patterns(text))
            # 谓词窗口
            sentence_rows.extend(self._extract_predicate_windows(text))
            # 报道类
            sentence_rows.extend(self._extract_reporting_tuples(text))
            # 控制动词类
            sentence_rows.extend(self._extract_control_tuples(text))
            # 分词/现在分词类
            sentence_rows.extend(self._extract_participial_tuples(text))

            # 对候选排序，高置信度，短关系，主体+客体更短.
            sentence_rows.sort(
                key=lambda item: (
                    item.extraction_confidence,
                    -len(item.relation.split("_")),
                    -(len(item.subject.split()) + len(item.object.split())),
                ),
                reverse=True,
            )
            for item in sentence_rows:
                # 过滤不靠谱的候选
                if not _is_plausible_candidate(item):
                    continue
                # 去重
                key = item.key()
                if key in seen:
                    continue
                seen.add(key)
                out.append(item)
        # 生成候选列表
        return out

    def _extract_explicit_patterns(self, sentence: str) -> list[TripleCandidate]:
        '''
        输入：单句文本
        输出：显式正则匹配出来的候选列表
        抽被字句结构，抽支持类关系

        '''
        rows: list[TripleCandidate] = []
        mode = self.mode

        passive = re.search(
            r"(?P<subject>[A-Z][A-Za-z0-9&' .\-]{1,90}?)\s+(?:who\s+)?(?:was|were|is|are|has been|had been)\s+"
            r"(?P<verb>[A-Za-z][A-Za-z\-]+)\s+(?P<rest>[^.;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if passive:
            subject = _clean_phrase(passive.group("subject"))
            relation = _normalize_relation_token(passive.group("verb"))
            rest = passive.group("rest")
            for prep in ("by", "as", "in", "on", "at", "during", "from", "to", "with", "for"):
                for obj in _extract_prep_segments(rest, prep):
                    rows.append(self._candidate(subject, relation, obj, 0.82, sentence, tuple_style=True))

        if mode in {"carb_balanced_v1", "oie_coverage_v1"}:
            identity = re.search(
                r"(?P<subject>[A-Z][A-Za-z0-9&' .\-]{1,90}?)\s+(?:is|was|are|were)\s+(?P<object>the\s+[^,.;]+)",
                sentence,
                flags=re.IGNORECASE,
            )
            if identity:
                rows.append(
                    self._candidate(
                        identity.group("subject"),
                        "is",
                        identity.group("object"),
                        0.6,
                        sentence,
                    )
                )

        support = re.search(
            r"(?P<subject>[A-Z][A-Za-z0-9&' .\-]{1,90}?)\s+(?P<verb>supports?|backs?|backs? up)\s+(?P<object>[^.;]+?)(?=(?:,|;|$))",
            sentence,
            flags=re.IGNORECASE,
        )
        if support:
            rows.append(
                self._candidate(
                    support.group("subject"),
                    support.group("verb"),
                    support.group("object"),
                    0.72,
                    sentence,
                )
            )

        return rows


    def _extract_reporting_tuples(self, sentence: str) -> list[TripleCandidate]:
        rows: list[TripleCandidate] = []
        for match in re.finditer(
            r"(?P<subject>[A-Z][A-Za-z0-9&' .\-]{1,90}?)\s+(?P<verb>said|says|reported|reports|announced|announces|claimed|claims|revealed|reveals)\s+(?P<object>[^.;]+)",
            sentence,
            flags=re.IGNORECASE,
        ):
            rows.append(
                self._candidate(
                    match.group("subject"),
                    match.group("verb"),
                    match.group("object"),
                    0.74,
                    sentence,
                )
            )
        according = re.search(
            r"(?P<statement>.+?)\s*,?\s+according to\s+(?P<source>[^,.;]+)",
            sentence,
            flags=re.IGNORECASE,
        )
        if according and self.mode in {"oie_coverage_v1", "carb_balanced_v1"}:
            rows.append(
                self._candidate(
                    according.group("statement"),
                    "according_to",
                    according.group("source"),
                    0.68,
                    sentence,
                )
            )
        return rows

    def _extract_control_tuples(self, sentence: str) -> list[TripleCandidate]:
        rows: list[TripleCandidate] = []
        for match in re.finditer(
            r"(?P<subject>[A-Z][A-Za-z0-9&' .\-]{1,90}?)\s+(?P<verb>plans|planned|hopes|hoped|agreed|decided|expects|expected|wants|wanted)\s+to\s+(?P<object>[^.;]+?)(?=(?:,|;|$))",
            sentence,
            flags=re.IGNORECASE,
        ):
            subject = _clean_phrase(match.group("subject"))
            relation = _normalize_relation_token(match.group("verb"))
            obj = _clean_phrase(f"to {match.group('object')}")
            rows.append(self._candidate(subject, relation, obj, 0.75, sentence, tuple_style=True))

            inf_rel, inf_obj = _extract_infinitive_relation(match.group("object"), mode=self.mode)
            if inf_rel and inf_obj:
                rows.append(self._candidate(subject, inf_rel, inf_obj, 0.7, sentence, tuple_style=True))
        return rows

    def _extract_participial_tuples(self, sentence: str) -> list[TripleCandidate]:
        rows: list[TripleCandidate] = []
        subject = _extract_main_subject(sentence)
        if not subject:
            return rows
        for part in EVENTIVE_PARTICIPLES:
            pattern = rf"\b{part}\s+(?P<object>[^.;]+?)(?=(?:,|;|$))"
            for match in re.finditer(pattern, sentence, flags=re.IGNORECASE):
                obj = _clean_phrase(match.group("object"))
                if not obj:
                    continue
                if self.mode == "carb_balanced_v1" and len(obj.split()) > 12:
                    continue
                rows.append(self._candidate(subject, part, obj, 0.66, sentence, tuple_style=True))
        return rows

    def _extract_predicate_windows(self, sentence: str) -> list[TripleCandidate]:
        rows: list[TripleCandidate] = []
        for chunk in _split_sentence_chunks(sentence):
            tokens = _tokenize(chunk)
            if len(tokens) < 4:
                continue
            lower = [tok.lower() for tok in tokens]
            for index, token in enumerate(lower):
                if token in BOUNDARY_TOKENS:
                    continue
                if token not in VERB_CUES and not _looks_like_verb(token):
                    continue
                if index <= 0 or index >= len(tokens) - 1:
                    continue

                relation_tokens = _collect_relation_tokens(tokens, lower, index, mode=self.mode)
                relation = normalize_relation(" ".join(relation_tokens))
                if not relation:
                    continue

                subject = _extract_subject(tokens[:index], mode=self.mode)
                if not subject:
                    continue

                objects = _extract_objects(tokens[index + len(relation_tokens) :], mode=self.mode)
                if not objects:
                    continue

                confidence = 0.61
                if token in VERB_CUES:
                    confidence += 0.05
                if len(subject.split()) <= 6:
                    confidence += 0.03
                if token in REPORTING_VERBS or token in CONTROL_VERBS or token in EVENTIVE_PARTICIPLES:
                    confidence += 0.03
                if relation_tokens[-1].lower() in RELATION_PREP_TOKENS:
                    confidence += 0.02

                for obj_index, obj in enumerate(objects):
                    if not obj:
                        continue
                    rows.append(
                        self._candidate(
                            subject,
                            relation,
                            obj,
                            max(0.45, min(0.82, confidence - 0.02 * obj_index)),
                            sentence,
                            tuple_style=True,
                        )
                    )
        return rows

    @staticmethod
    def _candidate(
        subject: str,
        relation: str,
        obj: str,
        confidence: float,
        sentence: str,
        *,
        tuple_style: bool = False,
    ) -> TripleCandidate:
        subject = _clean_phrase(subject)
        relation = normalize_relation(relation)
        obj = _clean_phrase(obj)
        metadata = {"tuple_style": tuple_style}
        return TripleCandidate(
            subject=subject,
            relation=relation,
            object=obj,
            extraction_confidence=max(0.0, min(1.0, confidence)),
            extractor="structured",
            sentence=sentence,
            metadata=metadata,
        )


def _split_sentence_chunks(sentence: str) -> list[str]:
    parts = re.split(r"\s*;\s*|\s*,\s+(?=(?:and|but|which|who|while)\b)", sentence)
    out = []
    for part in parts:
        cleaned = " ".join(str(part or "").split())
        if cleaned:
            out.append(cleaned)
    return out or [sentence]


def _extract_main_subject(sentence: str) -> str:
    tokens = _tokenize(sentence)
    lower = [tok.lower() for tok in tokens]
    for index, token in enumerate(lower):
        if token in VERB_CUES or _looks_like_verb(token):
            return _extract_subject(tokens[:index], mode="default")
    return ""


def _extract_subject(left_tokens: list[str], *, mode: str) -> str:
    if not left_tokens:
        return ""
    tokens = list(left_tokens)
    lower = [tok.lower() for tok in tokens]
    if tokens and lower[-1] in PRONOUNS and len(tokens) <= 4:
        return _clean_phrase(tokens[-1])
    start = 0
    for idx, tok in enumerate(lower):
        if tok in BOUNDARY_TOKENS or tok in {"that", "which", "who", "whom"}:
            start = idx + 1
    candidate_tokens = tokens[start:]
    if candidate_tokens and candidate_tokens[-1].lower() in PRONOUNS and len(candidate_tokens) <= 5:
        candidate_tokens = [candidate_tokens[-1]]
    if len(candidate_tokens) >= 3 and candidate_tokens[0].lower() in {"a", "an", "the"} and candidate_tokens[-1].lower() in PRONOUNS:
        candidate_tokens = [candidate_tokens[-1]]
    while candidate_tokens and candidate_tokens[-1].lower() in PASSIVE_AUX:
        candidate_tokens = candidate_tokens[:-1]
    candidate = _clean_phrase(" ".join(candidate_tokens))
    if mode == "lsoie_explicit_v1" and candidate.lower().startswith("it "):
        return candidate
    if not candidate and len(tokens) >= 2:
        candidate = _clean_phrase(" ".join(tokens[-2:]))
    return candidate


def _extract_objects(right_tokens: list[str], *, mode: str) -> list[str]:
    if not right_tokens:
        return []
    joined = " ".join(right_tokens)
    segments: list[str] = []

    if mode in {"oie_coverage_v1", "carb_balanced_v1"}:
        coord_segments = _split_coordination(joined)
        if len(coord_segments) > 1:
            for seg in coord_segments:
                cleaned = _clean_phrase(seg)
                if cleaned:
                    segments.append(cleaned)

    primary = _extract_primary_object(joined)
    if primary:
        segments.append(primary)

    for prep in ("in", "on", "at", "by", "as", "with", "for", "from", "to", "during", "after", "before"):
        for seg in _extract_prep_segments(joined, prep):
            if mode == "carb_balanced_v1" and prep in {"during", "after", "before"} and len(seg.split()) > 6:
                continue
            segments.append(seg)

    deduped = []
    seen = set()
    for seg in segments:
        key = normalize_relation(seg.replace(" ", "_"))
        if seg and key not in seen:
            seen.add(key)
            deduped.append(seg)
    return deduped[:4]


def _extract_primary_object(text: str) -> str:
    if not text:
        return ""
    tokens = text.split()
    if not tokens:
        return ""
    end = len(tokens)
    for idx, tok in enumerate(tokens):
        low = tok.lower().strip(",.;")
        if low in BOUNDARY_TOKENS or low in {"who", "which", "that", "while", "because", "although", "though"}:
            end = idx
            break
    core = _clean_phrase(" ".join(tokens[:end]))
    return _trim_trailing_adjuncts(core)


def _extract_prep_segments(text: str, prep: str) -> list[str]:
    out = []
    pattern = rf"\b{prep}\s+(?P<object>[^,.;]+)"
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        segment = _clean_phrase(f"{prep} {match.group('object')}")
        if segment:
            out.append(segment)
    return out


def _split_coordination(text: str) -> list[str]:
    parts = [part.strip(" ,.;") for part in re.split(r"\s+\band\b\s+|\s*,\s*", text) if part.strip(" ,.;")]
    if len(parts) <= 1:
        return []
    return [part for part in parts if 0 < len(part.split()) <= 8]


def _collect_relation_tokens(tokens: list[str], lower: list[str], index: int, *, mode: str) -> list[str]:
    relation_tokens = [tokens[index]]
    next_index = index + 1

    if index > 0 and lower[index - 1] in PASSIVE_AUX and mode in {"oie_coverage_v1", "carb_balanced_v1"}:
        relation_tokens.insert(0, tokens[index - 1])

    if next_index < len(tokens) and lower[next_index] in PHRASAL_PARTICLES:
        relation_tokens.append(tokens[next_index])
        next_index += 1

    if next_index < len(tokens) and lower[next_index] in RELATION_PREP_TOKENS:
        if mode in {"oie_coverage_v1", "carb_balanced_v1"} or lower[index] in CONTROL_VERBS or len(relation_tokens) > 1:
            relation_tokens.append(tokens[next_index])
    return relation_tokens


def _extract_infinitive_relation(text: str, *, mode: str) -> tuple[str, str]:
    cleaned = _clean_phrase(text)
    if not cleaned:
        return "", ""
    parts = cleaned.split()
    if not parts:
        return "", ""
    first = parts[0].lower()
    if first == "to" and len(parts) >= 2:
        relation = _normalize_relation_token(parts[1])
        obj = _clean_phrase(" ".join(parts[2:]))
        if mode == "carb_balanced_v1" and len(obj.split()) > 8:
            return "", ""
        return relation, obj
    relation = _normalize_relation_token(parts[0])
    obj = _clean_phrase(" ".join(parts[1:]))
    return relation, obj


def _normalize_relation_token(value: str) -> str:
    token = str(value or "").strip()
    token = re.sub(r"^(?:is|are|was|were|has been|had been|be)\s+", "", token, flags=re.IGNORECASE)
    return normalize_relation(token)


def _clean_phrase(text: str) -> str:
    phrase = re.sub(r"\s+", " ", str(text or "").strip(" ,.;:"))
    tokens = phrase.split()
    while tokens and tokens[0].lower() in STOP_TOKENS:
        tokens = tokens[1:]
    while tokens and tokens[-1].lower() in STOP_TOKENS:
        tokens = tokens[:-1]
    phrase = " ".join(tokens).strip()
    phrase = phrase.replace(" ,", ",").replace(" .", ".")
    phrase = phrase.replace(" 's", "'s")
    phrase = phrase.replace(" %", " %")
    return phrase


def _looks_like_verb(token: str) -> bool:
    if not token:
        return False
    low = token.lower()
    if low in IRREGULAR_VERBS or low in VERB_CUES:
        return True
    if low.endswith("ing") or low.endswith("ed"):
        return len(low) >= 5
    if low.endswith("es"):
        base = low[:-2]
        return len(low) >= 4 and base in VERB_BASES
    if low.endswith("s"):
        base = low[:-1]
        return len(low) >= 4 and base in VERB_BASES
    return False


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text or ""))


def _trim_trailing_adjuncts(text: str) -> str:
    tokens = text.split()
    if len(tokens) <= 4:
        return _clean_phrase(text)
    cut = len(tokens)
    for idx in range(len(tokens) - 1, 2, -1):
        token = tokens[idx].lower()
        prev = tokens[idx - 1].lower()
        if prev in TRAILING_ADJUNCT_PREPS and (
            re.fullmatch(r"\d{4}", token)
            or token.isdigit()
            or token in TIME_WORDS
        ):
            cut = idx - 1
            continue
        if prev == "of" and idx >= 2 and tokens[idx - 2].lower() == "age":
            cut = idx - 2
    return _clean_phrase(" ".join(tokens[:cut]))


def _is_plausible_candidate(candidate: TripleCandidate) -> bool:
    relation = normalize_relation(candidate.relation)
    if not relation or relation in {"s", "'s", "re", "ve", "ll"}:
        return False
    rel_tokens = relation.replace("_", " ").split()
    if not any(_looks_like_verb(tok) or tok in {"according", "is", "are", "was", "were", "has", "had"} for tok in rel_tokens):
        return False

    subject_tokens = candidate.subject.split()
    object_tokens = candidate.object.split()
    if not subject_tokens or not object_tokens:
        return False
    if len(subject_tokens) > 12 or len(object_tokens) > 18:
        return False
    if subject_tokens[-1].lower() in PASSIVE_AUX:
        return False
    if subject_tokens[-1].lower() in {"who", "which", "that", "whom"}:
        return False
    if len(subject_tokens) <= 2 and all(re.fullmatch(r"[\d.]+|%", tok) for tok in subject_tokens):
        return False
    if len(object_tokens) == 1:
        token = object_tokens[0]
        low = token.lower()
        if low not in {"democrat", "republican"} and token[:1].islower() and not any(ch.isdigit() for ch in token):
            return False
    if subject_tokens[-1].lower() in PRONOUNS and len(subject_tokens) > 1:
        return False
    return True
