from __future__ import annotations

import re
from typing import Iterable

from ..types import TripleCandidate, normalize_relation


class RuleExtractor:
    """
    High precision / low recall extractor.
    Focuses on numeric/date/explicit patterns and avoids aggressive guesses.
    """

    def __init__(self):
        self._patterns: list[tuple[re.Pattern, str, int, int, float]] = [
            (
                re.compile(
                    r"([A-Z][\w\.\- ]+?)\s+was born in\s+([A-Z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Z])|[,.]|$)",
                    flags=re.IGNORECASE,
                ),
                "birth_place",
                1,
                2,
                0.93,
            ),
            (
                re.compile(
                    r"([A-Z][\w\.\- ]+?)\s+is the capital of\s+([A-Z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Z])|[,.]|$)",
                    flags=re.IGNORECASE,
                ),
                "capital_of",
                1,
                2,
                0.95,
            ),
            (
                re.compile(
                    r"([A-Z][\w\.\- ]+?)\s+is the CEO of\s+([A-Z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Z])|[,.]|$)",
                    flags=re.IGNORECASE,
                ),
                "ceo_of",
                1,
                2,
                0.92,
            ),
            (
                re.compile(
                    r"([A-Z][\w\.\- ]+?)\s+founded\s+([A-Z][\w\.\- ]+?)(?:\s+in\s+\d{4})?(?=(?:\s+and\s+[A-Z])|[,.]|$)",
                    flags=re.IGNORECASE,
                ),
                "founder_of",
                1,
                2,
                0.9,
            ),
            (
                re.compile(
                    r"([A-Z][\w,\.\- ]+?)\s+is served by\s+(?:the\s+)?([A-Z][\w,\.\- ]+?)(?=(?:\s+and\s+[A-Z])|[,.]|$)",
                    flags=re.IGNORECASE,
                ),
                "city_served",
                2,
                1,
                0.9,
            ),
            (
                re.compile(
                    r"([A-Z][\w\.\- ]+?)\s+was founded in\s+(\d{4})(?=(?:\s+and\s+[A-Z])|[,.]|$)",
                    flags=re.IGNORECASE,
                ),
                "founded_year",
                1,
                2,
                0.94,
            ),
            (
                re.compile(
                    r"([A-Z][\w\.\- ]+?)\s+was released in\s+(\d{4})(?=(?:\s+and\s+[A-Z])|[,.]|$)",
                    flags=re.IGNORECASE,
                ),
                "release_year",
                1,
                2,
                0.91,
            ),
        ]

    def extract(self, sentences: Iterable[str]) -> list[TripleCandidate]:
        triples: list[TripleCandidate] = []
        seen = set()
        for sentence in sentences:
            for pattern, relation, head_idx, tail_idx, confidence in self._patterns:
                for match in pattern.finditer(sentence):
                    subject = match.group(head_idx).strip(" ,.;")
                    obj = match.group(tail_idx).strip(" ,.;")
                    if not subject or not obj:
                        continue
                    item = TripleCandidate(
                        subject=subject,
                        relation=normalize_relation(relation),
                        object=obj,
                        extraction_confidence=confidence,
                        extractor="rule",
                        sentence=sentence,
                    )
                    key = item.key()
                    if key in seen:
                        continue
                    seen.add(key)
                    triples.append(item)
        return triples
