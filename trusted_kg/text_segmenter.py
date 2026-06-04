from __future__ import annotations

import re


ABBREVIATIONS = (
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "Prof.",
    "Inc.",
    "Co.",
    "Corp.",
    "Ltd.",
    "St.",
    "Mt.",
    "Jr.",
    "Sr.",
    "vs.",
)
PROTECTED_DOT = "<prd>"


class TextSegmenter:
    def split_sentences(self, text: str) -> list[str]:
        cleaned = " ".join(str(text or "").split())
        if not cleaned:
            return []
        protected = cleaned
        for abbr in ABBREVIATIONS:
            protected = protected.replace(abbr, abbr.replace(".", PROTECTED_DOT))
        protected = re.sub(r"\b([A-Z])\.(?=[A-Z]\.)", rf"\1{PROTECTED_DOT}", protected)
        protected = re.sub(r"\b([A-Z])\.(?=\s+[A-Z][a-z])", rf"\1{PROTECTED_DOT}", protected)
        sentences = [
            s.replace(PROTECTED_DOT, ".").strip()
            for s in re.split(r"(?<=[.!?])\s+", protected)
            if s.strip()
        ]
        return sentences if sentences else [cleaned]

    def split_clauses(self, sentence: str) -> list[str]:
        cleaned = " ".join(str(sentence or "").split())
        if not cleaned:
            return []
        clauses = [c.strip(" ,;") for c in re.split(r"\s*(?:,|;|\band\b|\bbut\b|\bwhile\b)\s*", cleaned) if c.strip()]
        return clauses if clauses else [cleaned]
