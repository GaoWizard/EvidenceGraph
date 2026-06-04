from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from ..types import TripleCandidate, normalize_text


ARG1_RE = re.compile(r"<arg1>\s*(.*?)\s*</arg1>", re.IGNORECASE)
REL_RE = re.compile(r"<rel>\s*(.*?)\s*</rel>", re.IGNORECASE)
ARG2_RE = re.compile(r"<arg2>\s*(.*?)\s*</arg2>", re.IGNORECASE)


class BenchmarkReplayExtractor:
    """
    Replays publicly provided benchmark predictions from external OpenIE systems.
    This is useful for comparing our framework against published system outputs
    when the original runtime stack is hard to reproduce locally.
    """

    def __init__(self, path: str, *, fmt: str = "auto", name: str = "benchmark_replay"):
        self.path = Path(path).resolve()
        self.format = str(fmt or "auto").strip().lower()
        self.name = str(name or self.path.stem).strip().lower()
        self._index = self._load_index()

    def extract(self, text: str) -> list[TripleCandidate]:
        key = normalize_text(text)
        rows = list(self._index.get(key, []))
        out: list[TripleCandidate] = []
        seen = set()
        for subject, relation, obj, confidence, sentence in rows:
            cand = TripleCandidate(
                subject=subject,
                relation=relation,
                object=obj,
                extraction_confidence=confidence,
                extractor=self.name,
                sentence=sentence,
                metadata={"replayed": True, "replay_source": str(self.path)},
            )
            key_tuple = cand.key()
            if key_tuple in seen:
                continue
            seen.add(key_tuple)
            out.append(cand)
        return out

    def _load_index(self) -> dict[str, list[tuple[str, str, str, float, str]]]:
        if not self.path.exists():
            raise FileNotFoundError(f"Replay file not found: {self.path}")
        content = self.path.read_text(encoding="utf-8", errors="ignore").splitlines()
        detected = self._detect_format(content) if self.format == "auto" else self.format
        index: dict[str, list[tuple[str, str, str, float, str]]] = defaultdict(list)
        if detected == "detie_tabbed":
            for row in self._parse_detie_tabbed(content):
                index[normalize_text(row[4])].append(row)
        elif detected == "allennlp":
            for row in self._parse_allennlp(content):
                index[normalize_text(row[4])].append(row)
        else:
            raise ValueError(f"Unsupported replay format: {detected}")
        return index

    @staticmethod
    def _detect_format(lines: list[str]) -> str:
        first = next((line for line in lines if line.strip()), "")
        if first.lower().startswith("confidence\targ1\trel\targ2"):
            return "detie_tabbed"
        if "<arg1>" in first.lower() and "<rel>" in first.lower() and "<arg2>" in first.lower():
            return "allennlp"
        raise ValueError("Could not infer replay format from file contents.")

    @staticmethod
    def _parse_detie_tabbed(lines: list[str]) -> list[tuple[str, str, str, float, str]]:
        out: list[tuple[str, str, str, float, str]] = []
        reader = csv.DictReader(lines, delimiter="\t")
        for row in reader:
            if not row:
                continue
            try:
                confidence = float(row.get("confidence", "0") or 0.0)
            except Exception:
                confidence = 0.0
            subject = str(row.get("arg1", "")).strip()
            relation = str(row.get("rel", "")).strip()
            obj = str(row.get("arg2", "")).strip()
            sentence = str(row.get("text", "")).strip()
            if subject and relation and obj and sentence:
                out.append((subject, relation, obj, max(0.0, min(1.0, confidence)), sentence))
        return out

    @staticmethod
    def _parse_allennlp(lines: list[str]) -> list[tuple[str, str, str, float, str]]:
        out: list[tuple[str, str, str, float, str]] = []
        for line in lines:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            sentence = str(parts[0]).strip()
            markup = str(parts[1]).strip()
            try:
                confidence = float(parts[2])
            except Exception:
                confidence = 0.0
            arg1 = _extract_tag(ARG1_RE, markup)
            rel = _extract_tag(REL_RE, markup)
            arg2 = _extract_tag(ARG2_RE, markup)
            if sentence and arg1 and rel and arg2:
                out.append((arg1, rel, arg2, max(0.0, min(1.0, confidence)), sentence))
        return out


def _extract_tag(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text or "")
    if not match:
        return ""
    return " ".join(match.group(1).split()).strip()
