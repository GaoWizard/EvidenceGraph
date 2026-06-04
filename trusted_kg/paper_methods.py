from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from .config import LLMConfig, PROJECT_ROOT, get_logger
from .llm_chat import CachedChatLLM, safe_json_load
from .text_segmenter import TextSegmenter
from .types import TripleCandidate, normalize_relation, normalize_text

logger = get_logger("PaperMethods")

GENERIC_RELATIONS = {"is", "are", "was", "were", "has", "have", "had", "with", "in", "of"}
SUBORDINATE_CUES = (" which ", " who ", " whom ", " whose ", " that ", " because ", " although ", " while ", " when ")
COORDINATION_CUES = (" and ", " but ", " or ", ";")


@dataclass
class MethodContext:
    dataset: str


class CoDeKGMethod:
    def __init__(self, config: LLMConfig):
        self.config = config
        self.segmenter = TextSegmenter()
        self.coref_llm = CachedChatLLM(config, namespace="paper_codekg_coref")
        self.simplify_llm = CachedChatLLM(config, namespace="paper_codekg_simplify")
        self.extract_llm = CachedChatLLM(config, namespace="paper_codekg_extract")

    def predict_samples(self, samples: list) -> list[list[TripleCandidate]]:
        return [self.predict_text(sample.text) for sample in samples]

    def predict_text(self, text: str) -> list[TripleCandidate]:
        resolved = self._resolve_coref(text)
        simple_sentences: list[str] = []
        for sentence in self.segmenter.split_sentences(resolved):
            sentence_type = _classify_sentence_type(sentence)
            if sentence_type == "simple":
                simple_sentences.append(sentence)
            else:
                simple_sentences.extend(self._simplify_sentence(sentence, sentence_type))
        if not simple_sentences:
            simple_sentences = self.segmenter.split_sentences(resolved)
        out: list[TripleCandidate] = []
        seen = set()
        for sentence in simple_sentences:
            for subject, relation, obj in self._extract_triples(sentence):
                candidate = TripleCandidate(
                    subject=subject,
                    relation=normalize_relation(relation),
                    object=obj,
                    extraction_confidence=_confidence_from_text(sentence, subject, relation, obj, base=0.73),
                    extractor="codekg",
                    sentence=sentence,
                    metadata={"paper_method": "codekg"},
                )
                key = candidate.key()
                if key in seen:
                    continue
                seen.add(key)
                out.append(candidate)
        return out

    def _resolve_coref(self, text: str) -> str:
        if not re.search(r"\b(he|she|they|it|his|her|their|its|this|that|these|those)\b", str(text), flags=re.IGNORECASE):
            return " ".join(str(text or "").split())
        system_prompt = (
            "You are a coreference resolution agent for knowledge graph construction.\n"
            "Rewrite the text by replacing pronouns and repeated nominal mentions with their antecedents only when unambiguous.\n"
            "Do not add or delete facts.\n"
            "Return JSON only: {\"resolved_text\": str}."
        )
        raw = self.coref_llm.complete(system_prompt=system_prompt, user_prompt=text, temperature=0.0, max_tokens=900)
        payload = safe_json_load(raw)
        if isinstance(payload, dict):
            resolved = " ".join(str(payload.get("resolved_text", "")).split()).strip()
            if resolved:
                return resolved
        return " ".join(str(text or "").split())

    def _simplify_sentence(self, sentence: str, sentence_type: str) -> list[str]:
        prompts = {
            "compound": (
                "Split the compound sentence into standalone simple factual sentences.\n"
                "Output only lines in the form `S1 -> ...`.",
                sentence,
            ),
            "complex": (
                "Split the complex sentence into standalone simple factual sentences.\n"
                "Output only lines in the form `S1 -> ...`.",
                sentence,
            ),
            "compound_complex": (
                "Split the compound-complex sentence into standalone simple factual sentences.\n"
                "Output only lines in the form `S1 -> ...`.",
                sentence,
            ),
        }
        system_prompt, user_prompt = prompts[sentence_type]
        raw = self.simplify_llm.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=1000,
        )
        outputs = []
        for line in raw.splitlines():
            match = re.match(r"\s*S\d+\s*->\s*(.+?)\s*$", line)
            if match:
                outputs.append(" ".join(match.group(1).split()))
        return outputs or [sentence]

    def _extract_triples(self, sentence: str) -> list[tuple[str, str, str]]:
        system_prompt = (
            "You extract knowledge-graph triples from one simple sentence.\n"
            "Return JSON array only. Each item must be "
            "{\"subject\": str, \"relation\": str, \"object\": str}.\n"
            "Keep all explicit factual relations in the sentence."
        )
        raw = self.extract_llm.complete(
            system_prompt=system_prompt,
            user_prompt=sentence,
            temperature=0.0,
            max_tokens=700,
        )
        payload = safe_json_load(raw)
        rows = _triples_from_payload(payload)
        return rows or _triples_from_jsonish_text(raw)


class EDCMethod:
    def __init__(self, config: LLMConfig, *, dataset: str):
        self.config = config
        self.dataset = str(dataset or "").strip().lower()
        self.llm = CachedChatLLM(config, namespace=f"paper_edc_{self.dataset or 'default'}")
        self.template, self.examples = self._load_prompt_materials()

    def predict_samples(self, samples: list) -> list[list[TripleCandidate]]:
        return [self.predict_text(sample.text) for sample in samples]

    def predict_text(self, text: str) -> list[TripleCandidate]:
        prompt = self.template.format(few_shot_examples=self.examples, input_text=text, entities_hint="", relations_hint="")
        raw = self.llm.complete(
            system_prompt="Follow the instruction exactly and output only triplets.",
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=900,
        )
        payload = safe_json_load(raw)
        rows = _triples_from_payload(payload)
        if not rows:
            rows = _triples_from_list_text(raw)
        out: list[TripleCandidate] = []
        seen = set()
        for subject, relation, obj in rows:
            candidate = TripleCandidate(
                subject=subject,
                relation=normalize_relation(relation),
                object=obj,
                extraction_confidence=_confidence_from_text(text, subject, relation, obj, base=0.7),
                extractor="edc",
                sentence=text,
                metadata={"paper_method": "edc"},
            )
            key = candidate.key()
            if key in seen:
                continue
            seen.add(key)
            out.append(candidate)
        return out

    def _load_prompt_materials(self) -> tuple[str, str]:
        root = PROJECT_ROOT / "external_models" / "edc"
        prompt_path = root / "prompt_templates" / "oie_template.txt"
        if prompt_path.exists():
            prompt_template = prompt_path.read_text(encoding="utf-8", errors="ignore")
        else:
            logger.warning("EDC prompt materials not found at %s; using built-in fallback prompt.", root)
            prompt_template = (
                "Extract knowledge graph triplets from the input text.\n"
                "{few_shot_examples}\n"
                "Input: {input_text}\n"
                "Return JSON only: "
                "[{\"subject\": str, \"relation\": str, \"object\": str}]."
            )
        dataset_name = "webnlg" if self.dataset == "webnlg" else "example"
        example_path = root / "few_shot_examples" / dataset_name / "oie_few_shot_examples.txt"
        if not example_path.exists():
            example_path = root / "few_shot_examples" / "example" / "oie_few_shot_examples.txt"
        if example_path.exists():
            examples = example_path.read_text(encoding="utf-8", errors="ignore")
        else:
            examples = ""
        return prompt_template, examples


def _classify_sentence_type(sentence: str) -> str:
    text = f" {normalize_text(sentence)} "
    has_subordinate = any(cue in text for cue in SUBORDINATE_CUES)
    has_coordination = any(cue in text for cue in COORDINATION_CUES)
    if has_subordinate and has_coordination:
        return "compound_complex"
    if has_subordinate:
        return "complex"
    if has_coordination:
        return "compound"
    return "simple"


def _triples_from_payload(payload: Any) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                subject = str(item.get("subject", item.get("Entity 1", ""))).strip()
                relation = str(item.get("relation", item.get("Relationship", ""))).strip()
                obj = str(item.get("object", item.get("Entity 2", ""))).strip()
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                subject = str(item[0]).strip()
                relation = str(item[1]).strip()
                obj = str(item[2]).strip()
            else:
                continue
            if subject and relation and obj:
                rows.append((subject, relation, obj))
    return rows


def _triples_from_jsonish_text(text: str) -> list[tuple[str, str, str]]:
    rows = []
    pattern = re.compile(
        r'"subject"\s*:\s*"([^"]+)"[\s\S]*?"relation"\s*:\s*"([^"]+)"[\s\S]*?"object"\s*:\s*"([^"]+)"',
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(str(text or "")):
        rows.append((match.group(1).strip(), match.group(2).strip(), match.group(3).strip()))
    return rows


def _triples_from_list_text(text: str) -> list[tuple[str, str, str]]:
    rows = []
    pattern = re.compile(r"\[\s*'([^']+)'\s*,\s*'([^']+)'\s*,\s*'([^']+)'\s*\]")
    for match in pattern.finditer(str(text or "")):
        rows.append((match.group(1).strip(), match.group(2).strip(), match.group(3).strip()))
    return rows


def _confidence_from_text(text: str, subject: str, relation: str, obj: str, *, base: float) -> float:
    lowered = normalize_text(text)
    confidence = float(base)
    if normalize_text(subject) and normalize_text(subject) in lowered:
        confidence += 0.06
    if normalize_text(obj) and normalize_text(obj) in lowered:
        confidence += 0.06
    if len(normalize_relation(relation).split("_")) >= 2:
        confidence += 0.04
    if normalize_relation(relation) in GENERIC_RELATIONS:
        confidence -= 0.08
    if len(subject.split()) >= 5 or len(obj.split()) >= 7:
        confidence -= 0.05
    return max(0.2, min(0.95, confidence))
