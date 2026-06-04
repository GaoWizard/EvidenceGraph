from __future__ import annotations

import json
from pathlib import Path
import re
from collections import defaultdict
from typing import Any

from ..config import LLMConfig, get_logger, stable_cache_key
from ..types import TripleCandidate, normalize_relation

logger = get_logger("LLMExtractor")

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
    "founded",
    "served",
    "serve",
    "includes",
    "include",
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
}
PREP_TOKENS = {"in", "on", "at", "of", "for", "to", "with", "from", "by", "as"}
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


class LLMExtractor:
    """
    Medium precision / high recall extractor.
    Designed for semantic/generalized extraction with optional self-consistency sampling.
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.mode = str(config.mode or "mock").strip().lower()
        self.client = None
        self.cache_enabled = bool(getattr(config, "cache_enabled", True))
        self.cache_dir = Path(getattr(config, "cache_dir", "results/llm_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.mode == "api" and config.api_key:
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
            logger.warning("openai package unavailable, fallback to mock mode.")
            return None
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        try:
            return OpenAI(**kwargs)
        except Exception as exc:
            logger.warning("OpenAI client init failed (%s), fallback to mock mode.", exc)
            return None

    def extract(self, sentences: list[str]) -> list[TripleCandidate]:
        per_key: dict[tuple[str, str, str], list[TripleCandidate]] = defaultdict(list)
        sample_num = max(1, int(self.config.self_consistency_samples))
        for sentence in sentences:
            candidates = []
            for sample_idx in range(sample_num):
                candidates.extend(self._sample_once(sentence, sample_idx=sample_idx, sample_num=sample_num))
            for item in candidates:
                per_key[item.key()].append(item)

        merged: list[TripleCandidate] = []
        for _, bucket in per_key.items():
            best = max(bucket, key=lambda x: x.extraction_confidence)
            agreement = len(bucket) / sample_num if sample_num else 1.0
            variance = _score_variance([x.extraction_confidence for x in bucket])
            best.metadata["llm_self_consistency"] = agreement
            best.metadata["llm_score_variance"] = variance
            # High agreement boosts confidence slightly.
            boosted = 0.85 * best.extraction_confidence + 0.15 * agreement
            best.extraction_confidence = max(0.0, min(1.0, boosted))
            merged.append(best)
        return merged

    def _sample_once(self, sentence: str, *, sample_idx: int = 0, sample_num: int = 1) -> list[TripleCandidate]:
        if self.mode == "api" and self.client is not None:
            triples = self._api_extract(sentence, sample_idx=sample_idx, sample_num=sample_num)
            if self.config.complex_prompt_enabled and self._is_complex_sentence(sentence):
                extra = self._api_extract_complex(sentence, sample_idx=sample_idx, sample_num=sample_num)
                if extra:
                    triples = self._merge_prompt_outputs(triples, extra)
            if triples:
                return triples
        return self._mock_extract(sentence)

    def _api_extract(self, sentence: str, *, sample_idx: int = 0, sample_num: int = 1) -> list[TripleCandidate]:
        system_prompt = self._base_system_prompt()
        return self._api_extract_with_prompt(
            sentence=sentence,
            system_prompt=system_prompt,
            sample_idx=sample_idx,
            sample_num=sample_num,
            confidence_scale=1.0,
        )

    def _api_extract_complex(self, sentence: str, *, sample_idx: int = 0, sample_num: int = 1) -> list[TripleCandidate]:
        system_prompt = (
            "You are an Open IE extractor for complex sentences. "
            "Decompose the sentence into minimal factual triples. "
            "Use core subject and core object spans. "
            "Ignore loose temporal or attribution modifiers unless they are essential to the fact. "
            "Split coordination and apposition into separate facts when explicitly stated. "
            "Return JSON array only. Format: "
            "{\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}."
        )
        return self._api_extract_with_prompt(
            sentence=sentence,
            system_prompt=system_prompt,
            sample_idx=sample_idx,
            sample_num=sample_num,
            confidence_scale=0.94,
        )

    def _api_extract_with_prompt(
        self,
        *,
        sentence: str,
        system_prompt: str,
        sample_idx: int,
        sample_num: int,
        confidence_scale: float,
    ) -> list[TripleCandidate]:
        effective_temperature = self.config.temperature
        if sample_num > 1 and effective_temperature <= 0.0:
            effective_temperature = 0.0 if sample_idx == 0 else 0.35
        cache_path = self._cache_path(
            system_prompt,
            sentence,
            temperature=effective_temperature,
            sample_idx=sample_idx if sample_num > 1 else 0,
        )
        cached = self._load_cache(cache_path)
        if cached is not None:
            return self._rows_to_candidates(cached, sentence, confidence_scale=confidence_scale)
        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": sentence},
                ],
                temperature=effective_temperature,
                max_tokens=self.config.max_tokens,
            )
            content = (response.choices[0].message.content or "").strip()
            data = _safe_json_load(content)
            if not isinstance(data, list):
                self._save_cache(cache_path, [])
                return []
            self._save_cache(cache_path, data)
            return self._rows_to_candidates(data, sentence, confidence_scale=confidence_scale)
        except Exception as exc:
            self._save_cache(cache_path, [])
            logger.warning("LLM API extraction failed (%s), fallback to mock for this sentence.", exc)
            return []

    def _rows_to_candidates(
        self,
        data: list[Any],
        sentence: str,
        *,
        confidence_scale: float = 1.0,
    ) -> list[TripleCandidate]:
        out = []
        for row in data:
            if not isinstance(row, dict):
                continue
            subject = str(row.get("subject", "")).strip()
            relation = normalize_relation(row.get("relation", ""))
            obj = str(row.get("object", "")).strip()
            try:
                conf = float(row.get("confidence", 0.7))
            except Exception:
                conf = 0.7
            conf = max(0.0, min(1.0, conf * confidence_scale))
            if not subject or not relation or not obj:
                continue
            out.append(
                TripleCandidate(
                    subject=subject,
                    relation=relation,
                    object=obj,
                    extraction_confidence=conf,
                    extractor="llm",
                    sentence=sentence,
                )
            )
        return out

    @staticmethod
    def _is_complex_sentence(sentence: str) -> bool:
        text = str(sentence or "").strip()
        if not text:
            return False
        token_count = len(re.findall(r"[A-Za-z0-9'\-]+", text))
        if token_count >= 20:
            return True
        lowered = text.lower()
        cues = [",", ";", " which ", " who ", " that ", " while ", " because ", " although "]
        if any(cue in lowered for cue in cues):
            return True
        if lowered.count(" and ") >= 2:
            return True
        return False

    @staticmethod
    def _merge_prompt_outputs(
        primary: list[TripleCandidate],
        extra: list[TripleCandidate],
    ) -> list[TripleCandidate]:
        buckets: dict[tuple[str, str, str], TripleCandidate] = {}
        for item in primary + extra:
            key = item.key()
            prev = buckets.get(key)
            if prev is None or item.extraction_confidence > prev.extraction_confidence:
                buckets[key] = item
        return list(buckets.values())

    def _base_system_prompt(self) -> str:
        variant = str(getattr(self.config, "prompt_variant", "default") or "default").strip().lower()
        schema_hint_suffix = self._schema_hint_suffix()
        if variant == "webnlg_edc_v1":
            return (
                "You are an OpenIE extractor for schema-rich KG construction.\n"
                "Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Prefer compact, schema-like relation labels when the sentence makes the relation explicit, such as location, architect, born_in, died_in, manager, league, country, address, current_tenants.\n"
                "2. Copy entity spans faithfully, but normalize obvious underscores/spaces only when needed for readability.\n"
                "3. Split coordinated facts into separate triples.\n"
                "4. If a sentence states an attribute value, use the entity as subject and the attribute label as relation.\n"
                "5. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: The location of Trane is Swords, Dublin.\n"
                "Example output: "
                "["
                "{\"subject\":\"Trane\",\"relation\":\"location\",\"object\":\"Swords, Dublin\",\"confidence\":0.95}"
                "]\n"
                "Example sentence: The 17068.8 millimeter long ALCO RS-3 has a diesel-electric transmission.\n"
                "Example output: "
                "["
                "{\"subject\":\"ALCO RS-3\",\"relation\":\"power_type\",\"object\":\"diesel-electric transmission\",\"confidence\":0.9},"
                "{\"subject\":\"ALCO RS-3\",\"relation\":\"length\",\"object\":\"17068.8 millimetres\",\"confidence\":0.88}"
                "]\n"
                "Example sentence: Alan B. Miller Hall, in Virginia, USA, was designed by Robert A.M. Stern. The address of the hall is 101 Ukrop Way and the current tenants are the Mason School of Business.\n"
                "Example output: "
                "["
                "{\"subject\":\"Alan B. Miller Hall\",\"relation\":\"architect\",\"object\":\"Robert A.M. Stern\",\"confidence\":0.93},"
                "{\"subject\":\"Alan B. Miller Hall\",\"relation\":\"address\",\"object\":\"101 Ukrop Way\",\"confidence\":0.9},"
                "{\"subject\":\"Alan B. Miller Hall\",\"relation\":\"current_tenants\",\"object\":\"Mason School of Business\",\"confidence\":0.9},"
                "{\"subject\":\"Alan B. Miller Hall\",\"relation\":\"location\",\"object\":\"Virginia, USA\",\"confidence\":0.86}"
                "]\n"
                "Example sentence: Liselotte Grschebina was born in Karlsruhe and died in Israel.\n"
                "Example output: "
                "["
                "{\"subject\":\"Liselotte Grschebina\",\"relation\":\"born_in\",\"object\":\"Karlsruhe\",\"confidence\":0.95},"
                "{\"subject\":\"Liselotte Grschebina\",\"relation\":\"died_in\",\"object\":\"Israel\",\"confidence\":0.95}"
                "]"
            ) + schema_hint_suffix
        if variant == "carb_core_oneshot_v1":
            return (
                "You are an Open IE extractor. Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Use spans copied from the sentence whenever possible.\n"
                "2. Keep the core subject and core object; do not include loose time, source, or discourse modifiers unless they are essential.\n"
                "3. Split coordinated facts into separate triples.\n"
                "4. Split apposition and possessive constructions when they state explicit facts.\n"
                "5. If a later coordinated clause uses only a pronoun for a previously named entity in the same sentence, repeat the named entity in the triple when the reference is obvious.\n"
                "6. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Fraser & Neave, which also has interests in packaging, beer and dairy products, holds the Coke licenses for Malaysia and Brunei.\n"
                "Example output: "
                "["
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"packaging\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"beer\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"dairy products\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Malaysia\",\"confidence\":0.9},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Brunei\",\"confidence\":0.9}"
                "]"
            )
        if variant == "generic_oneshot_v1":
            return (
                "You are an Open IE extractor. Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Copy subject, relation, and object spans faithfully from the sentence whenever possible.\n"
                "2. Split coordinated facts into separate triples.\n"
                "3. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Albert Einstein was born in Ulm and worked at the Swiss Patent Office.\n"
                "Example output: "
                "["
                "{\"subject\":\"Albert Einstein\",\"relation\":\"was born in\",\"object\":\"Ulm\",\"confidence\":0.95},"
                "{\"subject\":\"Albert Einstein\",\"relation\":\"worked at\",\"object\":\"the Swiss Patent Office\",\"confidence\":0.93}"
                "]"
            ) + schema_hint_suffix
        if variant == "carb_core_v1":
            return (
                "You are an Open IE extractor. Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Use spans copied from the sentence whenever possible.\n"
                "2. Keep the core subject and core object; do not include loose time, source, or discourse modifiers unless they are essential.\n"
                "3. Split coordinated facts into separate triples.\n"
                "4. Split apposition and possessive constructions when they state explicit facts.\n"
                "5. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Fraser & Neave, which also has interests in packaging, beer and dairy products, holds the Coke licenses for Malaysia and Brunei.\n"
                "Example output: "
                "["
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"packaging\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"beer\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"dairy products\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Malaysia\",\"confidence\":0.9},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Brunei\",\"confidence\":0.9}"
                "]\n"
                "Example sentence: USG Corp. agreed to sell its headquarters building here to Manufacturers Life Insurance Co. of Toronto, and will lease the 19-story facility until it moves to new quarters in 1992.\n"
                "Example output: "
                "["
                "{\"subject\":\"USG Corp.\",\"relation\":\"agreed to sell\",\"object\":\"its headquarters building here\",\"confidence\":0.92},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"agreed to sell to\",\"object\":\"Manufacturers Life Insurance Co. of Toronto\",\"confidence\":0.9},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"will lease\",\"object\":\"the 19-story facility\",\"confidence\":0.88},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"moves to\",\"object\":\"new quarters\",\"confidence\":0.78}"
                "]"
            )
        if variant == "carb_core_v2":
            return (
                "You are an Open IE extractor. Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Use spans copied from the sentence whenever possible.\n"
                "2. Keep the core subject and core object; do not include loose time, source, or discourse modifiers unless they are essential.\n"
                "3. Split coordinated facts into separate triples.\n"
                "4. Split apposition and possessive constructions when they state explicit facts.\n"
                "5. If a later coordinated clause uses only a pronoun for a previously named entity in the same sentence, repeat the named entity in the triple when the reference is obvious.\n"
                "6. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Fraser & Neave, which also has interests in packaging, beer and dairy products, holds the Coke licenses for Malaysia and Brunei.\n"
                "Example output: "
                "["
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"packaging\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"beer\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"dairy products\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Malaysia\",\"confidence\":0.9},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Brunei\",\"confidence\":0.9}"
                "]\n"
                "Example sentence: USG Corp. agreed to sell its headquarters building here to Manufacturers Life Insurance Co. of Toronto, and will lease the 19-story facility until it moves to new quarters in 1992.\n"
                "Example output: "
                "["
                "{\"subject\":\"USG Corp.\",\"relation\":\"agreed to sell\",\"object\":\"its headquarters building here\",\"confidence\":0.92},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"agreed to sell to\",\"object\":\"Manufacturers Life Insurance Co. of Toronto\",\"confidence\":0.9},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"will lease\",\"object\":\"the 19-story facility\",\"confidence\":0.88},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"moves to\",\"object\":\"new quarters\",\"confidence\":0.78}"
                "]\n"
                "Example sentence: Jewelry makers such as Crystal Brands Inc.'s Trifari and Monet units and Swank Inc., maker of Anne Klein jewelry, are launching new lines.\n"
                "Example output: "
                "["
                "{\"subject\":\"Trifari\",\"relation\":\"is a unit of\",\"object\":\"Crystal Brands Inc.\",\"confidence\":0.9},"
                "{\"subject\":\"Monet\",\"relation\":\"is a unit of\",\"object\":\"Crystal Brands Inc.\",\"confidence\":0.9},"
                "{\"subject\":\"Swank Inc.\",\"relation\":\"is maker of\",\"object\":\"Anne Klein jewelry\",\"confidence\":0.9},"
                "{\"subject\":\"jewelry makers\",\"relation\":\"are launching\",\"object\":\"new lines\",\"confidence\":0.76}"
                "]\n"
                "Example sentence: Only his factories in Japan and Korea, employing his followers at subsistence wages and producing everything from rifles to ginseng to expensive marble vases, kept the money flowing westward.\n"
                "Example output: "
                "["
                "{\"subject\":\"his factories\",\"relation\":\"are in\",\"object\":\"Japan\",\"confidence\":0.88},"
                "{\"subject\":\"his factories\",\"relation\":\"are in\",\"object\":\"Korea\",\"confidence\":0.88},"
                "{\"subject\":\"his factories\",\"relation\":\"employing\",\"object\":\"his followers at subsistence wages\",\"confidence\":0.82},"
                "{\"subject\":\"his factories\",\"relation\":\"producing\",\"object\":\"rifles\",\"confidence\":0.82},"
                "{\"subject\":\"his factories\",\"relation\":\"producing\",\"object\":\"ginseng\",\"confidence\":0.82},"
                "{\"subject\":\"his factories\",\"relation\":\"producing\",\"object\":\"expensive marble vases\",\"confidence\":0.82}"
                "]"
            )
        if variant == "carb_core_v3":
            return (
                "You are an Open IE extractor. Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Use spans copied from the sentence whenever possible.\n"
                "2. Keep the core subject and core object; do not include loose time, source, or discourse modifiers unless they are essential.\n"
                "3. Split coordinated facts into separate triples.\n"
                "4. Split apposition and possessive constructions when they state explicit facts.\n"
                "5. If a later coordinated clause uses only a pronoun for a previously named entity in the same sentence, repeat the named entity in the triple when the reference is obvious.\n"
                "6. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Fraser & Neave, which also has interests in packaging, beer and dairy products, holds the Coke licenses for Malaysia and Brunei.\n"
                "Example output: "
                "["
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"packaging\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"beer\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"has interests in\",\"object\":\"dairy products\",\"confidence\":0.93},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Malaysia\",\"confidence\":0.9},"
                "{\"subject\":\"Fraser & Neave\",\"relation\":\"holds the Coke licenses for\",\"object\":\"Brunei\",\"confidence\":0.9}"
                "]\n"
                "Example sentence: USG Corp. agreed to sell its headquarters building here to Manufacturers Life Insurance Co. of Toronto, and will lease the 19-story facility until it moves to new quarters in 1992.\n"
                "Example output: "
                "["
                "{\"subject\":\"USG Corp.\",\"relation\":\"agreed to sell\",\"object\":\"its headquarters building here\",\"confidence\":0.92},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"agreed to sell to\",\"object\":\"Manufacturers Life Insurance Co. of Toronto\",\"confidence\":0.9},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"will lease\",\"object\":\"the 19-story facility\",\"confidence\":0.88},"
                "{\"subject\":\"USG Corp.\",\"relation\":\"moves to\",\"object\":\"new quarters\",\"confidence\":0.78}"
                "]\n"
                "Example sentence: Jewelry makers such as Crystal Brands Inc.'s Trifari and Monet units and Swank Inc., maker of Anne Klein jewelry, are launching new lines.\n"
                "Example output: "
                "["
                "{\"subject\":\"Trifari\",\"relation\":\"is a unit of\",\"object\":\"Crystal Brands Inc.\",\"confidence\":0.9},"
                "{\"subject\":\"Monet\",\"relation\":\"is a unit of\",\"object\":\"Crystal Brands Inc.\",\"confidence\":0.9},"
                "{\"subject\":\"Swank Inc.\",\"relation\":\"is maker of\",\"object\":\"Anne Klein jewelry\",\"confidence\":0.9},"
                "{\"subject\":\"jewelry makers\",\"relation\":\"are launching\",\"object\":\"new lines\",\"confidence\":0.76}"
                "]\n"
                "Example sentence: Medical cooperatives, among the most successful in the U.S.S.R., are banned from providing general-practitioner services, carrying out surgery, and treating cancer patients, drug addicts and pregnant women.\n"
                "Example output: "
                "["
                "{\"subject\":\"Medical cooperatives\",\"relation\":\"are banned from providing\",\"object\":\"general-practitioner services\",\"confidence\":0.92},"
                "{\"subject\":\"Medical cooperatives\",\"relation\":\"are banned from carrying out\",\"object\":\"surgery\",\"confidence\":0.9},"
                "{\"subject\":\"Medical cooperatives\",\"relation\":\"are banned from treating\",\"object\":\"cancer patients\",\"confidence\":0.9},"
                "{\"subject\":\"Medical cooperatives\",\"relation\":\"are banned from treating\",\"object\":\"drug addicts\",\"confidence\":0.88},"
                "{\"subject\":\"Medical cooperatives\",\"relation\":\"are banned from treating\",\"object\":\"pregnant women\",\"confidence\":0.88}"
                "]"
            )
        if variant == "oie2016_coverage_v1":
            return (
                "You are an Open IE extractor for the OIE2016 benchmark. Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Copy spans from the sentence whenever possible.\n"
                "2. Keep informative predicate wording, including auxiliaries, modals, particles, and prepositions when they are part of the event.\n"
                "3. Preserve informative arguments such as destinations, compared-with values, purposes, and according-to sources when they are explicitly attached.\n"
                "4. Expand coordinated subjects and coordinated objects into separate triples.\n"
                "5. When the sentence starts with an adjunct phrase, still extract the main-clause fact with the main subject.\n"
                "6. For apposition or titles, output explicit identity facts when directly stated.\n"
                "7. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Names like John Berks, Gary Edwards and Robin Alexander all started out at LM Radio before moving to Radio 702 and Capital 604.\n"
                "Example output: "
                "["
                "{\"subject\":\"John Berks\",\"relation\":\"started\",\"object\":\"at LM Radio\",\"confidence\":0.9},"
                "{\"subject\":\"Gary Edwards\",\"relation\":\"started\",\"object\":\"at LM Radio\",\"confidence\":0.9},"
                "{\"subject\":\"Robin Alexander\",\"relation\":\"started\",\"object\":\"at LM Radio\",\"confidence\":0.9},"
                "{\"subject\":\"John Berks\",\"relation\":\"moving\",\"object\":\"Radio 702\",\"confidence\":0.83},"
                "{\"subject\":\"John Berks\",\"relation\":\"moving\",\"object\":\"Capital 604\",\"confidence\":0.83}"
                "]\n"
                "Example sentence: By increasing the number of PCs it uses from 66 to 1,000, Omron Tateishi Electronics Co., of Kyoto, hopes not only to make certain tasks easier but also to transform the way the company is run.\n"
                "Example output: "
                "["
                "{\"subject\":\"Omron Tateishi Electronics Co.\",\"relation\":\"increasing\",\"object\":\"the number of PCs it uses from 66 to 1,000\",\"confidence\":0.87},"
                "{\"subject\":\"Omron Tateishi Electronics Co.\",\"relation\":\"uses\",\"object\":\"PCs\",\"confidence\":0.82},"
                "{\"subject\":\"Omron Tateishi Electronics Co.\",\"relation\":\"hopes\",\"object\":\"make certain tasks easier but also to transform the way the company is run\",\"confidence\":0.84},"
                "{\"subject\":\"Omron Tateishi Electronics Co.\",\"relation\":\"will make\",\"object\":\"certain tasks easier\",\"confidence\":0.8},"
                "{\"subject\":\"Omron Tateishi Electronics Co.\",\"relation\":\"will transform\",\"object\":\"the way the company is run\",\"confidence\":0.8}"
                "]\n"
                "Example sentence: Combined PC and work-station use in Japan will jump as much as 25% annually over the next five years, according to some analysts, compared with about 10% in the U.S.\n"
                "Example output: "
                "["
                "{\"subject\":\"Combined PC and work-station use\",\"relation\":\"will jump\",\"object\":\"as much as 25% annually over the next five years in Japan\",\"confidence\":0.88},"
                "{\"subject\":\"Combined PC and work-station use in Japan will jump as much as 25% annually over the next five years\",\"relation\":\"according to\",\"object\":\"some analysts\",\"confidence\":0.78},"
                "{\"subject\":\"Combined PC and work-station use\",\"relation\":\"compared with\",\"object\":\"about 10% in the U.S.\",\"confidence\":0.76}"
                "]\n"
                "Example sentence: The riders climbed off and began walking, shouting protests in general and abuse at the race doctor, Pierre Dumas, whom some demanded should also take a test.\n"
                "Example output: "
                "["
                "{\"subject\":\"The riders\",\"relation\":\"began\",\"object\":\"walking, shouting protests in general and abuse at the race doctor\",\"confidence\":0.84},"
                "{\"subject\":\"The riders\",\"relation\":\"shouting\",\"object\":\"protests in general and abuse at the race doctor\",\"confidence\":0.8},"
                "{\"subject\":\"Pierre Dumas\",\"relation\":\"is\",\"object\":\"the race doctor\",\"confidence\":0.9},"
                "{\"subject\":\"some\",\"relation\":\"demanded\",\"object\":\"should also take a test\",\"confidence\":0.78},"
                "{\"subject\":\"Pierre Dumas\",\"relation\":\"should take\",\"object\":\"a test\",\"confidence\":0.8}"
                "]"
            )
        if variant == "lsoie_explicit_v1":
            return (
                "You are an Open IE extractor for predicate-centric benchmark tuples.\n"
                "Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Copy spans from the sentence whenever possible.\n"
                "2. Use the lexical predicate head as the relation. Prefer a content verb like lead, keep, appoint, release, charge. Do not use auxiliaries or copular scaffolding such as is, was, will be unless that word is the actual predicate.\n"
                "3. Keep arguments short and explicit. Prefer one attached argument span per triple.\n"
                "4. If one predicate has multiple explicit argument spans, output multiple triples that reuse the same relation.\n"
                "5. For control or infinitive clauses, prefer the explicit event predicate over a generic copular frame.\n"
                "6. Do not invent schema labels such as founder_of or works_for. Keep the relation close to the sentence wording.\n"
                "7. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Barra, 51, will be the first woman to lead a firm in the American auto industry.\n"
                "Example output: "
                "["
                "{\"subject\":\"the first woman\",\"relation\":\"lead\",\"object\":\"a firm in the American auto industry\",\"confidence\":0.9},"
                "{\"subject\":\"Barra\",\"relation\":\"lead\",\"object\":\"a firm in the American auto industry\",\"confidence\":0.93}"
                "]\n"
                "Example sentence: I 'm honored to lead the best team in the business and to keep our momentum at full speed.\n"
                "Example output: "
                "["
                "{\"subject\":\"I 'm\",\"relation\":\"honored\",\"object\":\"to lead the best team in the business\",\"confidence\":0.9},"
                "{\"subject\":\"our momentum\",\"relation\":\"keep\",\"object\":\"full speed\",\"confidence\":0.84}"
                "]\n"
                "Example sentence: She replaces Daniel Akerson, who was appointed by the government as both chief executive and chairman in 2009 during the company 's bankruptcy.\n"
                "Example output: "
                "["
                "{\"subject\":\"Daniel Akerson\",\"relation\":\"appointed\",\"object\":\"the government\",\"confidence\":0.8},"
                "{\"subject\":\"Daniel Akerson\",\"relation\":\"appointed\",\"object\":\"as both chief executive and chairman\",\"confidence\":0.86},"
                "{\"subject\":\"Daniel Akerson\",\"relation\":\"appointed\",\"object\":\"in 2009 during the company 's bankruptcy\",\"confidence\":0.88}"
                "]\n"
                "Example sentence: Israeli officials had charged him with making and throwing a bomb and had arrested him in 2002 during the second intifada.\n"
                "Example output: "
                "["
                "{\"subject\":\"Israeli officials\",\"relation\":\"charged\",\"object\":\"him\",\"confidence\":0.83},"
                "{\"subject\":\"him\",\"relation\":\"making\",\"object\":\"a bomb\",\"confidence\":0.8},"
                "{\"subject\":\"him\",\"relation\":\"throwing\",\"object\":\"a bomb\",\"confidence\":0.8},"
                "{\"subject\":\"Israeli officials\",\"relation\":\"arrested\",\"object\":\"him in 2002\",\"confidence\":0.81},"
                "{\"subject\":\"Israeli officials\",\"relation\":\"arrested\",\"object\":\"him during the second intifada\",\"confidence\":0.79}"
                "]"
            )
        if variant == "lsoie_explicit_v2":
            return (
                "You are an Open IE extractor for predicate-centric benchmark tuples.\n"
                "Extract factual triples from one sentence.\n"
                "Rules:\n"
                "1. Copy spans from the sentence whenever possible.\n"
                "2. Use the lexical predicate head as the relation. Prefer a content verb like lead, keep, appoint, release, charge, post, arrive, depart, say, include, use. Do not use auxiliaries or copular scaffolding such as is, was, will be unless that word is the actual predicate.\n"
                "3. Keep arguments short and explicit. Prefer one attached argument span per triple.\n"
                "4. If one predicate has multiple explicit argument spans, output multiple triples that reuse the same relation.\n"
                "5. Also extract explicit participial, gerund, and reporting predicates when they state a fact, such as said, including, using, following, arriving, departing, posting, calling.\n"
                "6. If a sentence contains both a weak state verb and a stronger event predicate, prefer the stronger event predicate.\n"
                "7. Do not invent schema labels such as founder_of or works_for. Keep the relation close to the sentence wording.\n"
                "8. Return JSON array only. Each item: {\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}.\n"
                "Example sentence: Barra, 51, will be the first woman to lead a firm in the American auto industry.\n"
                "Example output: "
                "["
                "{\"subject\":\"the first woman\",\"relation\":\"lead\",\"object\":\"a firm in the American auto industry\",\"confidence\":0.9},"
                "{\"subject\":\"Barra\",\"relation\":\"lead\",\"object\":\"a firm in the American auto industry\",\"confidence\":0.93}"
                "]\n"
                "Example sentence: I 'm honored to lead the best team in the business and to keep our momentum at full speed.\n"
                "Example output: "
                "["
                "{\"subject\":\"I 'm\",\"relation\":\"honored\",\"object\":\"to lead the best team in the business\",\"confidence\":0.9},"
                "{\"subject\":\"our momentum\",\"relation\":\"keep\",\"object\":\"full speed\",\"confidence\":0.84}"
                "]\n"
                "Example sentence: She replaces Daniel Akerson, who was appointed by the government as both chief executive and chairman in 2009 during the company 's bankruptcy.\n"
                "Example output: "
                "["
                "{\"subject\":\"Daniel Akerson\",\"relation\":\"appointed\",\"object\":\"the government\",\"confidence\":0.8},"
                "{\"subject\":\"Daniel Akerson\",\"relation\":\"appointed\",\"object\":\"as both chief executive and chairman\",\"confidence\":0.86},"
                "{\"subject\":\"Daniel Akerson\",\"relation\":\"appointed\",\"object\":\"in 2009 during the company 's bankruptcy\",\"confidence\":0.88}"
                "]\n"
                "Example sentence: The plane was piloted by co-founder Bertrand Piccard, departing San Francisco dawn on Friday and arriving in Phoenix on Saturday morning, using only three quarters of the plane 's stored battery power.\n"
                "Example output: "
                "["
                "{\"subject\":\"co-founder Bertrand Piccard\",\"relation\":\"piloted\",\"object\":\"The plane\",\"confidence\":0.86},"
                "{\"subject\":\"Bertrand Piccard\",\"relation\":\"departing\",\"object\":\"San Francisco\",\"confidence\":0.8},"
                "{\"subject\":\"The plane\",\"relation\":\"arriving\",\"object\":\"in Phoenix\",\"confidence\":0.8},"
                "{\"subject\":\"The plane\",\"relation\":\"using\",\"object\":\"only three quarters of the plane 's stored battery power\",\"confidence\":0.78}"
                "]\n"
                "Example sentence: The government said they started investigating Xu last March over claims of corruption and in October he admitted to accepting massive bribes.\n"
                "Example output: "
                "["
                "{\"subject\":\"The government\",\"relation\":\"said\",\"object\":\"they started investigating Xu last March over claims of corruption\",\"confidence\":0.86},"
                "{\"subject\":\"they\",\"relation\":\"started\",\"object\":\"investigating Xu last March\",\"confidence\":0.8},"
                "{\"subject\":\"Xu\",\"relation\":\"admitted\",\"object\":\"in October\",\"confidence\":0.8},"
                "{\"subject\":\"Xu\",\"relation\":\"accepting\",\"object\":\"massive bribes\",\"confidence\":0.79}"
                "]"
            )
        return (
            "You are an Open IE extractor. Extract factual triples from the sentence. "
            "Return JSON array only. Format: "
            "{\"subject\":str,\"relation\":str,\"object\":str,\"confidence\":float}."
        ) + schema_hint_suffix

    def _schema_hint_suffix(self) -> str:
        raw = str(getattr(self.config, "schema_relation_hints", "") or "").strip()
        if not raw:
            return ""
        hints = [normalize_relation(item) for item in raw.split(",") if normalize_relation(item)]
        if not hints:
            return ""
        return (
            "\nAdditional constraint:\n"
            "If the sentence clearly supports one of these schema relations, prefer the exact label from this set:\n"
            + ", ".join(hints[:40])
        )

    def _cache_path(
        self,
        system_prompt: str,
        sentence: str,
        *,
        temperature: float,
        sample_idx: int,
    ) -> Path:
        key = stable_cache_key(
            self.config.model,
            system_prompt,
            sentence,
            str(temperature),
            str(self.config.max_tokens),
            str(sample_idx),
        )
        return self.cache_dir / f"{key}.json"

    def _load_cache(self, path: Path) -> list[Any] | None:
        if not self.cache_enabled or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return payload
        except Exception:
            return None
        return None

    def _save_cache(self, path: Path, data: list[Any]) -> None:
        if not self.cache_enabled:
            return
        try:
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return

    def _mock_extract(self, sentence: str) -> list[TripleCandidate]:
        out: list[TripleCandidate] = []
        # Higher recall patterns than rule extractor.
        patterns: list[tuple[str, str, int, int, float]] = [
            (
                r"([A-Za-z][\w,\.\- ]+?)\s+is served by\s+(?:the\s+)?([A-Za-z][\w,\.\- ]+?)(?=(?:\s+and\s+[A-Za-z])|[,.]|$)",
                "city_served",
                2,
                1,
                0.77,
            ),
            (
                r"([A-Za-z][\w\.\- ]+?)\s+(?:works?|worked)\s+(?:for|at)\s+([A-Za-z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Za-z])|[,.]|$)",
                "works_for",
                1,
                2,
                0.75,
            ),
            (
                r"([A-Za-z][\w\.\- ]+?)\s+(?:wrote|authored|created)\s+([A-Za-z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Za-z])|[,.]|$)",
                "author_of",
                1,
                2,
                0.72,
            ),
            (
                r"([A-Za-z][\w\.\- ]+?)\s+(?:is|was)\s+located in\s+([A-Za-z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Za-z])|[,.]|$)",
                "located_in",
                1,
                2,
                0.7,
            ),
            (
                r"([A-Za-z][\w\.\- ]+?)\s+is part of\s+([A-Za-z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Za-z])|[,.]|$)",
                "part_of",
                1,
                2,
                0.68,
            ),
            (
                r"([A-Za-z][\w\.\- ]+?)\s+is a subsidiary of\s+([A-Za-z][\w\.\- ]+?)(?=(?:\s+and\s+[A-Za-z])|[,.]|$)",
                "subsidiary_of",
                1,
                2,
                0.74,
            ),
        ]
        seen = set()
        for pattern, relation, i, j, conf in patterns:
            for m in re.finditer(pattern, sentence, flags=re.IGNORECASE):
                item = TripleCandidate(
                    subject=_clean_phrase(m.group(i)),
                    relation=normalize_relation(relation),
                    object=_clean_phrase(m.group(j)),
                    extraction_confidence=conf,
                    extractor="llm",
                    sentence=sentence,
                )
                key = item.key()
                if key in seen:
                    continue
                seen.add(key)
                out.append(item)

        # Generic high-recall extractor: scan possible verb anchors.
        for item in self._extract_verb_window(sentence):
            key = item.key()
            if key in seen:
                continue
            seen.add(key)
            out.append(item)

        # Last fallback: lightweight open extraction
        match = re.match(
            r"([A-Za-z][\w\.\- ]{1,80}?)\s+(is|was|has|had|joined|left|built|created|released|made|used|contains)\s+(.+)",
            sentence.strip(),
            flags=re.IGNORECASE,
        )
        if match:
            subj = _clean_phrase(match.group(1))
            rel = normalize_relation(match.group(2))
            obj = _clean_phrase(match.group(3))
            if subj and obj:
                out.append(
                    TripleCandidate(
                        subject=subj,
                        relation=rel,
                        object=obj,
                        extraction_confidence=0.58,
                        extractor="llm",
                        sentence=sentence,
                    )
                )

        # Deduplicate plus keep top-N by confidence to control noise.
        out.sort(key=lambda x: x.extraction_confidence, reverse=True)
        unique: list[TripleCandidate] = []
        seen_out = set()
        for item in out:
            key = item.key()
            if key in seen_out:
                continue
            if len(item.subject.split()) > 14 or len(item.object.split()) > 20:
                continue
            seen_out.add(key)
            unique.append(item)
        return unique[:8]

    def _extract_verb_window(self, sentence: str) -> list[TripleCandidate]:
        text = str(sentence or "").strip()
        if not text:
            return []
        chunks = [chunk.strip() for chunk in re.split(r"[;:]", text) if chunk.strip()]
        out: list[TripleCandidate] = []

        for chunk in chunks:
            tokens = re.findall(r"[A-Za-z0-9'\-]+", chunk)
            if len(tokens) < 4:
                continue
            lower = [tok.lower() for tok in tokens]
            for i, token in enumerate(lower):
                if token in BOUNDARY_TOKENS:
                    continue
                if token not in VERB_CUES and not _looks_like_verb(token):
                    continue
                if i <= 0 or i >= len(tokens) - 1:
                    continue

                left = tokens[max(0, i - 7): i]
                right = tokens[i + 1: min(len(tokens), i + 10)]
                subject = _extract_subject(left)
                obj = _extract_object(right)
                if not subject or not obj:
                    continue

                relation_tokens = [tokens[i]]
                if i + 1 < len(tokens) and lower[i + 1] in PREP_TOKENS:
                    relation_tokens.append(tokens[i + 1])
                relation = normalize_relation(" ".join(relation_tokens))
                if not relation:
                    continue

                confidence = 0.52
                if lower[i] in VERB_CUES:
                    confidence += 0.06
                if len(subject.split()) <= 6 and len(obj.split()) <= 8:
                    confidence += 0.04
                out.append(
                    TripleCandidate(
                        subject=subject,
                        relation=relation,
                        object=obj,
                        extraction_confidence=max(0.35, min(0.7, confidence)),
                        extractor="llm",
                        sentence=sentence,
                    )
                )
        return out
        return out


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


def _score_variance(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def _looks_like_verb(token: str) -> bool:
    if not token:
        return False
    if token in {"'s", "'re", "'ve"}:
        return True
    return (
        token.endswith("ed")
        or token.endswith("ing")
        or token.endswith("es")
    ) and len(token) >= 4


def _clean_phrase(text: str) -> str:
    phrase = re.sub(r"\s+", " ", str(text or "").strip(" ,.;:"))
    tokens = phrase.split()
    while tokens and tokens[0].lower() in STOP_TOKENS:
        tokens = tokens[1:]
    while tokens and tokens[-1].lower() in STOP_TOKENS:
        tokens = tokens[:-1]
    return " ".join(tokens).strip()


def _extract_subject(left_tokens: list[str]) -> str:
    if not left_tokens:
        return ""
    lower = [t.lower() for t in left_tokens]
    start = 0
    for i, tok in enumerate(lower):
        if tok in BOUNDARY_TOKENS:
            start = i + 1
    cand = _clean_phrase(" ".join(left_tokens[start:]))
    if not cand and len(left_tokens) >= 2:
        cand = _clean_phrase(" ".join(left_tokens[-2:]))
    return cand


def _extract_object(right_tokens: list[str]) -> str:
    if not right_tokens:
        return ""
    lower = [t.lower() for t in right_tokens]
    end = len(right_tokens)
    for i, tok in enumerate(lower):
        if tok in BOUNDARY_TOKENS:
            end = i
            break
    cand = _clean_phrase(" ".join(right_tokens[:end]))
    if not cand and len(right_tokens) >= 2:
        cand = _clean_phrase(" ".join(right_tokens[:2]))
    return cand
