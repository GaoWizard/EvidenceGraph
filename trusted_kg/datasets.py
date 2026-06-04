from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import DATA_DIR
from .benchmark_data import UNIFIED_DATASET_FILES, load_unified_dataset
from .types import DataSample, normalize_relation


DEFAULT_DATASET_PATHS = {
    "webnlg": DATA_DIR / "webnlg-dataset" / "release_v2.1" / "webnlg_release_v2.1_test.json",
    "kelm": DATA_DIR / "kelm" / "kelm_eval_120.jsonl",
    "carb": UNIFIED_DATASET_FILES["carb"],
    "oie2016": UNIFIED_DATASET_FILES["oie2016"],
    "re_oie2016": UNIFIED_DATASET_FILES["re_oie2016"],
    "lsoie": UNIFIED_DATASET_FILES["lsoie"],
    "nyt10": UNIFIED_DATASET_FILES["nyt10"],
}


def load_samples(
    dataset: str,
    dataset_path: str = "",
    max_samples: int | None = None,
) -> list[DataSample]:
    key = (dataset or "mini").strip().lower()
    if key == "mini":
        rows = _mini_samples()
        return rows[:max_samples] if max_samples else rows
    if key == "webnlg":
        path = Path(dataset_path) if dataset_path else DEFAULT_DATASET_PATHS["webnlg"]
        return _load_webnlg(path, max_samples=max_samples)
    if key == "kelm":
        path = Path(dataset_path) if dataset_path else DEFAULT_DATASET_PATHS["kelm"]
        return _load_generic(path=path, max_samples=max_samples)
    if key in {"carb", "oie2016", "re_oie2016", "lsoie", "nyt10"}:
        return load_unified_dataset(key, max_samples=max_samples)
    # Generic local JSON/JSONL format:
    # {"text": "...", "triples":[["h","r","t"], ...]}
    return _load_generic(path=Path(dataset_path), max_samples=max_samples)


def _load_webnlg(path: Path, max_samples: int | None = None) -> list[DataSample]:
    if not path.exists():
        raise FileNotFoundError(f"WebNLG dataset not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[DataSample] = []
    if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
        for wrapper in raw["entries"]:
            if not isinstance(wrapper, dict):
                continue
            entry = next((v for v in wrapper.values() if isinstance(v, dict)), None)
            if entry is None:
                continue
            gold = []
            for t in entry.get("modifiedtripleset", []):
                if not isinstance(t, dict):
                    continue
                h = str(t.get("subject", "")).replace("_", " ").strip()
                r = normalize_relation(t.get("property", ""))
                o = str(t.get("object", "")).replace("_", " ").strip()
                if h and r and o:
                    gold.append((h, r, o))
            xml_id = str(entry.get("xml_id", ""))
            for i, lex in enumerate(entry.get("lexicalisations", [])):
                if not isinstance(lex, dict):
                    continue
                text = str(lex.get("lex", "")).strip()
                if not text:
                    continue
                sid = f"{xml_id}-{i + 1}" if xml_id else f"webnlg-{len(out) + 1}"
                out.append(DataSample(sample_id=sid, text=text, triples=gold))
                if max_samples is not None and len(out) >= max_samples:
                    return out
        return out

    if isinstance(raw, list):
        return _convert_preprocessed_list(raw, max_samples=max_samples)

    raise ValueError(f"Unsupported WebNLG format at {path}")


def _load_generic(path: Path, max_samples: int | None = None) -> list[DataSample]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        out = []
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            sample = _parse_sample(item, f"row-{i + 1}")
            if sample is None:
                continue
            out.append(sample)
            if max_samples is not None and len(out) >= max_samples:
                break
        return out
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Unsupported dataset structure at {path}")
    return _convert_preprocessed_list(raw, max_samples=max_samples)


def _convert_preprocessed_list(raw: list[Any], max_samples: int | None = None) -> list[DataSample]:
    out: list[DataSample] = []
    for i, item in enumerate(raw):
        sample = _parse_sample(item, f"row-{i + 1}")
        if sample is None:
            continue
        out.append(sample)
        if max_samples is not None and len(out) >= max_samples:
            break
    return out


def _parse_sample(item: Any, default_id: str) -> DataSample | None:
    if not isinstance(item, dict):
        return None
    text = str(item.get("text", "")).strip()
    if not text:
        return None
    triples = []
    for t in item.get("triples", []):
        if not isinstance(t, (list, tuple)) or len(t) < 3:
            continue
        h = str(t[0]).strip()
        r = normalize_relation(t[1])
        o = str(t[2]).strip()
        if h and r and o:
            triples.append((h, r, o))
    sid = str(item.get("sample_id", default_id))
    return DataSample(sample_id=sid, text=text, triples=triples)


def _mini_samples() -> list[DataSample]:
    return [
        DataSample(
            sample_id="mini-1",
            text="Albert Einstein was born in Ulm. He worked at the Swiss Patent Office.",
            triples=[
                ("Albert Einstein", "birth_place", "Ulm"),
                ("Albert Einstein", "works_for", "Swiss Patent Office"),
            ],
        ),
        DataSample(
            sample_id="mini-2",
            text="Berlin is the capital of Germany and Berlin is located in Germany.",
            triples=[
                ("Berlin", "capital_of", "Germany"),
                ("Berlin", "located_in", "Germany"),
            ],
        ),
        DataSample(
            sample_id="mini-3",
            text="Steve Jobs founded Apple in 1976. Tim Cook is the CEO of Apple.",
            triples=[
                ("Steve Jobs", "founder_of", "Apple"),
                ("Tim Cook", "ceo_of", "Apple"),
            ],
        ),
    ]
