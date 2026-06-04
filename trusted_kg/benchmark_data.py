from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import DATA_DIR, get_logger
from .types import DataSample, normalize_relation

logger = get_logger("BenchmarkData")

BENCH_ROOT = DATA_DIR / "openie_benchmarks"
RAW_ROOT = BENCH_ROOT / "raw"
UNIFIED_ROOT = BENCH_ROOT / "unified"

CARB_REPO_URL = "https://github.com/dair-iitd/CaRB.git"
SPAN_OIE_REPO_URL = "https://github.com/zhanjunlang/Span_OIE.git"
LSOIE_ZIP_URL = (
    "https://github.com/Jacobsolawetz/large-scale-oie/raw/master/"
    "dataset_creation/lsoie_data/lsoie_data.zip"
)
NYT10_URL = "https://huggingface.co/datasets/xiaobendanyn/nyt10/resolve/main/test-label.json"


UNIFIED_DATASET_FILES = {
    "carb": UNIFIED_ROOT / "carb_test.jsonl",
    "oie2016": UNIFIED_ROOT / "oie2016.jsonl",
    "re_oie2016": UNIFIED_ROOT / "re_oie2016.jsonl",
    "lsoie": UNIFIED_ROOT / "lsoie_wiki_test.jsonl",
    "nyt10": UNIFIED_ROOT / "nyt10_test.jsonl",
}

LSOIE_SPLIT_FILES = {
    "wiki_train": RAW_ROOT / "lsoie_data" / "lsoie_data" / "lsoie_wiki_train.conll",
    "wiki_test": RAW_ROOT / "lsoie_data" / "lsoie_data" / "lsoie_wiki_test.conll",
    "science_train": RAW_ROOT / "lsoie_data" / "lsoie_data" / "lsoie_science_train.conll",
    "science_test": RAW_ROOT / "lsoie_data" / "lsoie_data" / "lsoie_science_test.conll",
}


def ensure_benchmark_datasets(
    datasets: list[str] | None = None,
    *,
    force_prepare: bool = False,
) -> dict[str, Path]:
    requested = [d.strip().lower() for d in (datasets or list(UNIFIED_DATASET_FILES.keys()))]
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    UNIFIED_ROOT.mkdir(parents=True, exist_ok=True)

    if {"carb"} & set(requested):
        _ensure_git_repo(CARB_REPO_URL, RAW_ROOT / "CaRB")
    if {"oie2016", "re_oie2016"} & set(requested):
        _ensure_git_repo(SPAN_OIE_REPO_URL, RAW_ROOT / "Span_OIE")
    if {"lsoie"} & set(requested):
        _ensure_lsoie()
    if {"nyt10"} & set(requested):
        _ensure_nyt10()

    outputs: dict[str, Path] = {}
    for name in requested:
        target = UNIFIED_DATASET_FILES.get(name)
        if target is None:
            continue
        if force_prepare or not target.exists():
            _prepare_unified_dataset(name, target)
        outputs[name] = target
    return outputs


def load_unified_dataset(
    dataset: str,
    *,
    max_samples: int | None = None,
) -> list[DataSample]:
    key = dataset.strip().lower()
    path = UNIFIED_DATASET_FILES.get(key)
    if path is None:
        raise ValueError(f"Unsupported benchmark dataset: {dataset}")
    if not path.exists():
        ensure_benchmark_datasets([key], force_prepare=True)
    return _load_jsonl_samples(path, max_samples=max_samples)


def load_lsoie_exact_gold_by_text(split: str = "wiki_test") -> dict[str, list[tuple[str, ...]]]:
    key = str(split or "wiki_test").strip().lower()
    source = LSOIE_SPLIT_FILES.get(key)
    if source is None:
        raise ValueError(f"Unsupported LSOIE split: {split}")
    if not source.exists():
        ensure_benchmark_datasets(["lsoie"], force_prepare=False)
    return _parse_lsoie_exact_tuples(source)


def select_diverse_samples(
    samples: list[DataSample],
    *,
    sample_size: int = 50,
    seed: int = 42,
) -> list[DataSample]:
    if sample_size <= 0 or len(samples) <= sample_size:
        return list(samples)

    rng = random.Random(seed)
    pool = list(samples)
    rng.shuffle(pool)

    covered_relations: set[str] = set()
    selected: list[DataSample] = []
    remaining = set(range(len(pool)))

    while remaining and len(selected) < sample_size:
        best_idx = None
        best_gain = -1
        best_triple_count = -1
        for idx in remaining:
            sample = pool[idx]
            relations = {normalize_relation(t[1]) for t in sample.triples if len(t) >= 3}
            gain = len(relations - covered_relations)
            triple_count = len(sample.triples)
            if gain > best_gain or (gain == best_gain and triple_count > best_triple_count):
                best_idx = idx
                best_gain = gain
                best_triple_count = triple_count
        if best_idx is None:
            break
        selected.append(pool[best_idx])
        covered_relations.update(normalize_relation(t[1]) for t in pool[best_idx].triples if len(t) >= 3)
        remaining.remove(best_idx)
        if best_gain <= 0:
            break

    if len(selected) < sample_size:
        leftovers = [pool[i] for i in remaining]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: sample_size - len(selected)])
    return selected[:sample_size]


def _prepare_unified_dataset(name: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Preparing unified dataset for %s -> %s", name, output_path)
    if name == "carb":
        source = RAW_ROOT / "CaRB" / "data" / "gold" / "test.tsv"
        samples = _parse_carb_tsv(source)
    elif name == "oie2016":
        source = RAW_ROOT / "Span_OIE" / "evaluate" / "OIE2016.txt"
        samples = _parse_oie2016_txt(source)
    elif name == "re_oie2016":
        source = RAW_ROOT / "Span_OIE" / "evaluate" / "Re-OIE2016.json"
        samples = _parse_re_oie2016_json(source)
    elif name == "lsoie":
        source = RAW_ROOT / "lsoie_data" / "lsoie_data" / "lsoie_wiki_test.conll"
        samples = _parse_lsoie_conll(source)
    elif name == "nyt10":
        source = RAW_ROOT / "nyt10" / "test-label.jsonl"
        samples = _parse_nyt10_jsonl(source)
    else:
        raise ValueError(f"Unsupported dataset for preparation: {name}")
    _write_samples_jsonl(samples, output_path)


def _ensure_git_repo(repo_url: str, dst: Path) -> None:
    if dst.exists() and (dst / ".git").exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    logger.info("Cloning %s -> %s", repo_url, dst)
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(dst)],
        check=True,
    )


def _ensure_lsoie() -> None:
    lsoie_dir = RAW_ROOT / "lsoie_data"
    target_file = lsoie_dir / "lsoie_data" / "lsoie_wiki_test.conll"
    if target_file.exists():
        return
    lsoie_dir.mkdir(parents=True, exist_ok=True)
    zip_path = lsoie_dir / "lsoie_data.zip"
    logger.info("Downloading LSOIE zip to %s", zip_path)
    _download_file(LSOIE_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(lsoie_dir)


def _ensure_nyt10() -> None:
    nyt_dir = RAW_ROOT / "nyt10"
    target = nyt_dir / "test-label.jsonl"
    if target.exists():
        return
    nyt_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading NYT10 to %s", target)
    _download_file(NYT10_URL, target)


def _download_file(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp:
        content = resp.read()
    target.write_bytes(content)


def _parse_carb_tsv(path: Path) -> list[DataSample]:
    by_text: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.split("\t")
        if len(parts) < 4:
            continue
        text = parts[0].strip()
        relation = normalize_relation(parts[1])
        head = parts[2].strip()
        tail = parts[3].strip()
        if not text or not relation or not head or not tail:
            continue
        triple = (head, relation, tail)
        if triple not in by_text[text]:
            by_text[text].append(triple)
    return _dict_to_samples(by_text, prefix="carb")


def _parse_oie2016_txt(path: Path) -> list[DataSample]:
    by_text: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t")
        if len(parts) < 5:
            continue
        text = parts[0].strip()
        relation = normalize_relation(parts[2] if len(parts) > 2 else parts[1])
        head = parts[3].strip()
        tail = parts[4].strip()
        if not text or not relation or not head or not tail:
            continue
        triple = (head, relation, tail)
        if triple not in by_text[text]:
            by_text[text].append(triple)
    return _dict_to_samples(by_text, prefix="oie2016")


def _parse_re_oie2016_json(path: Path) -> list[DataSample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    by_text: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for text, rows in raw.items():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            relation = normalize_relation(row.get("pred", ""))
            arg0 = str(row.get("arg0", "")).strip()
            arg1 = str(row.get("arg1", "")).strip()
            arg2 = str(row.get("arg2", "")).strip()
            head = arg0 or arg1
            tail = arg1 if arg0 else arg2
            if arg0 and arg1 and arg2:
                tail = f"{arg1} ; {arg2}"
            if not relation or not head or not tail:
                continue
            triple = (head, relation, tail)
            if triple not in by_text[text]:
                by_text[text].append(triple)
    return _dict_to_samples(by_text, prefix="re_oie2016")


def _parse_lsoie_conll(path: Path) -> list[DataSample]:
    blocks: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        cols = line.split("\t")
        if len(cols) < 8:
            continue
        current.append(cols)
    if current:
        blocks.append(current)

    by_text: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for block in blocks:
        tokens = [row[1] for row in block]
        relation = normalize_relation(block[0][2])
        labels = [row[-1] for row in block]
        head = _extract_bio_span(tokens, labels, "A0")
        if not relation or not head:
            continue
        tails = []
        for role in ("A1", "A2", "A3", "A4", "A5"):
            span = _extract_bio_span(tokens, labels, role)
            if not span or span == head or span in tails:
                continue
            tails.append(span)
        if not tails:
            continue
        text = _detok(tokens)
        for tail in tails:
            triple = (head, relation, tail)
            if triple not in by_text[text]:
                by_text[text].append(triple)
    return _dict_to_samples(by_text, prefix="lsoie")


def _parse_lsoie_exact_tuples(path: Path) -> dict[str, list[tuple[str, ...]]]:
    blocks: list[list[list[str]]] = []
    current: list[list[str]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        cols = line.split("\t")
        if len(cols) < 8:
            continue
        current.append(cols)
    if current:
        blocks.append(current)

    by_text: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for block in blocks:
        tokens = [row[1] for row in block]
        relation = normalize_relation(block[0][2])
        labels = [row[-1] for row in block]
        head = _extract_bio_span(tokens, labels, "A0")
        args = []
        for role in ("A1", "A2", "A3", "A4", "A5"):
            span = _extract_bio_span(tokens, labels, role)
            if not span:
                continue
            args.append(span)
        if not relation or not head or not args:
            continue
        text = _detok(tokens)
        row = tuple([head, relation, *args])
        if row not in by_text[text]:
            by_text[text].append(row)
    return dict(by_text)


def _parse_nyt10_jsonl(path: Path) -> list[DataSample]:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except Exception:
            continue
        text = str(item.get("sentext", "")).strip()
        triples = []
        for rel in item.get("relations", []):
            if not isinstance(rel, dict):
                continue
            head = str(rel.get("em1", "")).strip()
            tail = str(rel.get("em2", "")).strip()
            relation = normalize_relation(rel.get("rtext", ""))
            if head and tail and relation:
                triples.append((head, relation, tail))
        if not text or not triples:
            continue
        rows.append(DataSample(sample_id=f"nyt10-{i+1}", text=text, triples=_dedup_triples(triples)))
    return rows


def _extract_bio_span(tokens: list[str], labels: list[str], role: str) -> str:
    best = ""
    i = 0
    n = min(len(tokens), len(labels))
    while i < n:
        label = labels[i]
        if label == f"{role}-B":
            j = i + 1
            while j < n and labels[j] == f"{role}-I":
                j += 1
            span = _detok(tokens[i:j])
            if len(span) > len(best):
                best = span
            i = j
            continue
        i += 1
    return best


def _detok(tokens: list[str]) -> str:
    text = " ".join(str(t) for t in tokens if str(t).strip())
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _dedup_triples(triples: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    out = []
    seen = set()
    for h, r, t in triples:
        key = (h.strip().lower(), normalize_relation(r), t.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        out.append((h, normalize_relation(r), t))
    return out


def _dict_to_samples(by_text: dict[str, list[tuple[str, str, str]]], *, prefix: str) -> list[DataSample]:
    rows = []
    for i, (text, triples) in enumerate(by_text.items(), start=1):
        triples = _dedup_triples(triples)
        if not text.strip() or not triples:
            continue
        rows.append(DataSample(sample_id=f"{prefix}-{i}", text=text, triples=triples))
    return rows


def _write_samples_jsonl(samples: list[DataSample], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            row = {
                "sample_id": sample.sample_id,
                "text": sample.text,
                "triples": [list(t) for t in sample.triples],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl_samples(path: Path, *, max_samples: int | None = None) -> list[DataSample]:
    out: list[DataSample] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        if not line.strip():
            continue
        item = json.loads(line)
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        triples = []
        for t in item.get("triples", []):
            if not isinstance(t, (list, tuple)) or len(t) < 3:
                continue
            triples.append((str(t[0]).strip(), normalize_relation(t[1]), str(t[2]).strip()))
        if not triples:
            continue
        sample_id = str(item.get("sample_id", f"row-{idx+1}"))
        out.append(DataSample(sample_id=sample_id, text=text, triples=triples))
        if max_samples is not None and len(out) >= max_samples:
            break
    return out
