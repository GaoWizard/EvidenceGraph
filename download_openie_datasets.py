from __future__ import annotations

import argparse
import json
from pathlib import Path

from trusted_kg.benchmark_data import UNIFIED_DATASET_FILES, ensure_benchmark_datasets
from trusted_kg.config import get_logger

logger = get_logger("DownloadDatasets")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare OpenIE benchmark datasets into unified JSONL format.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["carb", "oie2016", "re_oie2016", "lsoie", "nyt10"],
        help="Datasets to download/prepare.",
    )
    parser.add_argument(
        "--force-prepare",
        action="store_true",
        help="Rebuild unified JSONL files even if they already exist.",
    )
    return parser.parse_args()


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip())


def main() -> None:
    args = parse_args()
    requested = [d.strip().lower() for d in args.datasets]
    outputs = ensure_benchmark_datasets(requested, force_prepare=args.force_prepare)
    summary = {}
    for name in requested:
        path = outputs.get(name) or UNIFIED_DATASET_FILES.get(name)
        if path is None:
            continue
        rows = count_jsonl_rows(path)
        summary[name] = {"path": str(path), "rows": rows}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
