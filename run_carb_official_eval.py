from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from trusted_kg.precision import cap_per_sentence, decision_has_precision_risk, precision_export_score


PROJECT_ROOT = Path(__file__).resolve().parent
CARB_ROOT = PROJECT_ROOT / "data" / "openie_benchmarks" / "raw" / "CaRB"
DEFAULT_GOLD = CARB_ROOT / "data" / "gold" / "test.tsv"
OFFICIAL_EXPORT_PROFILE = {
    "decision_filter": "accept_correct",
    "exclude_extractors": {"clause"},
    "top_k_per_sentence": 5,
    "apply_precision_guard": False,
    "confidence_field": "raw",
    "review_export_mode": "surface",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run official CaRB scorer on a pipeline result JSON.")
    parser.add_argument("--result-json", required=True, help="Pipeline result json file.")
    parser.add_argument(
        "--sample-jsonl",
        default="",
        help="Optional sample detail jsonl. If omitted, auto-discover the sibling trusted_kg_samples_*.jsonl file.",
    )
    parser.add_argument(
        "--confidence-field",
        choices=["auto", "calibrated", "raw", "extraction", "trusted"],
        default="auto",
        help="Confidence source used for PR ranking.",
    )
    parser.add_argument(
        "--exclude-extractors",
        nargs="*",
        default=[],
        help="Extractor names to exclude from the export, e.g. clause rule.",
    )
    parser.add_argument(
        "--gold",
        default=str(DEFAULT_GOLD),
        help="Official CaRB gold tsv.",
    )
    parser.add_argument(
        "--export-tsv",
        default="",
        help="Optional explicit path for exported prediction TSV.",
    )
    parser.add_argument(
        "--pr-out",
        default="",
        help="Optional explicit path for official PR curve TSV.",
    )
    parser.add_argument(
        "--decision-filter",
        choices=["auto", "all", "accept", "accept_correct"],
        default="auto",
        help="Which decision states to export. auto uses the tuned CaRB default.",
    )
    parser.add_argument(
        "--top-k-per-sentence",
        type=int,
        default=-1,
        help="Cap exported triples per sentence after reranking. Negative uses the tuned CaRB default.",
    )
    parser.add_argument(
        "--disable-precision-guard",
        action="store_true",
        help="Disable the precision-first risk filter used by tuned exports.",
    )
    parser.add_argument(
        "--review-export-mode",
        choices=["auto", "normalized", "surface"],
        default="auto",
        help=(
            "How to export triples changed by correct review. surface uses the pre-review "
            "OpenIE span for official scorer compatibility while keeping normalized triples in KG outputs."
        ),
    )
    return parser.parse_args()


def _load_sample_outputs(result_path: Path, sample_jsonl: str) -> list[dict[str, Any]]:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    sample_outputs = payload.get("sample_outputs")
    if isinstance(sample_outputs, list) and sample_outputs:
        return sample_outputs

    if sample_jsonl:
        sample_path = Path(sample_jsonl).resolve()
    else:
        sample_path = result_path.with_name(result_path.name.replace("report", "samples")).with_suffix(".jsonl")
    if not sample_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with sample_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _select_confidence(decision: dict[str, Any], confidence_field: str) -> float:
    triple = decision.get("triple", {})
    extraction = float(triple.get("extraction_confidence", 0.0))
    if confidence_field == "calibrated":
        return float(decision.get("calibrated_confidence", 0.0))
    if confidence_field == "raw":
        return float(decision.get("raw_score", 0.0))
    if confidence_field == "trusted":
        return precision_export_score(decision)
    return extraction


def _decision_allowed(decision: dict[str, Any], mode: str) -> bool:
    value = str(decision.get("decision", "")).strip().lower()
    if mode == "accept":
        return value == "accept"
    if mode == "accept_correct":
        return value in {"accept", "correct"}
    return True


def _export_triple_fields(decision: dict[str, Any], review_export_mode: str) -> tuple[str, str, str]:
    triple = decision.get("triple", {})
    source = triple
    if review_export_mode == "surface":
        metadata = triple.get("metadata", {})
        if isinstance(metadata, dict):
            original = metadata.get("review_original_triple")
            if isinstance(original, dict):
                source = original
    rel = str(source.get("relation", "")).replace("_", " ").strip()
    if rel == "<be>":
        rel = ""
    arg1 = str(source.get("subject", "")).strip()
    arg2 = str(source.get("object", "")).strip()
    return arg1, rel, arg2


def main() -> None:
    args = parse_args()
    result_path = Path(args.result_json).resolve()
    sample_outputs = _load_sample_outputs(result_path, args.sample_jsonl)

    excluded = set(OFFICIAL_EXPORT_PROFILE["exclude_extractors"])
    excluded |= {name.strip().lower() for name in args.exclude_extractors if name.strip()}
    confidence_field = args.confidence_field
    if confidence_field == "auto":
        confidence_field = str(OFFICIAL_EXPORT_PROFILE.get("confidence_field", "trusted"))
    decision_filter = str(args.decision_filter).strip().lower()
    if decision_filter == "auto":
        decision_filter = str(OFFICIAL_EXPORT_PROFILE["decision_filter"])
    top_k = args.top_k_per_sentence if args.top_k_per_sentence >= 0 else int(OFFICIAL_EXPORT_PROFILE["top_k_per_sentence"])
    apply_precision_guard = bool(OFFICIAL_EXPORT_PROFILE["apply_precision_guard"]) and not args.disable_precision_guard
    review_export_mode = args.review_export_mode
    if review_export_mode == "auto":
        review_export_mode = str(OFFICIAL_EXPORT_PROFILE.get("review_export_mode", "surface"))

    export_path = Path(args.export_tsv).resolve() if args.export_tsv else result_path.with_name(
        result_path.stem + f".official_{confidence_field}.tsv"
    )
    pr_out = Path(args.pr_out).resolve() if args.pr_out else result_path.with_name(
        result_path.stem + f".official_{confidence_field}.pr.tsv"
    )

    rows: list[tuple[str, float, str]] = []
    for sample in sample_outputs:
        sent = str(sample.get("text", "")).strip()
        if not sent:
            continue
        for decision in sample.get("decisions", []):
            if not _decision_allowed(decision, decision_filter):
                continue
            triple = decision.get("triple", {})
            extractor = str(triple.get("extractor", "")).strip().lower()
            if extractor in excluded:
                continue
            if apply_precision_guard and decision_has_precision_risk(decision):
                continue
            conf = _select_confidence(decision, confidence_field)
            conf = max(0.0, min(1.0, conf))
            arg1, rel, arg2 = _export_triple_fields(decision, review_export_mode)
            if not rel or not arg1 or not arg2:
                continue
            rows.append((sent, conf, "\t".join([sent, f"{conf:.6f}", rel, arg1, arg2])))

    export_path.write_text("\n".join(cap_per_sentence(rows, top_k=top_k)), encoding="utf-8")

    gold_path = Path(args.gold).resolve()
    cmd = [
        "py",
        "-3",
        "-X",
        "utf8",
        "carb.py",
        f"--gold={gold_path}",
        f"--tabbed={export_path}",
        f"--out={pr_out}",
    ]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    completed = subprocess.run(
        cmd,
        cwd=CARB_ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    print(completed.stdout.strip())
    print(f"Exported predictions: {export_path}")
    print(f"Saved PR curve: {pr_out}")


if __name__ == "__main__":
    main()
