from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from trusted_kg.lsoie_exact_eval import evaluate_lsoie_exact_from_result, load_result_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paper-aligned LSOIE exact tuple evaluation.")
    parser.add_argument(
        "--result-json",
        required=True,
        help="Path to an existing pipeline result JSON such as cross_eval_lsoie_*.json.",
    )
    parser.add_argument(
        "--split",
        default="wiki_test",
        choices=["wiki_test", "wiki_train", "science_test", "science_train"],
        help="LSOIE split to evaluate against.",
    )
    parser.add_argument(
        "--score-field",
        default="extraction_confidence",
        choices=["extraction_confidence", "calibrated_confidence", "raw_score"],
        help="Which confidence field to use for the PR curve.",
    )
    parser.add_argument(
        "--group-mode",
        default="hybrid",
        choices=["subject_relation", "triple", "hybrid"],
        help="How to map predicted triples to tuples.",
    )
    parser.add_argument(
        "--confidence-aggregation",
        default="min",
        choices=["min", "mean", "max"],
        help="How to combine triple confidences when tuples are grouped.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to save the evaluation report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_json = load_result_json(args.result_json)
    report = evaluate_lsoie_exact_from_result(
        result_json,
        split=args.split,
        score_field=args.score_field,
        group_mode=args.group_mode,
        confidence_aggregation=args.confidence_aggregation,
    )
    report["source_result_json"] = str(Path(args.result_json).resolve())
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    source_stem = Path(args.result_json).stem
    out_path = out_dir / f"lsoie_paper_eval_{source_stem}_{stamp}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved report: {out_path}")


if __name__ == "__main__":
    main()
