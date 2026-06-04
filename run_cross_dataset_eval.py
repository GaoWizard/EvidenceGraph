from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from trusted_kg.benchmark_data import ensure_benchmark_datasets, select_diverse_samples
from trusted_kg.config import PipelineConfig, get_logger
from trusted_kg.datasets import load_samples
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.profiles import apply_dataset_profile
from trusted_kg.types import normalize_relation

logger = get_logger("CrossDatasetEval")


DEFAULT_DATASETS = ["carb", "oie2016", "re_oie2016", "lsoie", "nyt10", "webnlg"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-dataset evaluation with unified adapters.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="Datasets to evaluate.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Approximate sample size for each dataset. Ignored when --full is set.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Evaluate the full dataset instead of sampled subsets.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["mock", "api", "auto"],
        default="auto",
        help="LLM mode.",
    )
    parser.add_argument(
        "--primary-backend",
        choices=["structured", "llm", "replay", "edc", "codekg"],
        default="structured",
        help="Primary Stage-1 extractor backend.",
    )
    parser.add_argument(
        "--primary-backend-path",
        default="",
        help="Path to an external benchmark replay output file when --primary-backend=replay.",
    )
    parser.add_argument(
        "--primary-backend-format",
        choices=["auto", "detie_tabbed", "allennlp"],
        default="auto",
        help="Format of the replay file when --primary-backend=replay.",
    )
    parser.add_argument(
        "--self-consistency-samples",
        type=int,
        default=None,
        help="Override LLM self-consistency sample count.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Output directory.",
    )
    parser.add_argument(
        "--run-name",
        default="",
        help="Stable run name used for resumable outputs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing per-dataset reports when they already exist.",
    )
    parser.add_argument(
        "--calibration",
        choices=["platt", "isotonic"],
        default="platt",
        help="Calibration method.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Sampling seed.",
    )
    parser.add_argument(
        "--disable-correct-review",
        action="store_true",
        help="Disable second-pass API review for provisional correct candidates.",
    )
    parser.add_argument(
        "--correct-review-batch-size",
        type=int,
        default=None,
        help="Batch size for second-pass correct review API calls.",
    )
    parser.add_argument(
        "--preprocess-enabled",
        choices=["auto", "on", "off"],
        default="auto",
        help="Enable or disable Stage-1 preprocessing.",
    )
    parser.add_argument(
        "--preprocess-clause-mode",
        choices=["off", "always", "if_complex"],
        default="if_complex",
        help="When to decompose complex sentences into atomic units before extraction.",
    )
    parser.add_argument(
        "--preprocess-coref-mode",
        choices=["off", "always", "if_pronoun"],
        default="if_pronoun",
        help="When to run coreference resolution before extraction.",
    )
    parser.add_argument(
        "--preprocess-integration-mode",
        choices=["separate_source", "primary_input"],
        default="primary_input",
        help="Whether atomic units are treated as a separate source or as direct extractor inputs.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace, dataset: str) -> PipelineConfig:
    cfg = PipelineConfig(
        dataset=dataset,
        dataset_path="",
        max_samples=None,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    cfg.llm.dataset_hint = dataset
    if args.llm_mode != "auto":
        cfg.llm.mode = args.llm_mode
    if args.self_consistency_samples is not None:
        cfg.llm.self_consistency_samples = max(1, int(args.self_consistency_samples))
    cfg.llm.primary_backend = args.primary_backend
    cfg.llm.primary_backend_path = args.primary_backend_path
    cfg.llm.primary_backend_format = args.primary_backend_format
    if args.preprocess_enabled != "auto":
        cfg.llm.preprocess_enabled = args.preprocess_enabled == "on"
    cfg.llm.preprocess_clause_mode = args.preprocess_clause_mode
    cfg.llm.preprocess_coref_mode = args.preprocess_coref_mode
    cfg.llm.preprocess_integration_mode = args.preprocess_integration_mode
    if args.disable_correct_review:
        cfg.llm.correct_review_enabled = False
    if args.correct_review_batch_size is not None:
        cfg.llm.correct_review_batch_size = max(1, int(args.correct_review_batch_size))
    cfg.calibration.method = args.calibration
    profile_info = apply_dataset_profile(cfg, dataset)
    cfg.ensure_dirs()
    logger.info("Applied profile=%s settings=%s", profile_info["name"], profile_info["applied"])
    return cfg


def _summary_row_from_result(
    dataset: str,
    result: dict,
    all_samples: list,
    eval_samples: list,
) -> dict:
    metrics = result.get("metrics", {})
    total_relations = {
        normalize_relation(triple[1])
        for sample in all_samples
        for triple in sample.triples
        if len(triple) >= 3
    }
    selected_relations = {
        normalize_relation(triple[1])
        for sample in eval_samples
        for triple in sample.triples
        if len(triple) >= 3
    }
    relation_coverage = (
        len(selected_relations) / len(total_relations)
        if total_relations
        else 0.0
    )
    return {
        "dataset": dataset,
        "sample_count": result.get("sample_count", 0),
        "openie": metrics.get("openie", {}),
        "confidence": metrics.get("confidence", {}),
        "kg_quality": metrics.get("kg_quality", {}),
        "kg_counts": result.get("kg_counts", {}),
        "complementarity": result.get("complementarity", {}).get("avg_per_sample", {}),
        "dataset_diversity": {
            "selected_samples": len(eval_samples),
            "total_samples_available": len(all_samples),
            "selected_unique_relations": len(selected_relations),
            "total_unique_relations": len(total_relations),
            "relation_coverage": relation_coverage,
        },
    }


def main() -> None:
    args = parse_args()
    datasets = [d.strip().lower() for d in args.datasets]

    benchmark_like = [d for d in datasets if d in {"carb", "oie2016", "re_oie2016", "lsoie", "nyt10"}]
    if benchmark_like:
        ensure_benchmark_datasets(benchmark_like)

    run_id = args.run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    summary_path = out_root / f"cross_eval_summary_{run_id}.json"

    for dataset in datasets:
        detail_path = out_root / f"cross_eval_{dataset}_{run_id}.json"
        logger.info("Evaluating dataset=%s", dataset)
        all_samples = load_samples(dataset=dataset, dataset_path="", max_samples=None)
        eval_samples = (
            list(all_samples)
            if args.full
            else select_diverse_samples(
                all_samples,
                sample_size=max(1, args.sample_size),
                seed=args.seed,
            )
        )
        if args.resume and detail_path.exists():
            logger.info("Reusing existing report for dataset=%s from %s", dataset, detail_path)
            result = json.loads(detail_path.read_text(encoding="utf-8"))
            summary_rows.append(_summary_row_from_result(dataset, result, all_samples, eval_samples))
            summary_path.write_text(
                json.dumps(summary_rows, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            continue
        cfg = build_config(args, dataset)
        logger.info(
            "Running dataset=%s samples=%s llm_mode=%s model=%s self_consistency=%s",
            dataset,
            len(eval_samples),
            cfg.llm.mode,
            cfg.llm.model,
            cfg.llm.self_consistency_samples,
        )
        result = TrustedKGPipeline(cfg).run(eval_samples)
        row = _summary_row_from_result(dataset, result, all_samples, eval_samples)
        summary_rows.append(row)

        detail_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved dataset report: %s", detail_path)
        summary_path.write_text(
            json.dumps(summary_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Updated summary: %s", summary_path)

    summary_path.write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary_rows, ensure_ascii=False, indent=2))
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
