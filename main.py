from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from trusted_kg.config import PipelineConfig, get_logger
from trusted_kg.benchmark_data import ensure_benchmark_datasets
from trusted_kg.datasets import DEFAULT_DATASET_PATHS, load_samples
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.profiles import apply_dataset_profile

logger = get_logger("Main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trusted KG pipeline: OpenIE -> multi-evidence -> calibration -> KG.",
    )
    parser.add_argument(
        "--dataset",
        choices=["mini", "webnlg", "kelm", "carb", "oie2016", "re_oie2016", "lsoie", "nyt10", "custom"],
        default="mini",
        help="Dataset key.",
    )
    parser.add_argument(
        "--dataset-path",
        default="",
        help="Path for webnlg/custom datasets (json/jsonl).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=30,
        help="Max sample count. Set <=0 for all.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["auto", "mock", "api"],
        default="auto",
        help="LLM extractor mode. auto uses configured API key when available.",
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
        "--output-dir",
        default="results",
        help="Directory to save outputs.",
    )
    parser.add_argument(
        "--calibration",
        choices=["platt", "isotonic"],
        default="platt",
        help="Calibration method.",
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


def build_config(args: argparse.Namespace) -> PipelineConfig:
    dataset_path = args.dataset_path
    if not dataset_path and args.dataset in {"webnlg", "kelm"}:
        dataset_path = str(DEFAULT_DATASET_PATHS[args.dataset])
    cfg = PipelineConfig(
        dataset=("custom" if args.dataset == "custom" else args.dataset),
        dataset_path=dataset_path,
        max_samples=(args.max_samples if args.max_samples > 0 else None),
        output_dir=args.output_dir,
    )
    cfg.llm.dataset_hint = cfg.dataset
    if args.llm_mode != "auto":
        cfg.llm.mode = args.llm_mode
    cfg.llm.primary_backend = args.primary_backend
    cfg.llm.primary_backend_path = args.primary_backend_path
    cfg.llm.primary_backend_format = args.primary_backend_format
    if args.preprocess_enabled != "auto":
        cfg.llm.preprocess_enabled = args.preprocess_enabled == "on"
    cfg.llm.preprocess_clause_mode = args.preprocess_clause_mode
    cfg.llm.preprocess_coref_mode = args.preprocess_coref_mode
    cfg.llm.preprocess_integration_mode = args.preprocess_integration_mode
    cfg.calibration.method = args.calibration
    profile_info = apply_dataset_profile(cfg, cfg.dataset)
    cfg.ensure_dirs()
    logger.info("Applied profile=%s settings=%s", profile_info["name"], profile_info["applied"])
    return cfg


def save_result(result: dict, output_dir: str) -> tuple[Path, Path]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summary_path = root / f"trusted_kg_report_{run_id}.json"
    sample_path = root / f"trusted_kg_samples_{run_id}.jsonl"

    payload = dict(result)
    sample_outputs = payload.pop("sample_outputs", [])
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with sample_path.open("w", encoding="utf-8") as f:
        for row in sample_outputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return summary_path, sample_path


def print_summary(result: dict) -> None:
    metrics = result.get("metrics", {})
    openie = metrics.get("openie", {})
    conf = metrics.get("confidence", {})
    kg = metrics.get("kg_quality", {})
    print("\n" + "=" * 74)
    print("Trusted KG Pipeline Summary")
    print("=" * 74)
    print(f"Samples: {result.get('sample_count', 0)}")
    print(f"KG counts: {result.get('kg_counts', {})}")
    print(
        "OpenIE Precision / Recall / F1: "
        f"{openie.get('precision', 0.0):.4f} / "
        f"{openie.get('recall', 0.0):.4f} / "
        f"{openie.get('f1', 0.0):.4f}"
    )
    print(
        "Confidence AUC-PR / ECE: "
        f"{conf.get('auc_pr', 0.0):.4f} / {conf.get('ece', 0.0):.4f}"
    )
    print(
        "KG Hits@1/3/10 / MRR: "
        f"{kg.get('hits@1', 0.0):.4f} / "
        f"{kg.get('hits@3', 0.0):.4f} / "
        f"{kg.get('hits@10', 0.0):.4f} / "
        f"{kg.get('mrr', 0.0):.4f}"
    )
    print(f"Complementarity: {result.get('complementarity', {}).get('avg_per_sample', {})}")


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    dataset_key = cfg.dataset
    if dataset_key == "custom" and not cfg.dataset_path:
        raise ValueError("custom dataset requires --dataset-path")
    if dataset_key in {"carb", "oie2016", "re_oie2016", "lsoie", "nyt10"}:
        ensure_benchmark_datasets([dataset_key])
    logger.info("Loading dataset: %s", dataset_key)
    logger.info("LLM mode=%s model=%s", cfg.llm.mode, cfg.llm.model)
    samples = load_samples(dataset=dataset_key, dataset_path=cfg.dataset_path, max_samples=cfg.max_samples)
    logger.info("Loaded %s samples", len(samples))
    result = TrustedKGPipeline(cfg).run(samples)
    print_summary(result)
    summary_path, sample_path = save_result(result, cfg.output_dir)
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved sample details: {sample_path}")


if __name__ == "__main__":
    main()
