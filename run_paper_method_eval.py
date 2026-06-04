from __future__ import annotations

import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from trusted_kg.benchmark_data import ensure_benchmark_datasets, select_diverse_samples
from trusted_kg.config import PipelineConfig, get_logger
from trusted_kg.datasets import load_samples
from trusted_kg.method_evaluation import evaluate_raw_candidates
from trusted_kg.paper_methods import CoDeKGMethod, EDCMethod
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.profiles import apply_dataset_profile

logger = get_logger("PaperMethodEval")

DEFAULT_METHODS = ["kgc_baseline", "kgc_preprocess_nocoref", "kgc_preprocess_coref", "kgc_edc_primary", "codekg", "edc"]
DEFAULT_DATASETS = ["carb", "webnlg"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate KGC and paper-inspired baselines with KGC metrics.")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=DEFAULT_METHODS)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--llm-mode", choices=["mock", "api", "auto"], default="auto")
    parser.add_argument("--output-dir", default="results/paper_method_eval")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_config(args: argparse.Namespace, dataset: str) -> PipelineConfig:
    cfg = PipelineConfig(
        dataset=dataset,
        dataset_path="",
        max_samples=None,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    if args.llm_mode != "auto":
        cfg.llm.mode = args.llm_mode
    cfg.llm.dataset_hint = dataset
    profile_info = apply_dataset_profile(cfg, dataset)
    cfg.ensure_dirs()
    logger.info("Applied profile=%s settings=%s", profile_info["name"], profile_info["applied"])
    return cfg


def run_method(method: str, *, cfg: PipelineConfig, dataset: str, samples: list) -> dict:
    if method == "kgc_baseline":
        method_cfg = deepcopy(cfg)
        method_cfg.llm.preprocess_enabled = True
        method_cfg.llm.preprocess_clause_mode = "if_complex"
        method_cfg.llm.preprocess_coref_mode = "if_pronoun"
        method_cfg.llm.preprocess_integration_mode = "separate_source"
        result = TrustedKGPipeline(method_cfg).run(samples)
        result["method"] = method
        return result
    if method == "kgc_preprocess_coref":
        method_cfg = deepcopy(cfg)
        method_cfg.llm.preprocess_enabled = True
        method_cfg.llm.preprocess_clause_mode = "if_complex"
        method_cfg.llm.preprocess_coref_mode = "if_pronoun"
        method_cfg.llm.preprocess_integration_mode = "primary_input"
        result = TrustedKGPipeline(method_cfg).run(samples)
        result["method"] = method
        return result
    if method == "kgc_edc_primary":
        method_cfg = deepcopy(cfg)
        method_cfg.llm.primary_backend = "edc"
        method_cfg.llm.preprocess_enabled = False
        method_cfg.ablation.stage1_multigranularity = False
        result = TrustedKGPipeline(method_cfg).run(samples)
        result["method"] = method
        return result
    if method == "kgc_preprocess_nocoref":
        method_cfg = deepcopy(cfg)
        method_cfg.llm.preprocess_enabled = True
        method_cfg.llm.preprocess_clause_mode = "if_complex"
        method_cfg.llm.preprocess_coref_mode = "off"
        method_cfg.llm.preprocess_integration_mode = "primary_input"
        result = TrustedKGPipeline(method_cfg).run(samples)
        result["method"] = method
        return result
    if method == "codekg":
        predictor = CoDeKGMethod(cfg.llm)
        return evaluate_raw_candidates(method_name=method, samples=samples, candidate_groups=predictor.predict_samples(samples))
    if method == "edc":
        predictor = EDCMethod(cfg.llm, dataset=dataset)
        return evaluate_raw_candidates(method_name=method, samples=samples, candidate_groups=predictor.predict_samples(samples))
    raise ValueError(f"Unsupported method: {method}")


def summarize(result: dict) -> dict:
    metrics = result.get("metrics", {})
    openie = metrics.get("openie", {})
    confidence = metrics.get("confidence", {})
    kg = metrics.get("kg_quality", {})
    return {
        "method": result.get("method", ""),
        "sample_count": int(result.get("sample_count", 0)),
        "openie_f1": float(openie.get("f1", 0.0)),
        "openie_precision": float(openie.get("precision", 0.0)),
        "openie_recall": float(openie.get("recall", 0.0)),
        "confidence_auc_pr": float(confidence.get("auc_pr", 0.0)),
        "confidence_ece": float(confidence.get("ece", 0.0)),
        "kg_mrr": float(kg.get("mrr", 0.0)),
        "accepted": int(result.get("kg_counts", {}).get("accepted", 0)),
    }


def main() -> None:
    args = parse_args()
    datasets = [item.strip().lower() for item in args.datasets]
    benchmark_like = [d for d in datasets if d in {"carb", "oie2016", "re_oie2016", "lsoie", "nyt10"}]
    if benchmark_like:
        ensure_benchmark_datasets(benchmark_like)

    run_id = args.run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for dataset in datasets:
        cfg = build_config(args, dataset)
        all_samples = load_samples(dataset=dataset, dataset_path="", max_samples=None)
        eval_samples = list(all_samples) if args.full else select_diverse_samples(all_samples, sample_size=max(1, args.sample_size), seed=args.seed)
        dataset_rows = []
        dataset_details = {}
        for method in args.methods:
            logger.info("Running dataset=%s method=%s samples=%s", dataset, method, len(eval_samples))
            result = run_method(method, cfg=cfg, dataset=dataset, samples=eval_samples)
            result["method"] = method
            row = summarize(result)
            row["dataset"] = dataset
            dataset_rows.append(row)
            dataset_details[method] = result
            all_rows.append(row)
        payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset,
            "rows": dataset_rows,
            "details": dataset_details,
        }
        (out_root / f"paper_method_eval_{dataset}_{run_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": all_rows,
    }
    summary_path = out_root / f"paper_method_eval_summary_{run_id}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
