from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from main import save_result
from trusted_kg.benchmark_data import ensure_benchmark_datasets, select_diverse_samples
from trusted_kg.config import PipelineConfig, PROJECT_ROOT, get_logger
from trusted_kg.datasets import load_samples
from trusted_kg.method_evaluation import evaluate_raw_candidates
from trusted_kg.openie_stage import MultiGranularityExtractor
from trusted_kg.paper_methods import CoDeKGMethod, EDCMethod
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.profiles import apply_dataset_profile

logger = get_logger("MainMethodBenchmark")

DEFAULT_DATASETS = ["carb", "oie2016", "re_oie2016"]
DEFAULT_METHODS = ["kgc_default", "traditional_nlp", "llm_zero_shot", "llm_one_shot", "edc", "codekg"]

METHOD_LABELS = {
    "kgc_default": "KGC Default (structured + LLM-aux + trusted backend)",
    "traditional_nlp": "StructuredTupleExtractor only",
    "llm_zero_shot": "LLMExtractor zero-shot only",
    "llm_one_shot": "LLMExtractor one-shot only",
    "edc": "EDC-style extractor only",
    "codekg": "CoDe-KG-style extractor only",
}

DATASET_LABELS = {
    "carb": "CaRB",
    "oie2016": "OIE2016",
    "re_oie2016": "Re-OIE2016",
}

OFFICIAL_CONFIDENCE_FIELDS = {
    "carb": "raw",
    "oie2016": "raw",
    "re_oie2016": "extraction",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the main three-dataset method comparison with official OpenIE scorers.",
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, choices=DEFAULT_DATASETS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=DEFAULT_METHODS)
    parser.add_argument("--sample-size", type=int, default=50, help="Used only when --full is not set.")
    parser.add_argument("--full", action="store_true", help="Run on the full dataset.")
    parser.add_argument("--llm-mode", choices=["auto", "mock", "api"], default="api")
    parser.add_argument("--output-dir", default="results/main_method_benchmark")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _build_config(dataset: str, *, output_dir: Path, llm_mode: str, seed: int) -> PipelineConfig:
    cfg = PipelineConfig(
        dataset=dataset,
        dataset_path="",
        max_samples=None,
        seed=seed,
        output_dir=str(output_dir),
    )
    cfg.llm.dataset_hint = dataset
    if llm_mode != "auto":
        cfg.llm.mode = llm_mode
    apply_dataset_profile(cfg, dataset)
    cfg.ensure_dirs()
    return cfg


def _run_kgc_default(dataset: str, samples: list, *, output_dir: Path, llm_mode: str, seed: int) -> tuple[dict, Path, Path]:
    cfg = _build_config(dataset, output_dir=output_dir, llm_mode=llm_mode, seed=seed)
    result = TrustedKGPipeline(cfg).run(samples)
    result["method"] = "kgc_default"
    summary_path, sample_path = save_result(result, str(output_dir))
    return result, summary_path, sample_path


def _run_traditional_nlp(dataset: str, samples: list, *, output_dir: Path, seed: int) -> tuple[dict, Path, Path]:
    cfg = _build_config(dataset, output_dir=output_dir, llm_mode="mock", seed=seed)
    cfg.llm.primary_backend = "structured"
    cfg.llm.clause_mode = "off"
    cfg.llm.llm_fallback_mode = "off"
    cfg.llm.grounded_llm_enabled = False
    cfg.llm.preprocess_enabled = False
    extractor = MultiGranularityExtractor(cfg.llm)
    candidate_groups = [extractor.extract(sample.text, multigranularity=True)[0] for sample in samples]
    result = evaluate_raw_candidates(method_name="traditional_nlp", samples=samples, candidate_groups=candidate_groups)
    summary_path, sample_path = save_result(result, str(output_dir))
    return result, summary_path, sample_path


def _run_llm_baseline(
    dataset: str,
    samples: list,
    *,
    prompt_variant: str,
    output_dir: Path,
    llm_mode: str,
    seed: int,
) -> tuple[dict, Path, Path]:
    cfg = _build_config(dataset, output_dir=output_dir, llm_mode=llm_mode, seed=seed)
    cfg.llm.primary_backend = "llm"
    cfg.llm.prompt_variant = prompt_variant
    cfg.llm.self_consistency_samples = 1
    cfg.llm.clause_mode = "off"
    cfg.llm.llm_fallback_mode = "off"
    cfg.llm.grounded_llm_enabled = False
    cfg.llm.preprocess_enabled = False
    extractor = MultiGranularityExtractor(cfg.llm)
    candidate_groups = [extractor.extract(sample.text, multigranularity=False)[0] for sample in samples]
    method_name = "llm_one_shot" if prompt_variant == "generic_oneshot_v1" else "llm_zero_shot"
    result = evaluate_raw_candidates(method_name=method_name, samples=samples, candidate_groups=candidate_groups)
    summary_path, sample_path = save_result(result, str(output_dir))
    return result, summary_path, sample_path


def _run_paper_method(
    dataset: str,
    samples: list,
    *,
    method: str,
    output_dir: Path,
    llm_mode: str,
    seed: int,
) -> tuple[dict, Path, Path]:
    cfg = _build_config(dataset, output_dir=output_dir, llm_mode=llm_mode, seed=seed)
    if method == "edc":
        predictor = EDCMethod(cfg.llm, dataset=dataset)
    elif method == "codekg":
        predictor = CoDeKGMethod(cfg.llm)
    else:
        raise ValueError(f"Unsupported paper method: {method}")
    result = evaluate_raw_candidates(method_name=method, samples=samples, candidate_groups=predictor.predict_samples(samples))
    summary_path, sample_path = save_result(result, str(output_dir))
    return result, summary_path, sample_path


def _run_method(
    method: str,
    dataset: str,
    samples: list,
    *,
    output_dir: Path,
    llm_mode: str,
    seed: int,
) -> tuple[dict, Path, Path]:
    if method == "kgc_default":
        return _run_kgc_default(dataset, samples, output_dir=output_dir, llm_mode=llm_mode, seed=seed)
    if method == "traditional_nlp":
        return _run_traditional_nlp(dataset, samples, output_dir=output_dir, seed=seed)
    if method == "llm_zero_shot":
        return _run_llm_baseline(
            dataset,
            samples,
            prompt_variant="default",
            output_dir=output_dir,
            llm_mode=llm_mode,
            seed=seed,
        )
    if method == "llm_one_shot":
        return _run_llm_baseline(
            dataset,
            samples,
            prompt_variant="generic_oneshot_v1",
            output_dir=output_dir,
            llm_mode=llm_mode,
            seed=seed,
        )
    if method in {"edc", "codekg"}:
        return _run_paper_method(dataset, samples, method=method, output_dir=output_dir, llm_mode=llm_mode, seed=seed)
    raise ValueError(f"Unsupported method: {method}")


def _parse_pr_curve(pr_path: Path) -> dict[str, float]:
    best = {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "confidence": 0.0,
    }
    with pr_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if not row:
                continue
            try:
                precision = float(row.get("Precision", 0.0) or 0.0)
                recall = float(row.get("Recall", 0.0) or 0.0)
            except Exception:
                continue
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            confidence = 0.0
            try:
                confidence = float(row.get("Confidence", 0.0) or 0.0)
            except Exception:
                confidence = 0.0
            if f1 > best["f1"]:
                best = {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "confidence": confidence,
                }
    return best


def _run_official_eval(dataset: str, result_json: Path, out_dir: Path) -> dict[str, object]:
    export_path = out_dir / f"{dataset}_official_export.tsv"
    pr_path = out_dir / f"{dataset}_official_pr.tsv"
    confidence_field = OFFICIAL_CONFIDENCE_FIELDS.get(dataset, "trusted")
    if dataset == "carb":
        cmd = [
            "py",
            "-3",
            "run_carb_official_eval.py",
            "--result-json",
            str(result_json),
            "--confidence-field",
            confidence_field,
            "--export-tsv",
            str(export_path),
            "--pr-out",
            str(pr_path),
        ]
        subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        metrics = _parse_pr_curve(pr_path)
        metrics["metric_name"] = "carb_official_pr"
        metrics["artifact_path"] = str(pr_path)
        return metrics
    if dataset in {"oie2016", "re_oie2016"}:
        cmd = [
            "py",
            "-3",
            "run_oie_official_eval.py",
            "--benchmark",
            dataset,
            "--result-json",
            str(result_json),
            "--confidence-field",
            confidence_field,
            "--export-tsv",
            str(export_path),
            "--pr-out",
            str(pr_path),
        ]
        subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        metrics = _parse_pr_curve(pr_path)
        metrics["metric_name"] = f"{dataset}_official_pr"
        metrics["artifact_path"] = str(pr_path)
        return metrics
    raise ValueError(f"Unsupported official benchmark: {dataset}")


def _internal_metrics(result: dict) -> dict[str, float]:
    metrics = result.get("metrics", {})
    openie = metrics.get("openie", {})
    confidence = metrics.get("confidence", {})
    kg = metrics.get("kg_quality", {})
    return {
        "openie_precision": float(openie.get("precision", 0.0)),
        "openie_recall": float(openie.get("recall", 0.0)),
        "openie_f1": float(openie.get("f1", 0.0)),
        "auc_pr": float(confidence.get("auc_pr", 0.0)),
        "ece": float(confidence.get("ece", 0.0)),
        "kg_mrr": float(kg.get("mrr", 0.0)),
    }


def _discover_existing_result(method_dir: Path) -> tuple[dict, Path, Path] | None:
    report_paths = sorted(
        method_dir.glob("trusted_kg_report_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not report_paths:
        return None
    result_json = report_paths[0]
    result = json.loads(result_json.read_text(encoding="utf-8"))
    sample_paths = sorted(
        method_dir.glob("trusted_kg_samples_*.jsonl"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    sample_jsonl = sample_paths[0] if sample_paths else Path("")
    return result, result_json, sample_jsonl


def _write_summary_markdown(rows: list[dict], path: Path) -> None:
    by_dataset: dict[str, list[dict]] = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(row)

    lines: list[str] = []
    lines.append("# Main Three-Dataset Benchmark Comparison")
    lines.append("")
    lines.append("## Official Metrics")
    lines.append("")
    lines.append("| Dataset | Method | Precision | Recall | F1 |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for dataset in DEFAULT_DATASETS:
        for row in sorted(by_dataset.get(dataset, []), key=lambda item: DEFAULT_METHODS.index(item["method"])):
            official = row["official"]
            lines.append(
                f"| {DATASET_LABELS.get(dataset, dataset)} | {METHOD_LABELS.get(row['method'], row['method'])} | "
                f"{official['precision']:.4f} | {official['recall']:.4f} | {official['f1']:.4f} |"
            )
    lines.append("")
    lines.append("## Internal Metrics")
    lines.append("")
    lines.append("| Dataset | Method | OpenIE F1 | AUC-PR | ECE | KG MRR |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for dataset in DEFAULT_DATASETS:
        for row in sorted(by_dataset.get(dataset, []), key=lambda item: DEFAULT_METHODS.index(item["method"])):
            internal = row["internal"]
            lines.append(
                f"| {DATASET_LABELS.get(dataset, dataset)} | {METHOD_LABELS.get(row['method'], row['method'])} | "
                f"{internal['openie_f1']:.4f} | {internal['auc_pr']:.4f} | {internal['ece']:.4f} | {internal['kg_mrr']:.4f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    datasets = [item.strip().lower() for item in args.datasets]
    methods = [item.strip().lower() for item in args.methods]

    ensure_benchmark_datasets(datasets)

    run_id = args.run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.output_dir) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    for dataset in datasets:
        all_samples = load_samples(dataset=dataset, dataset_path="", max_samples=None)
        eval_samples = (
            list(all_samples)
            if args.full
            else select_diverse_samples(all_samples, sample_size=max(1, args.sample_size), seed=args.seed)
        )
        logger.info("Dataset=%s sample_count=%s", dataset, len(eval_samples))
        for method in methods:
            method_dir = out_root / dataset / method
            method_dir.mkdir(parents=True, exist_ok=True)
            method_summary_path = method_dir / "method_summary.json"
            if args.resume and method_summary_path.exists():
                payload = json.loads(method_summary_path.read_text(encoding="utf-8"))
                summary_rows.append(payload)
                logger.info("Reused dataset=%s method=%s from %s", dataset, method, method_summary_path)
                continue
            if args.resume:
                existing = _discover_existing_result(method_dir)
                if existing is not None:
                    result, result_json, sample_jsonl = existing
                    logger.info("Recovered dataset=%s method=%s from %s", dataset, method, result_json)
                    official = _run_official_eval(dataset, result_json, method_dir)
                    payload = {
                        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "dataset": dataset,
                        "dataset_label": DATASET_LABELS.get(dataset, dataset),
                        "method": method,
                        "method_label": METHOD_LABELS.get(method, method),
                        "sample_count": len(eval_samples),
                        "full_dataset": bool(args.full),
                        "result_json": str(result_json),
                        "sample_jsonl": str(sample_jsonl),
                        "internal": _internal_metrics(result),
                        "official": official,
                    }
                    method_summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    summary_rows.append(payload)
                    continue

            logger.info("Running dataset=%s method=%s", dataset, method)
            result, result_json, sample_jsonl = _run_method(
                method,
                dataset,
                eval_samples,
                output_dir=method_dir,
                llm_mode=args.llm_mode,
                seed=args.seed,
            )
            official = _run_official_eval(dataset, result_json, method_dir)
            payload = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "dataset": dataset,
                "dataset_label": DATASET_LABELS.get(dataset, dataset),
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "sample_count": len(eval_samples),
                "full_dataset": bool(args.full),
                "result_json": str(result_json),
                "sample_jsonl": str(sample_jsonl),
                "internal": _internal_metrics(result),
                "official": official,
            }
            method_summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            summary_rows.append(payload)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "datasets": datasets,
        "methods": methods,
        "rows": summary_rows,
    }
    summary_path = out_root / "main_method_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = out_root / "main_method_benchmark_summary.md"
    _write_summary_markdown(summary_rows, markdown_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved markdown: {markdown_path}")


if __name__ == "__main__":
    main()
