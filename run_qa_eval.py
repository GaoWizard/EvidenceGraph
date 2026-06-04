from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from main import build_config, save_result
from trusted_kg.benchmark_data import ensure_benchmark_datasets
from trusted_kg.config import get_logger
from trusted_kg.datasets import load_samples
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.qa_eval import (
    build_claim_verification_benchmark,
    build_factoid_qa_benchmark,
    load_sample_outputs_jsonl,
    run_claim_verification_experiment,
    run_qa_experiment,
    save_json,
    save_jsonl,
)

logger = get_logger("RunQAEval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QA evaluation on top of raw / verified / trusted KG outputs.",
    )
    parser.add_argument(
        "--task",
        choices=["factoid", "claim"],
        default="factoid",
        help="Evaluation task.",
    )
    parser.add_argument(
        "--dataset",
        choices=["mini", "webnlg", "kelm", "carb", "oie2016", "re_oie2016", "lsoie", "nyt10", "custom"],
        default="webnlg",
        help="Dataset key.",
    )
    parser.add_argument(
        "--dataset-path",
        default="",
        help="Path for custom datasets.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=20,
        help="Max sample count for the KG pipeline. Set <=0 for all.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=40,
        help="Max QA question count after benchmark construction. Set <=0 for all.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["auto", "mock", "api"],
        default="auto",
        help="LLM mode used by the trusted KG pipeline.",
    )
    parser.add_argument(
        "--answer-mode",
        choices=["auto", "mock", "api"],
        default="auto",
        help="LLM mode used by the QA answerer.",
    )
    parser.add_argument(
        "--primary-backend",
        choices=["structured", "replay"],
        default="structured",
        help="Primary Stage-1 extractor backend.",
    )
    parser.add_argument(
        "--primary-backend-path",
        default="",
        help="Path to an external benchmark replay output when --primary-backend=replay.",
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
        "--systems",
        default="vanilla,text_rag,rag_kg_trusted,kg_raw,kg_verified,kg_trusted",
        help=(
            "Comma-separated QA systems to run. "
            "Supported values include vanilla, text_rag, rag_kg_raw, rag_kg_verified, "
            "rag_kg_trusted, kg_raw, kg_verified, kg_trusted."
        ),
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        default=3,
        help="Number of evidence items to retrieve per question.",
    )
    parser.add_argument(
        "--pipeline-samples-path",
        default="",
        help="Optional path to an existing trusted_kg_samples_*.jsonl file. If set, the KG pipeline is not rerun.",
    )
    parser.add_argument(
        "--keep-complex-answers",
        action="store_true",
        help="Keep long or multi-value answers in the QA benchmark.",
    )
    return parser.parse_args()


def print_summary(report: dict) -> None:
    print("\n" + "=" * 90)
    print(f"{str(report.get('task', 'qa')).upper()} Evaluation Summary")
    print("=" * 90)
    print(f"Benchmark size: {report.get('benchmark_size', 0)}")
    for system, metrics in report.get("metrics_by_system", {}).items():
        if report.get("task") == "claim":
            print(
                f"{system:12s} "
                f"acc={metrics.get('overall_accuracy', 0.0):.3f} "
                f"macro_f1={metrics.get('macro_f1', 0.0):.3f} "
                f"hall={metrics.get('hallucination_rate', 0.0):.3f} "
                f"trace={metrics.get('prediction_traceability_rate', 0.0):.3f} "
                f"ece={metrics.get('ece', 0.0):.3f}"
            )
        else:
            print(
                f"{system:12s} "
                f"cov={metrics.get('coverage', 0.0):.3f} "
                f"acc={metrics.get('overall_accuracy', 0.0):.3f} "
                f"ans_acc={metrics.get('answered_accuracy', 0.0):.3f} "
                f"hall={metrics.get('hallucination_rate', 0.0):.3f} "
                f"trace={metrics.get('supported_traceability_rate', 0.0):.3f} "
                f"ece={metrics.get('ece_answered', 0.0):.3f}"
            )


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    dataset_key = cfg.dataset
    if dataset_key == "custom" and not cfg.dataset_path:
        raise ValueError("custom dataset requires --dataset-path")
    if dataset_key in {"carb", "oie2016", "re_oie2016", "lsoie", "nyt10"}:
        ensure_benchmark_datasets([dataset_key])

    systems = [item.strip() for item in str(args.systems).split(",") if item.strip()]
    max_questions = args.max_questions if args.max_questions > 0 else None

    logger.info("Loading dataset: %s", dataset_key)
    samples = load_samples(dataset=dataset_key, dataset_path=cfg.dataset_path, max_samples=cfg.max_samples)
    logger.info("Loaded %s samples", len(samples))

    pipeline_summary_path = None
    pipeline_sample_path = None
    if args.pipeline_samples_path:
        sample_outputs = load_sample_outputs_jsonl(args.pipeline_samples_path)
        pipeline_sample_path = Path(args.pipeline_samples_path)
        logger.info("Loaded existing KG sample outputs from %s", pipeline_sample_path)
    else:
        logger.info("Running trusted KG pipeline before QA evaluation")
        kg_result = TrustedKGPipeline(cfg).run(samples)
        pipeline_summary_path, pipeline_sample_path = save_result(kg_result, cfg.output_dir)
        sample_outputs = kg_result.get("sample_outputs", [])
        logger.info("Saved KG summary to %s", pipeline_summary_path)
        logger.info("Saved KG sample outputs to %s", pipeline_sample_path)

    if args.task == "claim":
        benchmark = build_claim_verification_benchmark(
            samples,
            max_claims=max_questions,
            seed=cfg.seed,
            include_insufficient=True,
        )
    else:
        benchmark = build_factoid_qa_benchmark(
            samples,
            max_questions=max_questions,
            seed=cfg.seed,
            skip_complex_answers=not args.keep_complex_answers,
        )
    if not benchmark:
        raise RuntimeError("QA benchmark is empty after filtering. Try --keep-complex-answers or more samples.")
    logger.info("Constructed QA benchmark with %s questions", len(benchmark))

    answer_mode = args.answer_mode
    if answer_mode == "auto":
        answer_mode = cfg.llm.mode

    if args.task == "claim":
        qa_result = run_claim_verification_experiment(
            samples=samples,
            sample_outputs=sample_outputs,
            benchmark=benchmark,
            llm_config=cfg.llm,
            answer_mode=answer_mode,
            systems=systems,
            retrieval_top_k=max(1, args.retrieval_top_k),
            theta_low=cfg.thresholds.theta_low,
            theta_high=cfg.thresholds.theta_high,
            ece_bins=cfg.calibration.ece_bins,
        )
    else:
        qa_result = run_qa_experiment(
            samples=samples,
            sample_outputs=sample_outputs,
            benchmark=benchmark,
            llm_config=cfg.llm,
            answer_mode=answer_mode,
            systems=systems,
            retrieval_top_k=max(1, args.retrieval_top_k),
            theta_low=cfg.thresholds.theta_low,
            theta_high=cfg.thresholds.theta_high,
            ece_bins=cfg.calibration.ece_bins,
        )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    prefix = "claim_eval" if args.task == "claim" else "qa_eval"
    benchmark_prefix = "claim_benchmark" if args.task == "claim" else "qa_benchmark"
    benchmark_path = save_jsonl(root / f"{benchmark_prefix}_{run_id}.jsonl", [row.to_dict() for row in benchmark])
    details_path = save_jsonl(root / f"{prefix}_details_{run_id}.jsonl", qa_result["details"])

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": args.task,
        "dataset": dataset_key,
        "sample_count": len(samples),
        "benchmark_size": qa_result["benchmark_size"],
        "systems": systems,
        "llm_mode": cfg.llm.mode,
        "answer_mode": answer_mode,
        "retrieval_top_k": max(1, args.retrieval_top_k),
        "theta_low": cfg.thresholds.theta_low,
        "theta_high": cfg.thresholds.theta_high,
        "metrics_by_system": qa_result["metrics_by_system"],
        "pipeline_summary_path": str(pipeline_summary_path) if pipeline_summary_path else "",
        "pipeline_sample_path": str(pipeline_sample_path) if pipeline_sample_path else "",
        "benchmark_path": str(benchmark_path),
        "details_path": str(details_path),
        "config": cfg.to_dict(),
    }
    report_path = save_json(root / f"{prefix}_report_{run_id}.json", report_payload)

    print_summary(report_payload)
    print(f"\nSaved report: {report_path}")
    print(f"Saved details: {details_path}")
    print(f"Saved benchmark: {benchmark_path}")


if __name__ == "__main__":
    main()
