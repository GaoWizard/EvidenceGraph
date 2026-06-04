from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from trusted_kg.benchmark_data import ensure_benchmark_datasets
from trusted_kg.config import PipelineConfig, get_logger
from trusted_kg.datasets import DEFAULT_DATASET_PATHS, load_samples
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.profiles import apply_dataset_profile

logger = get_logger("StageAblation")


VARIANTS = {
    "full": {
        "description": "All stages enabled.",
        "apply": lambda cfg: None,
    },
    "stage1_primary_only": {
        "description": "Ablate Stage 1 multi-granularity design. Keep only the primary extractor.",
        "apply": lambda cfg: setattr(cfg.ablation, "stage1_multigranularity", False),
    },
    "no_stage2": {
        "description": "Ablate Stage 2. Score candidates by extraction confidence only.",
        "apply": lambda cfg: setattr(cfg.ablation, "stage2_enabled", False),
    },
    "no_calibration": {
        "description": "Ablate Platt/isotonic calibration while keeping the risk controller.",
        "apply": lambda cfg: setattr(cfg.ablation, "calibration_enabled", False),
    },
    "no_risk_control": {
        "description": "Ablate multi-threshold risk control; use a single calibrated-score threshold.",
        "apply": lambda cfg: setattr(cfg.ablation, "risk_control_enabled", False),
    },
    "no_reviewer": {
        "description": "Ablate second-pass review for provisional correct candidates.",
        "apply": lambda cfg: setattr(cfg.llm, "correct_review_enabled", False),
    },
    "no_graph_consistency": {
        "description": "Ablate graph-density, path-support, and graph-consistency evidence features.",
        "apply": lambda cfg: setattr(cfg.ablation, "graph_features_enabled", False),
    },
    "no_llm_verification": {
        "description": "Ablate LLM support/refutation verification in the evidence vector.",
        "apply": lambda cfg: setattr(cfg.llm, "llm_verifier_enabled", False),
    },
    "no_stage3": {
        "description": "Ablate Stage 3. Skip calibration and risk control; use raw-score thresholding.",
        "apply": lambda cfg: setattr(cfg.ablation, "stage3_enabled", False),
    },
    "no_stage4": {
        "description": "Ablate Stage 4 trusted-KG feedback. No graph accumulation during decoding.",
        "apply": lambda cfg: setattr(cfg.ablation, "stage4_enabled", False),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run stage-level ablation experiments for the Trusted KG pipeline.",
    )
    parser.add_argument(
        "--dataset",
        choices=["mini", "webnlg", "kelm", "carb", "oie2016", "re_oie2016", "lsoie", "nyt10", "custom"],
        default="kelm",
        help="Dataset key.",
    )
    parser.add_argument(
        "--dataset-path",
        default="",
        help="Optional dataset path for webnlg/custom datasets.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=120,
        help="Maximum number of samples. Set <=0 for all.",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["auto", "mock", "api"],
        default="mock",
        help="LLM mode. mock is recommended for repeatable ablations.",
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
        "--calibration",
        choices=["platt", "isotonic"],
        default="platt",
        help="Calibration method for full/no_stage2/no_stage4 runs.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/stage_ablation",
        help="Directory to save ablation outputs.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANTS.keys()),
        choices=list(VARIANTS.keys()),
        help="Ablation variants to run.",
    )
    parser.add_argument(
        "--run-name",
        default="",
        help="Stable run name used for resumable outputs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed per-variant outputs when they already exist.",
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
    if args.disable_correct_review:
        cfg.llm.correct_review_enabled = False
    if args.correct_review_batch_size is not None:
        cfg.llm.correct_review_batch_size = max(1, int(args.correct_review_batch_size))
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


def summarize_result(name: str, description: str, result: dict) -> dict:
    metrics = result.get("metrics", {})
    openie = metrics.get("openie", {})
    conf = metrics.get("confidence", {})
    kg = metrics.get("kg_quality", {})
    stage2 = metrics.get("stage2_ranking", {})
    counts = result.get("kg_counts", {})
    decisions = sum(len(row.get("decisions", [])) for row in result.get("sample_outputs", []))
    return {
        "variant": name,
        "description": description,
        "config": result.get("config", {}),
        "sample_count": int(result.get("sample_count", 0)),
        "candidate_count": decisions,
        "kg_counts": counts,
        "metrics": {
            "openie_precision": float(openie.get("precision", 0.0)),
            "openie_recall": float(openie.get("recall", 0.0)),
            "openie_f1": float(openie.get("f1", 0.0)),
            "confidence_auc_pr": float(conf.get("auc_pr", 0.0)),
            "confidence_ece": float(conf.get("ece", 0.0)),
            "kg_hits1": float(kg.get("hits@1", 0.0)),
            "kg_hits3": float(kg.get("hits@3", 0.0)),
            "kg_hits10": float(kg.get("hits@10", 0.0)),
            "kg_mrr": float(kg.get("mrr", 0.0)),
            "stage2_raw_auc_pr": float(stage2.get("raw_auc_pr", 0.0)),
            "stage2_base_auc_pr": float(stage2.get("extraction_confidence_auc_pr", 0.0)),
            "stage2_delta_auc_pr": float(stage2.get("delta_vs_extraction_confidence", 0.0)),
        },
        "complementarity": result.get("complementarity", {}),
    }


def build_deltas(rows: list[dict]) -> list[dict]:
    baseline = next((row for row in rows if row["variant"] == "full"), None)
    if baseline is None:
        return rows
    base_metrics = baseline["metrics"]
    for row in rows:
        row["delta_vs_full"] = {
            key: float(row["metrics"][key] - base_metrics[key])
            for key in base_metrics
        }
    return rows


def to_markdown(rows: list[dict]) -> str:
    header = [
        "| Variant | OpenIE F1 | Precision | Recall | Conf AUC | Stage2 Raw AUC | Stage2 Delta | ECE | KG MRR | Accepted | LowConf | Rejected |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    body = []
    for row in rows:
        metrics = row["metrics"]
        counts = row["kg_counts"]
        body.append(
            "| {variant} | {f1:.4f} | {p:.4f} | {r:.4f} | {auc:.4f} | {s2auc:.4f} | {s2delta:.4f} | {ece:.4f} | {mrr:.4f} | {accepted} | {low} | {rejected} |".format(
                variant=row["variant"],
                f1=metrics["openie_f1"],
                p=metrics["openie_precision"],
                r=metrics["openie_recall"],
                auc=metrics["confidence_auc_pr"],
                s2auc=metrics["stage2_raw_auc_pr"],
                s2delta=metrics["stage2_delta_auc_pr"],
                ece=metrics["confidence_ece"],
                mrr=metrics["kg_mrr"],
                accepted=counts.get("accepted", 0),
                low=counts.get("low_confidence", 0),
                rejected=counts.get("rejected", 0),
            )
        )
    return "\n".join(header + body) + "\n"


def write_outputs(
    *,
    out_dir: Path,
    dataset_key: str,
    run_id: str,
    base_cfg: PipelineConfig,
    samples: list,
    rows_by_variant: dict[str, dict],
    detailed_results: dict[str, dict],
    requested_variants: list[str],
) -> tuple[Path, Path]:
    ordered_rows = [copy.deepcopy(rows_by_variant[name]) for name in requested_variants if name in rows_by_variant]
    final_rows = build_deltas(ordered_rows)
    summary_path = out_dir / f"stage_ablation_{dataset_key}_{run_id}.json"
    markdown_path = out_dir / f"stage_ablation_{dataset_key}_{run_id}.md"
    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_key,
        "dataset_path": base_cfg.dataset_path,
        "sample_count": len(samples),
        "llm_mode": base_cfg.llm.mode,
        "variants": final_rows,
        "details": detailed_results,
        "completed_variants": [name for name in requested_variants if name in rows_by_variant],
    }
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(to_markdown(final_rows), encoding="utf-8")
    return summary_path, markdown_path


def main() -> None:
    args = parse_args()
    base_cfg = build_config(args)
    dataset_key = base_cfg.dataset
    if dataset_key == "custom" and not base_cfg.dataset_path:
        raise ValueError("custom dataset requires --dataset-path")
    if dataset_key in {"carb", "oie2016", "re_oie2016", "lsoie", "nyt10"}:
        ensure_benchmark_datasets([dataset_key])
    samples = load_samples(dataset=dataset_key, dataset_path=base_cfg.dataset_path, max_samples=base_cfg.max_samples)
    logger.info("Loaded %s samples for dataset=%s", len(samples), dataset_key)

    run_id = args.run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_by_variant: dict[str, dict] = {}
    detailed_results: dict[str, dict] = {}
    for variant in args.variants:
        variant_path = out_dir / f"stage_ablation_{dataset_key}_{run_id}.{variant}.json"
        if args.resume and variant_path.exists():
            logger.info("Reusing variant=%s from %s", variant, variant_path)
            variant_payload = json.loads(variant_path.read_text(encoding="utf-8"))
            rows_by_variant[variant] = dict(variant_payload.get("summary", {}))
            detailed_results[variant] = dict(variant_payload.get("result", {}))
            write_outputs(
                out_dir=out_dir,
                dataset_key=dataset_key,
                run_id=run_id,
                base_cfg=base_cfg,
                samples=samples,
                rows_by_variant=rows_by_variant,
                detailed_results=detailed_results,
                requested_variants=args.variants,
            )
            continue
        cfg = copy.deepcopy(base_cfg)
        VARIANTS[variant]["apply"](cfg)
        logger.info("Running variant=%s ablation=%s", variant, cfg.ablation)
        result = TrustedKGPipeline(cfg).run(samples)
        summary_row = summarize_result(variant, VARIANTS[variant]["description"], result)
        rows_by_variant[variant] = summary_row
        detailed_results[variant] = result
        variant_path.write_text(
            json.dumps(
                {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "dataset": dataset_key,
                    "variant": variant,
                    "summary": summary_row,
                    "result": result,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        summary_path, markdown_path = write_outputs(
            out_dir=out_dir,
            dataset_key=dataset_key,
            run_id=run_id,
            base_cfg=base_cfg,
            samples=samples,
            rows_by_variant=rows_by_variant,
            detailed_results=detailed_results,
            requested_variants=args.variants,
        )
        logger.info("Updated ablation summary after variant=%s", variant)
    summary_path, markdown_path = write_outputs(
        out_dir=out_dir,
        dataset_key=dataset_key,
        run_id=run_id,
        base_cfg=base_cfg,
        samples=samples,
        rows_by_variant=rows_by_variant,
        detailed_results=detailed_results,
        requested_variants=args.variants,
    )
    print(f"Saved summary: {summary_path}")
    print(f"Saved table: {markdown_path}")


if __name__ == "__main__":
    main()
