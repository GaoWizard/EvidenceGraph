from __future__ import annotations

import argparse
import json
from datetime import datetime
from math import ceil
from pathlib import Path

from trusted_kg.benchmark_data import ensure_benchmark_datasets
from trusted_kg.config import PipelineConfig, get_logger
from trusted_kg.datasets import load_samples
from trusted_kg.evaluation import evaluate_confidence, evaluate_kg_completion, evaluate_openie
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.profiles import apply_dataset_profile
from trusted_kg.types import EvidenceVector, TripleCandidate, TripleDecision, normalize_relation, normalize_text


logger = get_logger("ChunkedEval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chunked full-dataset evaluation for large datasets.")
    parser.add_argument("--dataset", required=True, help="Dataset key.")
    parser.add_argument("--chunk-size", type=int, default=250, help="Number of samples per chunk.")
    parser.add_argument("--llm-mode", choices=["mock", "api", "auto"], default="auto", help="LLM mode.")
    parser.add_argument("--self-consistency-samples", type=int, default=None, help="Override self-consistency.")
    parser.add_argument(
        "--primary-backend",
        choices=["structured", "llm", "replay"],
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
    parser.add_argument("--output-dir", default="results", help="Root output directory.")
    parser.add_argument("--run-name", default="", help="Stable run name.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed chunk files.")
    parser.add_argument("--calibration", choices=["platt", "isotonic"], default="platt", help="Calibration method.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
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
    if args.self_consistency_samples is not None:
        cfg.llm.self_consistency_samples = max(1, int(args.self_consistency_samples))
    cfg.llm.primary_backend = args.primary_backend
    cfg.llm.primary_backend_path = args.primary_backend_path
    cfg.llm.primary_backend_format = args.primary_backend_format
    if args.disable_correct_review:
        cfg.llm.correct_review_enabled = False
    if args.correct_review_batch_size is not None:
        cfg.llm.correct_review_batch_size = max(1, int(args.correct_review_batch_size))
    cfg.calibration.method = args.calibration
    profile_info = apply_dataset_profile(cfg, dataset)
    cfg.ensure_dirs()
    logger.info("Applied profile=%s settings=%s", profile_info["name"], profile_info["applied"])
    return cfg


def main() -> None:
    args = parse_args()
    dataset = args.dataset.strip().lower()
    if dataset in {"carb", "oie2016", "re_oie2016", "lsoie", "nyt10"}:
        ensure_benchmark_datasets([dataset])

    cfg = build_config(args, dataset)
    all_samples = load_samples(dataset=dataset, dataset_path="", max_samples=None)
    total_chunks = ceil(len(all_samples) / max(1, args.chunk_size))
    run_id = args.run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")

    out_root = Path(args.output_dir)
    chunk_root = out_root / "chunked" / f"{dataset}_{run_id}"
    chunk_root.mkdir(parents=True, exist_ok=True)

    chunk_results: list[dict] = []
    for chunk_idx in range(total_chunks):
        start = chunk_idx * args.chunk_size
        end = min(len(all_samples), start + args.chunk_size)
        chunk_path = chunk_root / f"chunk_{chunk_idx + 1:03d}.json"
        if args.resume and chunk_path.exists():
            logger.info("Reusing chunk %s/%s from %s", chunk_idx + 1, total_chunks, chunk_path)
            chunk_results.append(json.loads(chunk_path.read_text(encoding="utf-8")))
            continue

        logger.info("Running chunk %s/%s samples=[%s:%s)", chunk_idx + 1, total_chunks, start, end)
        result = TrustedKGPipeline(cfg).run(all_samples[start:end])
        chunk_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        chunk_results.append(result)
        logger.info("Saved chunk %s/%s -> %s", chunk_idx + 1, total_chunks, chunk_path)

    merged = aggregate_chunk_results(dataset=dataset, all_samples=all_samples, chunk_results=chunk_results)
    detail_path = out_root / f"cross_eval_{dataset}_{run_id}.json"
    summary_path = out_root / f"cross_eval_summary_{run_id}.json"
    report_path = chunk_root / f"trusted_kg_report_{run_id}.json"
    sample_path = chunk_root / f"trusted_kg_samples_{run_id}.jsonl"
    detail_path.write_text(json.dumps(merged["detail"], ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps([merged["summary"]], ensure_ascii=False, indent=2), encoding="utf-8")
    report_payload = {
        "generated_at_utc": merged["detail"]["generated_at_utc"],
        "chunked": True,
        "dataset": dataset,
        "sample_count": len(all_samples),
        "config": cfg.to_dict(),
        "metrics": merged["detail"]["metrics"],
        "kg_counts": merged["detail"]["kg_counts"],
        "complementarity": merged["detail"]["complementarity"],
        "chunks": len(chunk_results),
    }
    report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    save_jsonl(sample_path, merged["detail"]["sample_outputs"])
    print(json.dumps([merged["summary"]], ensure_ascii=False, indent=2))
    print(f"\nSaved detail: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved report: {report_path}")
    print(f"Saved samples: {sample_path}")


def aggregate_chunk_results(dataset: str, all_samples: list, chunk_results: list[dict]) -> dict[str, dict]:
    sample_outputs = []
    predicted_by_sample = []
    gold_by_sample = []
    accepted_edges = []
    kg_counts = {"accepted": 0, "low_confidence": 0, "contradictory": 0, "rejected": 0}
    complementarity_total = {}
    complementarity_samples = 0

    for result in chunk_results:
        sample_outputs.extend(result.get("sample_outputs", []))
        counts = result.get("kg_counts", {})
        for key in kg_counts:
            kg_counts[key] += int(counts.get(key, 0))

        comp = result.get("complementarity", {})
        for key, value in comp.get("total", {}).items():
            complementarity_total[key] = complementarity_total.get(key, 0) + int(value)
        complementarity_samples += int(comp.get("sample_count", 0))

        for sample in result.get("sample_outputs", []):
            decisions = [_decision_from_dict(item) for item in sample.get("decisions", [])]
            predicted_by_sample.append(decisions)
            gold_triples = [
                (str(t[0]), normalize_relation(t[1]), str(t[2]))
                for t in sample.get("gold_triples", [])
                if isinstance(t, (list, tuple)) and len(t) >= 3
            ]
            gold_by_sample.append(gold_triples)
            for decision in decisions:
                if decision.decision == "accept":
                    accepted_edges.append(
                        (
                            normalize_text(decision.candidate.subject),
                            normalize_relation(decision.candidate.relation),
                            normalize_text(decision.candidate.object),
                        )
                    )

    metrics = {
        "openie": evaluate_openie(predicted_by_sample, gold_by_sample),
        "confidence": evaluate_confidence(predicted_by_sample, gold_by_sample),
        "kg_quality": evaluate_kg_completion(accepted_edges),
    }
    complementarity = {
        "avg_per_sample": {
            key: (value / complementarity_samples if complementarity_samples else 0.0)
            for key, value in complementarity_total.items()
        },
        "total": complementarity_total,
        "sample_count": complementarity_samples,
    }
    total_relations = {
        normalize_relation(triple[1])
        for sample in all_samples
        for triple in sample.triples
        if len(triple) >= 3
    }
    summary = {
        "dataset": dataset,
        "sample_count": len(all_samples),
        "openie": metrics["openie"],
        "confidence": metrics["confidence"],
        "kg_quality": metrics["kg_quality"],
        "kg_counts": kg_counts,
        "complementarity": complementarity.get("avg_per_sample", {}),
        "dataset_diversity": {
            "selected_samples": len(all_samples),
            "total_samples_available": len(all_samples),
            "selected_unique_relations": len(total_relations),
            "total_unique_relations": len(total_relations),
            "relation_coverage": 1.0 if total_relations else 0.0,
        },
        "chunked": True,
        "chunks": len(chunk_results),
    }
    detail = {
        "generated_at_utc": datetime.utcnow().isoformat() + "Z",
        "chunked": True,
        "dataset": dataset,
        "sample_count": len(all_samples),
        "metrics": metrics,
        "kg_counts": kg_counts,
        "complementarity": complementarity,
        "sample_outputs": sample_outputs,
    }
    return {"summary": summary, "detail": detail}


def save_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _decision_from_dict(item: dict) -> TripleDecision:
    triple = item.get("triple", {})
    evidence_dict = item.get("evidence_vector", {})
    candidate = TripleCandidate(
        subject=str(triple.get("subject", "")),
        relation=normalize_relation(triple.get("relation", "")),
        object=str(triple.get("object", "")),
        extraction_confidence=float(triple.get("extraction_confidence", 0.0)),
        extractor=str(triple.get("extractor", "")),
        sentence=str(triple.get("sentence", "")),
        metadata=dict(triple.get("metadata", {})),
    )
    evidence = EvidenceVector(**{k: float(v) for k, v in evidence_dict.items() if hasattr(EvidenceVector, k)})
    return TripleDecision(
        candidate=candidate,
        evidence=evidence,
        raw_score=float(item.get("raw_score", 0.0)),
        calibrated_confidence=float(item.get("calibrated_confidence", 0.0)),
        decision=str(item.get("decision", "")),
        state=str(item.get("state", "")),
        notes=list(item.get("notes", [])),
        review=dict(item.get("review", {})),
    )


if __name__ == "__main__":
    main()
