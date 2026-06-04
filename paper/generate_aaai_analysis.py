from __future__ import annotations

import json
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper" / "analysis"
sys.path.insert(0, str(ROOT))

from trusted_kg.evaluation import _triple_similarity


DOWNSTREAM_RUNS = [
    (
        "WebNLG",
        "Factoid QA",
        ROOT / "results/qa_webnlg_rag_vs_ragkg_v3/qa_eval_details_20260331_162715.jsonl",
        "qa_id",
    ),
    (
        "WebNLG",
        "Claim Verif.",
        ROOT / "results/claim_webnlg_rag_vs_ragkg_v3/claim_eval_details_20260331_162715.jsonl",
        "claim_id",
    ),
    (
        "KELM",
        "Factoid QA",
        ROOT / "results/qa_kelm_rag_vs_ragkg_v2/qa_eval_details_20260401_102618.jsonl",
        "qa_id",
    ),
    (
        "KELM",
        "Claim Verif.",
        ROOT / "results/claim_kelm_rag_vs_ragkg_v2/claim_eval_details_20260401_102618.jsonl",
        "claim_id",
    ),
]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired_rows(path: Path, key: str) -> list[dict[str, dict]]:
    by_id: dict[str, dict[str, dict]] = {}
    for row in read_jsonl(path):
        by_id.setdefault(str(row[key]), {})[str(row["system"])] = row
    return [rows for rows in by_id.values() if "text_rag" in rows and "rag_kg_trusted" in rows]


def metric(rows: list[dict[str, dict]], system: str, task: str, name: str) -> float:
    system_rows = [pair[system] for pair in rows]
    if name == "accuracy":
        return sum(1 for row in system_rows if row.get("correct")) / len(system_rows) if system_rows else 0.0

    if task == "Factoid QA":
        answered = [row for row in system_rows if not row.get("abstained")]
        if not answered:
            return 0.0
        if name == "hallucination":
            return sum(1 for row in answered if row.get("hallucinated")) / len(answered)
        if name == "traceability":
            return sum(1 for row in answered if row.get("answer_supported")) / len(answered)
    else:
        committed = [row for row in system_rows if row.get("prediction") in {"supported", "refuted"}]
        if not committed:
            return 0.0
        if name == "hallucination":
            return sum(1 for row in committed if not row.get("prediction_supported")) / len(committed)
        if name == "traceability":
            return sum(1 for row in committed if row.get("prediction_supported")) / len(committed)

    raise ValueError(f"Unsupported metric: {task=} {name=}")


def bootstrap_delta(rows: list[dict[str, dict]], task: str, name: str, *, n: int = 5000) -> tuple[float, float, float, float]:
    rng = random.Random(42)
    observed = metric(rows, "rag_kg_trusted", task, name) - metric(rows, "text_rag", task, name)
    sampled = []
    for _ in range(n):
        draw = [rows[rng.randrange(len(rows))] for _ in rows]
        sampled.append(metric(draw, "rag_kg_trusted", task, name) - metric(draw, "text_rag", task, name))
    sampled.sort()
    lo = sampled[int(0.025 * n)]
    hi = sampled[int(0.975 * n)]
    le0 = sum(1 for value in sampled if value <= 0.0) / n
    ge0 = sum(1 for value in sampled if value >= 0.0) / n
    p_boot = min(1.0, 2.0 * min(le0, ge0))
    return observed, lo, hi, p_boot


def write_bootstrap_table() -> None:
    lines = [
        "| Dataset | Task | Metric | Delta | 95% CI | p_boot |",
        "|---|---|---|---:|---|---:|",
    ]
    for dataset, task, path, key in DOWNSTREAM_RUNS:
        rows = paired_rows(path, key)
        for name in ["accuracy", "hallucination", "traceability"]:
            observed, lo, hi, p_boot = bootstrap_delta(rows, task, name)
            lines.append(
                f"| {dataset} | {task} | {name} | {observed:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p_boot:.4f} |"
            )
    (OUT_DIR / "bootstrap_downstream.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def decision_triple(decision: dict) -> tuple[str, str, str]:
    triple = decision["triple"]
    relation = (
        triple.get("metadata", {}).get("evaluation_relation")
        or triple.get("canonical_relation")
        or triple.get("relation")
        or ""
    )
    return str(triple.get("subject", "")), str(relation), str(triple.get("object", ""))


def max_similarity(pred: tuple[str, str, str], gold: list[tuple[str, str, str]]) -> float:
    return max((_triple_similarity(pred, row) for row in gold), default=0.0)


def pair_similarity(pred: tuple[str, str, str], gold: tuple[str, str, str]) -> tuple[float, float]:
    arg_sim = _triple_similarity((pred[0], "", pred[2]), (gold[0], "", gold[2]))
    rel_sim = _triple_similarity(("", pred[1], ""), ("", gold[1], ""))
    return arg_sim, rel_sim


def classify_error(sample: dict, decision: dict, sim: float) -> str:
    pred = decision_triple(decision)
    gold = [tuple(row) for row in sample["gold_triples"]]
    evidence = decision.get("evidence_vector", {})
    notes = " ".join(decision.get("notes", [])).lower()
    triple = decision.get("triple", {})
    sources = set(triple.get("metadata", {}).get("source_extractors", [triple.get("extractor", "")]))

    if decision["decision"] in {"abstain", "reject", "correct"} and sim >= 0.5 and decision["decision"] != "accept":
        return "over-abstention"

    best_arg, best_rel = 0.0, 0.0
    for gold_row in gold:
        arg_sim, rel_sim = pair_similarity(pred, gold_row)
        if arg_sim + rel_sim > best_arg + best_rel:
            best_arg, best_rel = arg_sim, rel_sim

    if best_arg >= 0.45 and best_rel < 0.25:
        return "relation normalization error"
    if "graph" in notes or float(evidence.get("contradiction_score", 0.0)) >= 0.5:
        return "KG conflict"
    if ("llm" in sources or triple.get("extractor") in {"llm", "llm_fallback"}) and float(evidence.get("semantic_support_score", 0.0)) < 0.5:
        return "LLM hallucination"
    return "boundary error"


def write_error_audit() -> None:
    source = ROOT / "results/aaai_ablation_oie2016_200_api/stage_ablation_oie2016_main.full.json"
    result = json.loads(source.read_text(encoding="utf-8"))["result"]
    errors = []
    for sample in result["sample_outputs"]:
        gold = [tuple(row) for row in sample["gold_triples"]]
        for decision in sample["decisions"]:
            pred = decision_triple(decision)
            sim = max_similarity(pred, gold)
            is_wrong_output = decision["decision"] in {"accept", "correct"} and sim < 0.5
            is_missed_supported = decision["decision"] in {"abstain", "reject", "correct"} and sim >= 0.5 and decision["decision"] != "accept"
            if is_wrong_output or is_missed_supported:
                errors.append(
                    {
                        "type": classify_error(sample, decision, sim),
                        "sample_id": sample["sample_id"],
                        "decision": decision["decision"],
                        "similarity": round(sim, 3),
                        "triple": list(pred),
                        "text": sample["text"],
                    }
                )

    rng = random.Random(42)
    rng.shuffle(errors)
    selected = errors[:100]
    counts: dict[str, int] = {}
    for row in selected:
        counts[row["type"]] = counts.get(row["type"], 0) + 1

    lines = [
        "# Error Audit Sample",
        "",
        "This is a deterministic 100-case audit sample from OIE2016-200 API outputs. The labels are heuristic pre-labels and should be manually verified before a camera-ready claim.",
        "",
        "| Error type | Count | Share |",
        "|---|---:|---:|",
    ]
    for label in ["boundary error", "relation normalization error", "LLM hallucination", "over-abstention", "KG conflict"]:
        count = counts.get(label, 0)
        lines.append(f"| {label} | {count} | {count / len(selected):.2f} |")
    lines.extend(["", "## Cases", ""])
    for idx, row in enumerate(selected, start=1):
        triple = "; ".join(row["triple"])
        text = row["text"].replace("\n", " ")
        lines.append(f"{idx}. **{row['type']}** `{row['sample_id']}` sim={row['similarity']} decision={row['decision']}")
        lines.append(f"   - Triple: ({triple})")
        lines.append(f"   - Text: {text}")

    (OUT_DIR / "error_audit_oie2016_100.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_bootstrap_table()
    write_error_audit()


if __name__ == "__main__":
    main()
