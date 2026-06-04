from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from .benchmark_data import load_lsoie_exact_gold_by_text
from .types import normalize_relation, normalize_text


@dataclass
class LSOIETuplePrediction:
    tuple_values: tuple[str, ...]
    confidence: float


def load_result_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def group_predictions_to_tuples(
    sample_output: dict[str, Any],
    *,
    score_field: str = "extraction_confidence",
    group_mode: str = "subject_relation",
    confidence_aggregation: str = "min",
) -> list[LSOIETuplePrediction]:
    group_mode = str(group_mode or "subject_relation").strip().lower()
    sentence = str(sample_output.get("text", "")).lower()
    decisions = sample_output.get("decisions", [])

    if group_mode == "triple":
        rows = []
        for item in decisions:
            triple = item.get("triple", {})
            subject = str(triple.get("subject", "")).strip()
            relation = normalize_relation(triple.get("relation", ""))
            obj = str(triple.get("object", "")).strip()
            if not subject or not relation or not obj:
                continue
            rows.append(
                LSOIETuplePrediction(
                    tuple_values=(subject, relation, obj),
                    confidence=_extract_score(item, score_field=score_field),
                )
            )
        return rows

    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for item in decisions:
        triple = item.get("triple", {})
        subject = str(triple.get("subject", "")).strip()
        relation = normalize_relation(triple.get("relation", ""))
        obj = str(triple.get("object", "")).strip()
        if not subject or not relation or not obj:
            continue
        key = (normalize_text(subject), relation)
        bucket = buckets.setdefault(
            key,
            {
                "subject": subject,
                "relation": relation,
                "pairs": [],
            },
        )
        bucket["pairs"].append((obj, _extract_score(item, score_field=score_field)))

    rows: list[LSOIETuplePrediction] = []
    for bucket in buckets.values():
        ordered_pairs = _ordered_unique_object_pairs(bucket["pairs"], sentence=sentence)
        if not ordered_pairs:
            continue
        if group_mode == "subject_relation":
            rows.append(
                LSOIETuplePrediction(
                    tuple_values=(
                        bucket["subject"],
                        bucket["relation"],
                        *[obj for obj, _ in ordered_pairs],
                    ),
                    confidence=_aggregate_scores(
                        [score for _, score in ordered_pairs],
                        aggregation=confidence_aggregation,
                    ),
                )
            )
            continue
        if group_mode == "hybrid":
            rows.extend(
                _hybrid_tuple_predictions(
                    bucket["subject"],
                    bucket["relation"],
                    ordered_pairs,
                    sentence=sentence,
                    confidence_aggregation=confidence_aggregation,
                )
            )
            continue
        raise ValueError(f"Unsupported LSOIE group mode: {group_mode}")
    rows.sort(key=lambda item: item.confidence, reverse=True)
    return rows


def evaluate_lsoie_exact_from_result(
    result_json: dict[str, Any],
    *,
    split: str = "wiki_test",
    score_field: str = "extraction_confidence",
    group_mode: str = "subject_relation",
    confidence_aggregation: str = "min",
) -> dict[str, Any]:
    gold_by_text = load_lsoie_exact_gold_by_text(split=split)
    mode_name = str(group_mode or "subject_relation").strip().lower()

    total_gold = 0
    total_pred = 0
    total_positive_pred = 0
    rows: list[tuple[float, int]] = []

    for sample in result_json.get("sample_outputs", []):
        text = str(sample.get("text", ""))
        gold_tuples = gold_by_text.get(text, [])
        total_gold += len(gold_tuples)

        predictions = group_predictions_to_tuples(
            sample,
            score_field=score_field,
            group_mode=group_mode,
            confidence_aggregation=confidence_aggregation,
        )
        total_pred += len(predictions)
        for pred in predictions:
            is_match = 1 if any(exact_tuple_match(pred.tuple_values, gold) for gold in gold_tuples) else 0
            total_positive_pred += is_match
            rows.append((pred.confidence, is_match))

    rows.sort(key=lambda item: item[0], reverse=True)

    tp = 0
    fp = 0
    auc_pr = 0.0
    prev_recall = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_f1 = 0.0
    best_threshold = 0.0
    pr_curve: list[tuple[float, float, float]] = []

    for confidence, label in rows:
        if label:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / total_gold if total_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        auc_pr += (recall - prev_recall) * precision
        prev_recall = recall
        pr_curve.append((confidence, precision, recall))
        if f1 > best_f1:
            best_precision = precision
            best_recall = recall
            best_f1 = f1
            best_threshold = confidence

    return {
        "metric_name": "lsoie_exact_tuple_matching",
        "metric_definition": _metric_definition_for_group_mode(mode_name),
        "split": split,
        "score_field": score_field,
        "group_mode": group_mode,
        "confidence_aggregation": confidence_aggregation,
        "argument_order_invariant": True,
        "precision": best_precision,
        "recall": best_recall,
        "f1": best_f1,
        "auc_pr": auc_pr,
        "best_threshold": best_threshold,
        "total_gold_tuples": total_gold,
        "total_predicted_tuples": total_pred,
        "total_exact_matches_over_predictions": total_positive_pred,
        "pr_curve_points": len(pr_curve),
    }


def exact_tuple_match(predicted: tuple[str, ...], gold: tuple[str, ...]) -> bool:
    if len(predicted) != len(gold):
        return False
    if normalize_relation(predicted[1]) != normalize_relation(gold[1]):
        return False
    if normalize_text(predicted[0]) != normalize_text(gold[0]):
        return False
    pred_args = sorted(normalize_text(pred_arg) for pred_arg in predicted[2:])
    gold_args = sorted(normalize_text(gold_arg) for gold_arg in gold[2:])
    return pred_args == gold_args


def _extract_score(item: dict[str, Any], *, score_field: str) -> float:
    triple = item.get("triple", {})
    field = str(score_field or "extraction_confidence").strip().lower()
    if field == "extraction_confidence":
        return float(triple.get("extraction_confidence", 0.0))
    return float(item.get(field, 0.0))


def _aggregate_scores(values: list[float], *, aggregation: str) -> float:
    if not values:
        return 0.0
    key = str(aggregation or "min").strip().lower()
    if key == "max":
        return max(values)
    if key == "mean":
        return sum(values) / len(values)
    return min(values)


def _metric_definition_for_group_mode(group_mode: str) -> str:
    base = (
        "LSOIE exact tuple matching adapted for unlabeled tuple predictions. "
        "Subject and predicate must exactly match after normalization, and the full argument set must exactly match "
        "after normalization with argument-order canonicalization."
    )
    if group_mode == "hybrid":
        return (
            base
            + " Hybrid export keeps grouped tuples, singleton tuples, and a small set of argument-span variants "
            + "for triple-native system outputs."
        )
    return base


def _ordered_unique_object_pairs(
    pairs: list[tuple[str, float]],
    *,
    sentence: str,
) -> list[tuple[str, float]]:
    ordered: list[tuple[str, float]] = []
    seen: set[str] = set()
    for obj, score in sorted(
        pairs,
        key=lambda item: (
            sentence.find(str(item[0]).lower())
            if sentence.find(str(item[0]).lower()) >= 0
            else 10**9,
            -len(str(item[0])),
        ),
    ):
        key = normalize_text(obj)
        if not obj or key in seen:
            continue
        seen.add(key)
        ordered.append((obj, score))
    return ordered


def _hybrid_tuple_predictions(
    subject: str,
    relation: str,
    ordered_pairs: list[tuple[str, float]],
    *,
    sentence: str,
    confidence_aggregation: str,
) -> list[LSOIETuplePrediction]:
    rows: list[LSOIETuplePrediction] = []
    rows.append(
        LSOIETuplePrediction(
            tuple_values=(subject, relation, *[obj for obj, _ in ordered_pairs]),
            confidence=_aggregate_scores(
                [score for _, score in ordered_pairs],
                aggregation=confidence_aggregation,
            ),
        )
    )
    for obj, score in ordered_pairs:
        rows.append(
            LSOIETuplePrediction(
                tuple_values=(subject, relation, obj),
                confidence=score,
            )
        )

    base_keys = {normalize_text(obj) for obj, _ in ordered_pairs}
    variant_pairs: list[tuple[str, float]] = []
    for obj, score in ordered_pairs:
        for variant in _object_variants(obj):
            if normalize_text(variant) in base_keys:
                continue
            variant_pairs.append((variant, score * 0.9))
    for obj, score in _ordered_unique_object_pairs(variant_pairs, sentence=sentence):
        rows.append(
            LSOIETuplePrediction(
                tuple_values=(subject, relation, obj),
                confidence=score,
            )
        )
    return rows


def _object_variants(obj: str) -> list[str]:
    text = str(obj or "").strip()
    if not text:
        return []

    out: list[str] = []
    lowered = text.lower()
    if lowered.startswith("by "):
        out.append(text[3:].strip())

    for prep in (
        "in",
        "on",
        "at",
        "by",
        "as",
        "with",
        "for",
        "from",
        "to",
        "during",
        "after",
        "before",
        "following",
        "despite",
        "against",
    ):
        for match in re.finditer(rf"\b{prep}\s+([^,.;]+)", text, flags=re.IGNORECASE):
            segment = f"{prep} {match.group(1).strip()}"
            if segment:
                out.append(segment)

    tokens = text.split()
    if len(tokens) >= 3:
        first = tokens[0].lower()
        if first.isdigit() or first in {
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
            "today",
            "yesterday",
            "tomorrow",
        }:
            trimmed = " ".join(tokens[1:]).strip()
            if trimmed:
                out.append(trimmed)

    deduped: list[str] = []
    seen: set[str] = set()
    for value in out:
        key = normalize_text(value)
        if not value or key in seen:
            continue
        seen.add(key)
        deduped.append(value)
    return deduped[:6]
