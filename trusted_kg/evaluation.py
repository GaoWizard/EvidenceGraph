from __future__ import annotations

import random
import re
from collections import defaultdict

from .types import TripleDecision, normalize_relation, normalize_text


def evaluate_openie(
    predicted: list[list[TripleDecision]],
    gold: list[list[tuple[str, str, str]]],
    *,
    match_threshold: float = 0.5,
) -> dict[str, float]:
    """
    CaRB-style approximate matching:
    - triple similarity uses token-overlap F1 on (subject, relation, object)
    - greedy one-to-one matching between predicted and gold triples
    """
    precision_num = 0.0
    precision_den = 0.0
    recall_num = 0.0
    recall_den = 0.0

    for pred_rows, gold_rows in zip(predicted, gold):
        pred_triples = [
            _decision_to_triple(item)
            for item in pred_rows
            if item.decision in {"accept", "correct"}
        ]
        gold_triples = [(str(h), str(r), str(t)) for h, r, t in gold_rows]
        match_score = _greedy_match_score(
            pred_triples,
            gold_triples,
            threshold=match_threshold,
        )

        precision_num += match_score
        recall_num += match_score
        precision_den += len(pred_triples)
        recall_den += len(gold_triples)

    precision = precision_num / precision_den if precision_den > 0 else 0.0
    recall = recall_num / recall_den if recall_den > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_confidence(
    predicted: list[list[TripleDecision]],
    gold: list[list[tuple[str, str, str]]],
    bins: int = 10,
    *,
    label_similarity_threshold: float = 0.5,
) -> dict[str, float]:
    labels = []
    scores = []
    for pred_rows, gold_rows in zip(predicted, gold):
        gold_triples = [(str(h), str(r), str(t)) for h, r, t in gold_rows]
        for item in pred_rows:
            pred = _decision_to_triple(item)
            max_sim = 0.0
            for g in gold_triples:
                max_sim = max(max_sim, _triple_similarity(pred, g))
            labels.append(1 if max_sim >= label_similarity_threshold else 0)
            scores.append(max(0.0, min(1.0, item.calibrated_confidence)))
    if not scores:
        return {"auc_pr": 0.0, "ece": 0.0}
    if sum(labels) <= 0:
        # Keep the value explicit rather than NaN when no positive labels exist.
        return {"auc_pr": 0.0, "ece": _ece(scores, labels, bins=max(1, bins))}
    return {
        "auc_pr": _average_precision(scores, labels),
        "ece": _ece(scores, labels, bins=max(1, bins)),
    }


def evaluate_kg_completion(
    accepted_edges: list[tuple[str, str, str]],
    seed: int = 42,
) -> dict[str, float]:
    edges = sorted(set(accepted_edges))
    if len(edges) < 5:
        return {"hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0, "mrr": 0.0}
    rng = random.Random(seed)
    rng.shuffle(edges)
    split = max(1, int(0.8 * len(edges)))
    train = edges[:split]
    test = edges[split:] or edges[-1:]

    tails_by_hr = defaultdict(lambda: defaultdict(int))
    tails_by_r = defaultdict(lambda: defaultdict(int))
    candidate_tails = set()
    for h, r, t in train:
        tails_by_hr[(h, r)][t] += 1
        tails_by_r[r][t] += 1
        candidate_tails.add(t)
    for _, _, t in test:
        candidate_tails.add(t)
    candidate_tails = list(candidate_tails)

    hits1 = hits3 = hits10 = 0
    reciprocal = []
    for h, r, t in test:
        target = _tail_score(h, r, t, tails_by_hr, tails_by_r)
        rank = 1
        for tail in candidate_tails:
            if tail == t:
                continue
            score = _tail_score(h, r, tail, tails_by_hr, tails_by_r)
            if score > target:
                rank += 1
        reciprocal.append(1.0 / rank)
        if rank <= 1:
            hits1 += 1
        if rank <= 3:
            hits3 += 1
        if rank <= 10:
            hits10 += 1
    n = len(test)
    return {
        "hits@1": hits1 / n,
        "hits@3": hits3 / n,
        "hits@10": hits10 / n,
        "mrr": sum(reciprocal) / n,
    }


def _tail_score(h, r, t, tails_by_hr, tails_by_r) -> float:
    return 2.0 * tails_by_hr[(h, r)].get(t, 0) + tails_by_r[r].get(t, 0)


def _greedy_match_score(
    pred_triples: list[tuple[str, str, str]],
    gold_triples: list[tuple[str, str, str]],
    *,
    threshold: float,
) -> float:
    if not pred_triples or not gold_triples:
        return 0.0
    candidates: list[tuple[float, int, int]] = []
    for i, pred in enumerate(pred_triples):
        for j, gold in enumerate(gold_triples):
            sim = _triple_similarity(pred, gold)
            if sim >= threshold:
                candidates.append((sim, i, j))
    if not candidates:
        return 0.0
    candidates.sort(reverse=True, key=lambda x: x[0])
    used_pred = set()
    used_gold = set()
    score = 0.0
    for sim, i, j in candidates:
        if i in used_pred or j in used_gold:
            continue
        used_pred.add(i)
        used_gold.add(j)
        score += sim
    return score


def _triple_similarity(
    pred: tuple[str, str, str],
    gold: tuple[str, str, str],
) -> float:
    p_h, p_r, p_t = pred
    g_h, g_r, g_t = gold
    head_sim = _token_f1(p_h, g_h)
    rel_sim = _token_f1(normalize_relation(p_r).replace("_", " "), normalize_relation(g_r).replace("_", " "))
    tail_sim = _token_f1(p_t, g_t)
    return 0.4 * head_sim + 0.2 * rel_sim + 0.4 * tail_sim


def _decision_to_triple(item: TripleDecision) -> tuple[str, str, str]:
    relation = (
        item.candidate.metadata.get("evaluation_relation", "")
        or item.candidate.canonical_relation
        or item.candidate.metadata.get("canonical_relation", "")
        or item.candidate.relation
    )
    return (
        str(item.candidate.subject),
        str(relation),
        str(item.candidate.object),
    )


def _token_f1(a: str, b: str) -> float:
    tok_a = set(re.findall(r"[a-z0-9]+", normalize_text(a)))
    tok_b = set(re.findall(r"[a-z0-9]+", normalize_text(b)))
    if not tok_a and not tok_b:
        return 1.0
    if not tok_a or not tok_b:
        return 0.0
    overlap = len(tok_a & tok_b)
    if overlap <= 0:
        return 0.0
    precision = overlap / len(tok_a)
    recall = overlap / len(tok_b)
    return 2 * precision * recall / (precision + recall)


def _average_precision(scores: list[float], labels: list[int]) -> float:
    positives = sum(labels)
    if positives <= 0:
        return 0.0
    rows = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = fp = 0
    prev_recall = 0.0
    ap = 0.0
    for _, label in rows:
        if label:
            tp += 1
        else:
            fp += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def _ece(scores: list[float], labels: list[int], bins: int) -> float:
    total = len(scores)
    error = 0.0
    for b in range(bins):
        lower = b / bins
        upper = (b + 1) / bins
        idx = [
            i for i, score in enumerate(scores)
            if (lower <= score < upper) or (b == bins - 1 and score == 1.0)
        ]
        if not idx:
            continue
        conf = sum(scores[i] for i in idx) / len(idx)
        acc = sum(labels[i] for i in idx) / len(idx)
        error += (len(idx) / total) * abs(acc - conf)
    return error
