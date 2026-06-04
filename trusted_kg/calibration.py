from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .config import CalibrationConfig, ThresholdConfig
from .types import EvidenceVector, TripleCandidate


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class UncertaintyEstimator:
    AMBIGUOUS_HINTS = {"someone", "somewhere", "something", "maybe", "possibly", "he", "she", "they", "it"}

    def estimate(self, candidate: TripleCandidate) -> tuple[float, float]:
        extractor_count = float(candidate.metadata.get("extractor_count", 1))
        agreement = min(1.0, extractor_count / 3.0)
        llm_consistency = float(candidate.metadata.get("llm_self_consistency", agreement))
        llm_variance = float(candidate.metadata.get("llm_score_variance", 0.0))

        epistemic = 1.0 - 0.7 * agreement - 0.3 * llm_consistency
        epistemic += min(0.3, llm_variance)
        epistemic = max(0.0, min(1.0, epistemic))

        sentence = str(candidate.sentence or "")
        tokens = set(re.findall(r"[a-z]+", sentence.lower()))
        ambiguity_count = sum(1 for hint in self.AMBIGUOUS_HINTS if hint in tokens)
        aleatoric = min(1.0, 0.22 * ambiguity_count)
        if not sentence:
            aleatoric = max(aleatoric, 0.25)
        return epistemic, aleatoric


class BayesianCalibrator:
    def __init__(self, config: CalibrationConfig):
        self.config = config
        self.method = (config.method or "platt").strip().lower()
        self._A = 1.0
        self._B = 0.0
        self._iso_breaks: list[float] = []
        self._iso_values: list[float] = []
        self._is_fitted = False

    def fit(self, raw_scores: list[float], labels: list[int]) -> None:
        if len(raw_scores) != len(labels) or not raw_scores:
            return
        if self.method == "isotonic":
            self._fit_isotonic(raw_scores, labels)
        else:
            self._fit_platt(raw_scores, labels)
        self._is_fitted = True

    def calibrate(self, score: float) -> float:
        score = max(0.0, min(1.0, float(score)))
        if not self._is_fitted:
            return score
        if self.method == "isotonic" and self._iso_breaks:
            for threshold, value in zip(self._iso_breaks, self._iso_values):
                if score <= threshold:
                    return value
            return self._iso_values[-1]
        return _sigmoid(self._A * score + self._B)

    def _fit_platt(self, raw_scores: list[float], labels: list[int]) -> None:
        A = self._A
        B = self._B
        lr = max(1e-4, float(self.config.platt_lr))
        epochs = max(20, int(self.config.platt_epochs))
        n = len(raw_scores)
        for _ in range(epochs):
            grad_A = 0.0
            grad_B = 0.0
            for s, y in zip(raw_scores, labels):
                p = _sigmoid(A * s + B)
                error = p - float(y)
                grad_A += error * s
                grad_B += error
            grad_A /= n
            grad_B /= n
            A -= lr * grad_A
            B -= lr * grad_B
        self._A = A
        self._B = B

    def _fit_isotonic(self, raw_scores: list[float], labels: list[int]) -> None:
        pairs = sorted(zip(raw_scores, labels), key=lambda x: x[0])
        blocks = []
        for score, label in pairs:
            blocks.append([score, score, float(label), 1])
            while len(blocks) >= 2:
                if blocks[-2][2] / blocks[-2][3] <= blocks[-1][2] / blocks[-1][3]:
                    break
                b2 = blocks.pop()
                b1 = blocks.pop()
                merged = [
                    b1[0],
                    b2[1],
                    b1[2] + b2[2],
                    b1[3] + b2[3],
                ]
                blocks.append(merged)

        self._iso_breaks = []
        self._iso_values = []
        for block in blocks:
            avg = block[2] / block[3]
            self._iso_breaks.append(block[1])
            self._iso_values.append(max(0.0, min(1.0, avg)))


@dataclass
class RiskController:
    thresholds: ThresholdConfig

    def decide(self, calibrated_confidence: float, evidence: EvidenceVector) -> tuple[str, str, list[str]]:
        notes = []
        confidence = max(0.0, min(1.0, calibrated_confidence))

        if evidence.contradiction_score >= 0.8:
            notes.append("graph_contradiction")
            return "reject", "CONTRADICTORY", notes

        if evidence.semantic_refute_score >= 0.85:
            notes.append("strong_refute_signal")
            return "reject", "LOW_CONFIDENCE", notes

        if confidence >= self.thresholds.theta_high:
            return "accept", "HIGH_CONFIDENCE", notes
        if confidence >= self.thresholds.theta_low:
            notes.append("needs_manual_or_auto_correction")
            return "correct", "LOW_CONFIDENCE", notes
        return "abstain", "LOW_CONFIDENCE", notes
