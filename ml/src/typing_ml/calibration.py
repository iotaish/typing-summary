"""Post-hoc temperature scaling calibration for slip-risk logits (pure NumPy)."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .metrics import compute_ece


def sigmoid_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.clip(logits.astype(np.float64) / max(temperature, 1e-4), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


def _binary_cross_entropy(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    probs = np.clip(sigmoid_probs(logits, temperature).astype(np.float64), 1e-7, 1.0 - 1e-7)
    ys = labels.astype(np.float64)
    return float(-np.mean(ys * np.log(probs) + (1.0 - ys) * np.log(1.0 - probs)))


@dataclass
class CalibrationReport:
    temperature: float
    val_ece_before: float
    val_ece_after: float
    val_brier_before: float
    val_brier_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "val_ece_before": round(self.val_ece_before, 6),
            "val_ece_after": round(self.val_ece_after, 6),
            "val_brier_before": round(self.val_brier_before, 6),
            "val_brier_after": round(self.val_brier_after, 6),
        }


class TemperatureScaler:
    """Fits a positive temperature scalar in [0.25, 5.0] minimizing validation BCE."""

    def __init__(self, t_min: float = 0.25, t_max: float = 5.0) -> None:
        self.t_min = t_min
        self.t_max = t_max

    def fit(
        self, val_logits: np.ndarray, val_labels: np.ndarray, mask: np.ndarray
    ) -> CalibrationReport:
        logits = val_logits[mask].astype(np.float64)
        labels = val_labels[mask].astype(np.float64)
        if logits.size == 0 or len(np.unique(labels)) < 2:
            probs = sigmoid_probs(logits, 1.0)
            ece = compute_ece(labels, probs)
            brier = float(np.mean((probs - labels) ** 2)) if logits.size > 0 else 0.0
            return CalibrationReport(
                temperature=1.0,
                val_ece_before=ece,
                val_ece_after=ece,
                val_brier_before=brier,
                val_brier_after=brier,
            )

        probs_before = sigmoid_probs(logits, 1.0)
        ece_before = compute_ece(labels, probs_before)
        brier_before = float(np.mean((probs_before - labels) ** 2))

        grid = np.geomspace(self.t_min, self.t_max, num=40)
        losses = [_binary_cross_entropy(logits, labels, float(t)) for t in grid]
        best_idx = int(np.argmin(losses))
        lo = float(grid[max(0, best_idx - 1)])
        hi = float(grid[min(len(grid) - 1, best_idx + 1)])

        # Golden-section refinement over log-temperature
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        a = math.log(lo)
        b = math.log(hi)
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = _binary_cross_entropy(logits, labels, math.exp(c))
        fd = _binary_cross_entropy(logits, labels, math.exp(d))
        for _ in range(30):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = _binary_cross_entropy(logits, labels, math.exp(c))
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = _binary_cross_entropy(logits, labels, math.exp(d))

        best_t = float(math.exp((a + b) / 2.0))
        probs_after = sigmoid_probs(logits, best_t)
        ece_after = compute_ece(labels, probs_after)
        brier_after = float(np.mean((probs_after - labels) ** 2))

        return CalibrationReport(
            temperature=best_t,
            val_ece_before=ece_before,
            val_ece_after=ece_after,
            val_brier_before=brier_before,
            val_brier_after=brier_after,
        )
