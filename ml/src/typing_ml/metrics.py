"""Evaluation metrics for slip prediction (ranking & calibration) and next-IKI regression."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    if y_true.size == 0:
        return 0.0
    probs = np.clip(y_prob.astype(np.float64), 0.0, 1.0)
    labels = y_true.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(labels.size)
    for i in range(n_bins):
        lo = edges[i]
        hi = edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(labels[mask]))
        bin_conf = float(np.mean(probs[mask]))
        ece += (float(np.sum(mask)) / total) * abs(bin_acc - bin_conf)
    return float(ece)


@dataclass
class EvaluationMetrics:
    model_name: str
    pr_auc: float | None
    roc_auc: float | None
    brier_score: float
    ece: float
    iki_mae: float | None
    iki_rmse: float | None
    positive_rate: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "pr_auc": None if self.pr_auc is None else round(self.pr_auc, 6),
            "roc_auc": None if self.roc_auc is None else round(self.roc_auc, 6),
            "brier_score": round(self.brier_score, 6),
            "ece": round(self.ece, 6),
            "iki_mae": None if self.iki_mae is None else round(self.iki_mae, 6),
            "iki_rmse": None if self.iki_rmse is None else round(self.iki_rmse, 6),
            "positive_rate": round(self.positive_rate, 6),
            "sample_count": self.sample_count,
        }


class MetricsEvaluator:
    """Computes classification ranking, calibration, and masked IKI regression metrics."""

    def evaluate(
        self,
        model_name: str,
        y_slip: np.ndarray,
        slip_mask: np.ndarray,
        slip_prob: np.ndarray,
        y_next_log_iki: np.ndarray,
        iki_mask: np.ndarray,
        next_log_iki_pred: np.ndarray,
    ) -> EvaluationMetrics:
        ys = y_slip[slip_mask].astype(np.float64)
        ps = np.clip(slip_prob[slip_mask].astype(np.float64), 0.0, 1.0)
        has_two_classes = ys.size > 0 and len(np.unique(ys)) >= 2

        pr_auc = float(average_precision_score(ys, ps)) if has_two_classes else None
        roc_auc = float(np.asarray(roc_auc_score(ys, ps)).item()) if has_two_classes else None
        brier = float(np.mean((ps - ys) ** 2)) if ys.size > 0 else 0.0
        ece = compute_ece(ys, ps)
        pos_rate = float(np.mean(ys)) if ys.size > 0 else 0.0

        yi = y_next_log_iki[iki_mask].astype(np.float64)
        pi = next_log_iki_pred[iki_mask].astype(np.float64)
        if yi.size > 0:
            err = pi - yi
            iki_mae = float(np.mean(np.abs(err)))
            iki_rmse = float(np.sqrt(np.mean(err**2)))
        else:
            iki_mae = None
            iki_rmse = None

        return EvaluationMetrics(
            model_name=model_name,
            pr_auc=pr_auc,
            roc_auc=roc_auc,
            brier_score=brier,
            ece=ece,
            iki_mae=iki_mae,
            iki_rmse=iki_rmse,
            positive_rate=pos_rate,
            sample_count=int(ys.size),
        )
