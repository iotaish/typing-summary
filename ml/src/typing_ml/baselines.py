"""Interpretable rule-based and histogram-GBDT baselines for comparison against PyTorch models."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .features import ExtractedDataset


def _sigmoid_array(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _build_tabular_features(dataset: ExtractedDataset) -> np.ndarray:
    seq = dataset.seq_features  # [N, C, W]
    last_step = seq[:, :, -1]
    recent4 = seq[:, :, -4:]
    valid_mask = seq[:, 22, :] < 0.5
    denom = np.maximum(np.sum(valid_mask, axis=1, keepdims=True), 1.0)
    seq_mean = np.sum(seq * valid_mask[:, None, :], axis=2) / denom
    recent_err = np.mean(recent4[:, 7, :], axis=1, keepdims=True)
    recent_iki = np.mean(recent4[:, 0, :], axis=1, keepdims=True)
    return np.concatenate(
        [last_step, seq_mean[:, :9], recent_err, recent_iki, dataset.next_key_features],
        axis=1,
    ).astype(np.float32)


class SlipBaseline:
    name: str

    def fit(self, train: ExtractedDataset) -> None:
        raise NotImplementedError

    def predict_proba(self, dataset: ExtractedDataset) -> np.ndarray:
        raise NotImplementedError

    def predict_next_log_iki(self, dataset: ExtractedDataset) -> np.ndarray:
        raise NotImplementedError


class RuleBasedBaseline(SlipBaseline):
    """Heuristic risk score using recent mistakes, tempo slowdown, and next-key biomechanical load."""

    name = "rule_based"
    _base_logit: float

    def __init__(self) -> None:
        self._base_logit = -2.0

    def fit(self, train: ExtractedDataset) -> None:
        ys = train.y_slip[train.slip_mask]
        rate = float(np.mean(ys)) if ys.size > 0 else 0.1
        rate = max(0.01, min(0.99, rate))
        self._base_logit = float(np.log(rate / (1.0 - rate)))

    def predict_proba(self, dataset: ExtractedDataset) -> np.ndarray:
        nf = dataset.next_key_features
        recent_err = nf[:, 18]
        tempo_drift = nf[:, 19]
        next_sfb = nf[:, 0]
        next_shift = nf[:, 6]
        next_row_jump = nf[:, 5]
        next_key_err = nf[:, 15]
        last_iki_z = dataset.seq_features[:, 0, -1]
        score = (
            self._base_logit
            + 2.4 * recent_err
            + 0.45 * np.maximum(tempo_drift, 0.0)
            + 0.35 * next_sfb
            + 0.40 * next_shift
            + 0.25 * next_row_jump
            + 1.5 * next_key_err
            + 0.15 * np.maximum(last_iki_z, 0.0)
        )
        return _sigmoid_array(score).astype(np.float32)

    def predict_next_log_iki(self, dataset: ExtractedDataset) -> np.ndarray:
        return (
            0.5 * dataset.seq_features[:, 0, -1] + 0.3 * dataset.next_key_features[:, 19]
        ).astype(np.float32)


class GradientBoostingBaseline(SlipBaseline):
    """Histogram gradient boosting baseline (scikit-learn equivalent of LightGBM, no libomp needed)."""

    name = "gbdt_hist"
    _clf: HistGradientBoostingClassifier | None
    _reg: HistGradientBoostingRegressor | None
    _fallback_prob: float
    _fallback_iki: float
    _seed: int

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._clf = None
        self._reg = None
        self._fallback_prob = 0.05
        self._fallback_iki = 0.0

    def fit(self, train: ExtractedDataset) -> None:
        x_all = _build_tabular_features(train)
        x_slip = x_all[train.slip_mask]
        y_slip = train.y_slip[train.slip_mask].astype(np.int32)
        if y_slip.size > 0:
            self._fallback_prob = float(np.mean(y_slip))
        if y_slip.size >= 10 and len(np.unique(y_slip)) >= 2:
            self._clf = HistGradientBoostingClassifier(
                max_iter=80,
                max_depth=4,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=self._seed,
            )
            self._clf.fit(x_slip, y_slip)

        x_iki = x_all[train.iki_mask]
        y_iki = train.y_next_log_iki[train.iki_mask]
        if y_iki.size > 0:
            self._fallback_iki = float(np.mean(y_iki))
        if y_iki.size >= 10:
            self._reg = HistGradientBoostingRegressor(
                max_iter=80,
                max_depth=4,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=self._seed,
            )
            self._reg.fit(x_iki, y_iki)

    def predict_proba(self, dataset: ExtractedDataset) -> np.ndarray:
        n = dataset.seq_features.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        if self._clf is None:
            return np.full(n, self._fallback_prob, dtype=np.float32)
        x_all = _build_tabular_features(dataset)
        return self._clf.predict_proba(x_all)[:, 1].astype(np.float32)

    def predict_next_log_iki(self, dataset: ExtractedDataset) -> np.ndarray:
        n = dataset.seq_features.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        if self._reg is None:
            return np.full(n, self._fallback_iki, dtype=np.float32)
        x_all = _build_tabular_features(dataset)
        return self._reg.predict(x_all).astype(np.float32)
