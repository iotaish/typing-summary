"""Feature Contract (SSOT) baseline fitting and tensor extraction."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .contract import FeatureContract, TimingBoundsSpec
from .data import (
    KeystrokeRow,
    SessionSequence,
    compute_motion_type,
    compute_row_jump_abs,
    is_shift_expected,
)


def _is_valid_timing(value: float | None, bounds: TimingBoundsSpec) -> bool:
    if value is None or not math.isfinite(value):
        return False
    if bounds.valid_min_exclusive is not None and value <= bounds.valid_min_exclusive:
        return False
    if bounds.valid_max_exclusive is not None and value >= bounds.valid_max_exclusive:
        return False
    if bounds.valid_min_inclusive is not None and value < bounds.valid_min_inclusive:
        return False
    if bounds.valid_max_inclusive is not None and value > bounds.valid_max_inclusive:
        return False
    return True


def _signed_log_flight(flight_ms: float, scale_ms: float) -> float:
    sign = -1.0 if flight_ms < 0.0 else (1.0 if flight_ms > 0.0 else 0.0)
    return sign * math.log1p(abs(flight_ms) / scale_ms)


def _median_and_mad(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return med, mad


def _clip(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -40.0))
    return z / (1.0 + z)


@dataclass
class BaselineStats:
    log_iki_median: float
    log_iki_mad: float
    log_dwell_median: float
    log_dwell_mad: float
    flight_slog_median: float
    flight_slog_mad: float
    error_rate: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_iki_median": round(self.log_iki_median, 10),
            "log_iki_mad": round(self.log_iki_mad, 10),
            "log_dwell_median": round(self.log_dwell_median, 10),
            "log_dwell_mad": round(self.log_dwell_mad, 10),
            "flight_slog_median": round(self.flight_slog_median, 10),
            "flight_slog_mad": round(self.flight_slog_mad, 10),
            "error_rate": round(self.error_rate, 10),
            "sample_count": self.sample_count,
        }


@dataclass
class PersonalBaseline:
    key_stats: dict[str, BaselineStats]
    motion_stats: dict[str, BaselineStats]
    global_stats: BaselineStats
    cold_start_stats: BaselineStats

    def resolve(self, expected_key: str, motion_type: str, min_key_samples: int) -> BaselineStats:
        key_stat = self.key_stats.get(expected_key)
        if key_stat is not None and key_stat.sample_count >= min_key_samples:
            return key_stat
        motion_stat = self.motion_stats.get(motion_type)
        if motion_stat is not None and motion_stat.sample_count >= min_key_samples:
            return motion_stat
        if self.global_stats.sample_count > 0:
            return self.global_stats
        return self.cold_start_stats

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_stats": {k: v.to_dict() for k, v in sorted(self.key_stats.items())},
            "motion_stats": {k: v.to_dict() for k, v in sorted(self.motion_stats.items())},
            "global_stats": self.global_stats.to_dict(),
            "cold_start_stats": self.cold_start_stats.to_dict(),
        }


def _make_cold_start_stats(contract: FeatureContract) -> BaselineStats:
    norm = contract.baseline_normalization
    defaults = norm.cold_start_defaults
    return BaselineStats(
        log_iki_median=math.log(defaults.iki_ms + norm.eps_ms),
        log_iki_mad=0.25,
        log_dwell_median=math.log(defaults.dwell_ms + norm.eps_ms),
        log_dwell_mad=0.20,
        flight_slog_median=_signed_log_flight(defaults.flight_ms, norm.flight_log_scale_ms),
        flight_slog_mad=0.35,
        error_rate=0.04,
        sample_count=0,
    )


def _stats_from_lists(
    log_ikis: list[float],
    log_dwells: list[float],
    flight_slogs: list[float],
    mistakes: int,
    total_count: int,
    fallback: BaselineStats,
) -> BaselineStats:
    if log_ikis:
        iki_med, iki_mad = _median_and_mad(log_ikis)
    else:
        iki_med, iki_mad = fallback.log_iki_median, fallback.log_iki_mad

    if log_dwells:
        dwell_med, dwell_mad = _median_and_mad(log_dwells)
    else:
        dwell_med, dwell_mad = fallback.log_dwell_median, fallback.log_dwell_mad

    if flight_slogs:
        flight_med, flight_mad = _median_and_mad(flight_slogs)
    else:
        flight_med, flight_mad = fallback.flight_slog_median, fallback.flight_slog_mad

    err_rate = (mistakes / total_count) if total_count > 0 else fallback.error_rate
    return BaselineStats(
        log_iki_median=iki_med,
        log_iki_mad=iki_mad,
        log_dwell_median=dwell_med,
        log_dwell_mad=dwell_mad,
        flight_slog_median=flight_med,
        flight_slog_mad=flight_mad,
        error_rate=err_rate,
        sample_count=total_count,
    )


class BaselineFitter:
    """Fits key/motion/global robust median/MAD baselines strictly from training sessions."""

    def fit(
        self, train_sessions: list[SessionSequence], contract: FeatureContract
    ) -> PersonalBaseline:
        norm = contract.baseline_normalization
        bounds = contract.clamping_and_validity
        cold = _make_cold_start_stats(contract)

        g_iki: list[float] = []
        g_dwell: list[float] = []
        g_flight: list[float] = []
        g_miss = 0
        g_total = 0

        by_key: dict[str, tuple[list[float], list[float], list[float], list[int]]] = {}
        by_motion: dict[str, tuple[list[float], list[float], list[float], list[int]]] = {}

        for session in train_sessions:
            for row in session.rows:
                g_total += 1
                is_miss = 1 if row.is_correct == 0 else 0
                g_miss += is_miss

                k_bucket = by_key.setdefault(row.expected_key, ([], [], [], [0, 0]))
                m_bucket = by_motion.setdefault(row.motion_type, ([], [], [], [0, 0]))
                k_bucket[3][0] += is_miss
                k_bucket[3][1] += 1
                m_bucket[3][0] += is_miss
                m_bucket[3][1] += 1

                if _is_valid_timing(row.iki_ms, bounds.iki_ms):
                    val = math.log(row.iki_ms + norm.eps_ms)
                    g_iki.append(val)
                    k_bucket[0].append(val)
                    m_bucket[0].append(val)
                if row.dwell_ms is not None and _is_valid_timing(row.dwell_ms, bounds.dwell_ms):
                    val = math.log(row.dwell_ms + norm.eps_ms)
                    g_dwell.append(val)
                    k_bucket[1].append(val)
                    m_bucket[1].append(val)
                if row.flight_ms is not None and _is_valid_timing(row.flight_ms, bounds.flight_ms):
                    val = _signed_log_flight(row.flight_ms, norm.flight_log_scale_ms)
                    g_flight.append(val)
                    k_bucket[2].append(val)
                    m_bucket[2].append(val)

        global_stats = _stats_from_lists(g_iki, g_dwell, g_flight, g_miss, g_total, cold)
        motion_stats = {
            motion: _stats_from_lists(b[0], b[1], b[2], b[3][0], b[3][1], global_stats)
            for motion, b in by_motion.items()
        }
        key_stats = {
            key: _stats_from_lists(b[0], b[1], b[2], b[3][0], b[3][1], global_stats)
            for key, b in by_key.items()
        }
        return PersonalBaseline(
            key_stats=key_stats,
            motion_stats=motion_stats,
            global_stats=global_stats,
            cold_start_stats=cold,
        )


@dataclass
class ExtractedDataset:
    seq_features: np.ndarray  # [N, C, W] float32
    next_key_features: np.ndarray  # [N, F] float32
    y_slip: np.ndarray  # [N] float32
    slip_mask: np.ndarray  # [N] bool
    y_next_log_iki: np.ndarray  # [N] float32
    iki_mask: np.ndarray  # [N] bool
    session_ids: np.ndarray  # [N] int64


class FeatureExtractor:
    """Deterministic Feature Contract extractor producing NCW sequence and next-key tensors."""

    def __init__(self, contract: FeatureContract, baseline: PersonalBaseline) -> None:
        self.contract = contract
        self.baseline = baseline
        self.window_size = contract.scope.window_size
        self.num_channels = len(contract.tensors.seq_features.channels)
        self.num_next_features = len(contract.tensors.next_key_features.features)

    def _norm_z(self, value: float, median: float, mad: float) -> float:
        norm = self.contract.baseline_normalization
        scale = max(mad * norm.mad_scale_factor, norm.min_scale_log)
        return _clip((value - median) / scale, norm.clip_z[0], norm.clip_z[1])

    def _encode_stroke_channel(self, row: KeystrokeRow, stats: BaselineStats) -> np.ndarray:
        norm = self.contract.baseline_normalization
        bounds = self.contract.clamping_and_validity
        cats = self.contract.categorical_mappings
        vec = np.zeros(self.num_channels, dtype=np.float32)

        if _is_valid_timing(row.iki_ms, bounds.iki_ms):
            log_iki = math.log(row.iki_ms + norm.eps_ms)
            vec[0] = self._norm_z(log_iki, stats.log_iki_median, stats.log_iki_mad)
            vec[1] = 1.0
        else:
            vec[0] = 0.0
            vec[1] = 0.0

        if row.dwell_ms is not None and _is_valid_timing(row.dwell_ms, bounds.dwell_ms):
            log_dwell = math.log(row.dwell_ms + norm.eps_ms)
            vec[2] = self._norm_z(log_dwell, stats.log_dwell_median, stats.log_dwell_mad)
            vec[3] = 0.0
        else:
            vec[2] = 0.0
            vec[3] = 1.0

        if row.flight_ms is not None and _is_valid_timing(row.flight_ms, bounds.flight_ms):
            slog = _signed_log_flight(row.flight_ms, norm.flight_log_scale_ms)
            vec[4] = self._norm_z(slog, stats.flight_slog_median, stats.flight_slog_mad)
            vec[5] = 0.0
            vec[6] = 1.0 if row.flight_ms < 0.0 else 0.0
        else:
            vec[4] = 0.0
            vec[5] = 1.0
            vec[6] = 0.0

        vec[7] = 1.0 if row.is_correct == 0 else 0.0
        vec[8] = 1.0 if row.shift_key == 1 else 0.0

        if row.motion_type in cats.motion_types:
            vec[9 + cats.motion_types.index(row.motion_type)] = 1.0
        else:
            vec[9 + cats.motion_types.index("UNMAPPED")] = 1.0

        vec[14] = float(row.row_jump_abs)

        if row.hand is not None and row.hand in cats.hands:
            vec[15 + cats.hands.index(row.hand)] = 1.0
        if row.finger is not None and row.finger in cats.fingers:
            vec[17 + cats.fingers.index(row.finger)] = 1.0

        vec[22] = 0.0  # is_padding
        return vec

    def extract_session(self, session: SessionSequence) -> ExtractedDataset:
        rows = session.rows
        n = len(rows)
        if n < 2:
            return ExtractedDataset(
                seq_features=np.zeros((0, self.num_channels, self.window_size), dtype=np.float32),
                next_key_features=np.zeros((0, self.num_next_features), dtype=np.float32),
                y_slip=np.zeros((0,), dtype=np.float32),
                slip_mask=np.zeros((0,), dtype=bool),
                y_next_log_iki=np.zeros((0,), dtype=np.float32),
                iki_mask=np.zeros((0,), dtype=bool),
                session_ids=np.zeros((0,), dtype=np.int64),
            )

        norm = self.contract.baseline_normalization
        bounds = self.contract.clamping_and_validity
        cats = self.contract.categorical_mappings
        horizon_k = self.contract.scope.horizon_k

        per_stroke = np.zeros((n, self.num_channels), dtype=np.float32)
        iki_z = np.zeros(n, dtype=np.float32)
        iki_ok = np.zeros(n, dtype=bool)
        dwell_z = np.zeros(n, dtype=np.float32)
        dwell_ok = np.zeros(n, dtype=bool)
        elapsed_ms = np.zeros(n, dtype=np.float64)

        cum_ms = 0.0
        for i, row in enumerate(rows):
            stats = self.baseline.resolve(row.expected_key, row.motion_type, norm.min_key_samples)
            encoded = self._encode_stroke_channel(row, stats)
            per_stroke[i] = encoded
            iki_z[i] = encoded[0]
            iki_ok[i] = encoded[1] > 0.5
            dwell_z[i] = encoded[2]
            dwell_ok[i] = encoded[3] < 0.5
            if i > 0 and math.isfinite(row.iki_ms):
                cum_ms += max(0.0, min(row.iki_ms, bounds.iki_ms.storage_max))
            elapsed_ms[i] = cum_ms

        samples = n - 1
        seq_out = np.zeros((samples, self.num_channels, self.window_size), dtype=np.float32)
        next_out = np.zeros((samples, self.num_next_features), dtype=np.float32)
        y_slip = np.zeros(samples, dtype=np.float32)
        slip_mask = np.zeros(samples, dtype=bool)
        y_next_iki = np.zeros(samples, dtype=np.float32)
        iki_mask = np.zeros(samples, dtype=bool)

        for t in range(samples):
            start = max(0, t - self.window_size + 1)
            win = per_stroke[start : t + 1]
            win_len = win.shape[0]
            pad_len = self.window_size - win_len
            if pad_len > 0:
                seq_out[t, 22, :pad_len] = 1.0  # is_padding channel
            seq_out[t, :, pad_len:] = win.T

            prev_row = rows[t]
            next_row = rows[t + 1]
            next_motion = compute_motion_type(
                prev_row.expected_key,
                next_row.expected_key,
                next_row.hand,
                next_row.finger,
                prev_row.hand,
                prev_row.finger,
            )
            next_row_jump = compute_row_jump_abs(
                next_row.row_name,
                prev_row.row_name,
                cats.row_indices,
                cats.row_jump_divisor,
            )
            next_stats = self.baseline.resolve(
                next_row.expected_key, next_motion, norm.min_key_samples
            )

            nf = next_out[t]
            if next_motion in cats.motion_types:
                nf[cats.motion_types.index(next_motion)] = 1.0
            else:
                nf[cats.motion_types.index("UNMAPPED")] = 1.0
            nf[5] = float(next_row_jump)
            nf[6] = 1.0 if is_shift_expected(next_row.expected_key, next_row.needs_shift) else 0.0
            if next_row.hand is not None and next_row.hand in cats.hands:
                nf[7 + cats.hands.index(next_row.hand)] = 1.0
            if next_row.finger is not None and next_row.finger in cats.fingers:
                nf[9 + cats.fingers.index(next_row.finger)] = 1.0
            nf[14] = float(next_stats.log_iki_median - self.baseline.global_stats.log_iki_median)
            nf[15] = float(next_stats.error_rate)
            nf[16] = float(min((t + 1) / 300.0, 1.0))
            nf[17] = float(min(elapsed_ms[t] / 300000.0, 1.0))
            nf[18] = float(np.mean(per_stroke[start : t + 1, 7]))

            # Strictly causal opening baseline over prefix up to min(t + 1, window_size)
            opening_end = min(t + 1, self.window_size)
            opening_iki_vals = iki_z[:opening_end][iki_ok[:opening_end]]
            opening_iki_mean = (
                float(np.mean(opening_iki_vals)) if opening_iki_vals.size > 0 else 0.0
            )
            opening_dwell_vals = dwell_z[:opening_end][dwell_ok[:opening_end]]
            opening_dwell_mean = (
                float(np.mean(opening_dwell_vals)) if opening_dwell_vals.size > 0 else 0.0
            )

            recent_iki_vals = iki_z[start : t + 1][iki_ok[start : t + 1]]
            recent_iki_mean = float(np.mean(recent_iki_vals)) if recent_iki_vals.size > 0 else 0.0
            recent_dwell_vals = dwell_z[start : t + 1][dwell_ok[start : t + 1]]
            recent_dwell_mean = (
                float(np.mean(recent_dwell_vals)) if recent_dwell_vals.size > 0 else 0.0
            )
            nf[19] = _clip(recent_iki_mean - opening_iki_mean, -5.0, 5.0)
            nf[20] = _clip(recent_dwell_mean - opening_dwell_mean, -5.0, 5.0)

            future_end = min(n, t + 1 + horizon_k)
            has_mistake = any(rows[j].is_correct == 0 for j in range(t + 1, future_end))
            full_horizon = (t + horizon_k) < n
            y_slip[t] = 1.0 if has_mistake else 0.0
            slip_mask[t] = full_horizon or has_mistake

            y_next_iki[t] = iki_z[t + 1]
            iki_mask[t] = bool(iki_ok[t + 1])

        return ExtractedDataset(
            seq_features=seq_out,
            next_key_features=next_out,
            y_slip=y_slip,
            slip_mask=slip_mask,
            y_next_log_iki=y_next_iki,
            iki_mask=iki_mask,
            session_ids=np.full(samples, session.session_id, dtype=np.int64),
        )

    def extract_sessions(self, sessions: list[SessionSequence]) -> ExtractedDataset:
        parts = [self.extract_session(s) for s in sessions]
        non_empty = [p for p in parts if p.seq_features.shape[0] > 0]
        if not non_empty:
            return ExtractedDataset(
                seq_features=np.zeros((0, self.num_channels, self.window_size), dtype=np.float32),
                next_key_features=np.zeros((0, self.num_next_features), dtype=np.float32),
                y_slip=np.zeros((0,), dtype=np.float32),
                slip_mask=np.zeros((0,), dtype=bool),
                y_next_log_iki=np.zeros((0,), dtype=np.float32),
                iki_mask=np.zeros((0,), dtype=bool),
                session_ids=np.zeros((0,), dtype=np.int64),
            )
        return ExtractedDataset(
            seq_features=np.concatenate([p.seq_features for p in non_empty], axis=0),
            next_key_features=np.concatenate([p.next_key_features for p in non_empty], axis=0),
            y_slip=np.concatenate([p.y_slip for p in non_empty], axis=0),
            slip_mask=np.concatenate([p.slip_mask for p in non_empty], axis=0),
            y_next_log_iki=np.concatenate([p.y_next_log_iki for p in non_empty], axis=0),
            iki_mask=np.concatenate([p.iki_mask for p in non_empty], axis=0),
            session_ids=np.concatenate([p.session_ids for p in non_empty], axis=0),
        )


def compute_fatigue_series(
    slip_probs: list[float],
    actual_log_ikis: list[float],
    pred_log_ikis: list[float],
    tempo_drifts: list[float],
    dwell_drifts: list[float],
    contract: FeatureContract,
) -> list[float]:
    """Computes the EMA-smoothed fatigue score series in [0, 1] per config/ml-features.yaml."""
    cfg = contract.tensors.fatigue_score
    w = cfg.weights
    lo, hi = cfg.range
    alpha = cfg.ema_alpha
    scores: list[float] = []
    ema_val: float | None = None

    for slip_p, act_iki, pred_iki, t_drift, d_drift in zip(
        slip_probs, actual_log_ikis, pred_log_ikis, tempo_drifts, dwell_drifts, strict=True
    ):
        raw = (
            w.slip_prob * slip_p
            + w.iki_residual * _sigmoid((act_iki - pred_iki) / 0.5)
            + w.tempo_drift * _sigmoid(t_drift)
            + w.dwell_drift * _sigmoid(d_drift)
        )
        clamped = _clip(raw, lo, hi)
        ema_val = clamped if ema_val is None else (alpha * clamped + (1.0 - alpha) * ema_val)
        scores.append(float(ema_val))
    return scores
