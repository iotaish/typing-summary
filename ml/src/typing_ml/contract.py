"""Pydantic v2 schema and loader for the shared ML Feature Contract (config/ml-features.yaml)."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator


class ScopeSpec(BaseModel):
    input_modes: list[str]
    min_session_keystrokes: int
    window_size: int
    horizon_k: int


class TimingBoundsSpec(BaseModel):
    storage_min: float
    storage_max: float
    valid_min_exclusive: float | None = None
    valid_max_exclusive: float | None = None
    valid_min_inclusive: float | None = None
    valid_max_inclusive: float | None = None

    @model_validator(mode="after")
    def validate_storage_bounds(self) -> "TimingBoundsSpec":
        if self.storage_min >= self.storage_max:
            raise ValueError("storage_min must be < storage_max")
        return self


class ClampingAndValiditySpec(BaseModel):
    iki_ms: TimingBoundsSpec
    dwell_ms: TimingBoundsSpec
    flight_ms: TimingBoundsSpec


class ColdStartDefaultsSpec(BaseModel):
    iki_ms: float
    dwell_ms: float
    flight_ms: float


class BaselineFormulasSpec(BaseModel):
    iki_log_rel: str
    dwell_log_rel: str
    flight_signed_log: str
    flight_rel: str


class BaselineNormalizationSpec(BaseModel):
    eps_ms: float
    flight_log_scale_ms: float
    min_key_samples: int
    fallback_hierarchy: list[str]
    mad_scale_factor: float
    min_scale_log: float
    clip_z: tuple[float, float]
    cold_start_defaults: ColdStartDefaultsSpec
    formulas: BaselineFormulasSpec

    @model_validator(mode="after")
    def validate_scales(self) -> "BaselineNormalizationSpec":
        if self.eps_ms <= 0 or self.flight_log_scale_ms <= 0 or self.min_scale_log <= 0:
            raise ValueError("Normalization scales must be > 0")
        if self.clip_z[0] >= self.clip_z[1]:
            raise ValueError("clip_z must satisfy min < max")
        return self


class CategoricalMappingsSpec(BaseModel):
    row_indices: dict[str, int]
    row_jump_divisor: float
    motion_types: list[str]
    hands: list[str]
    fingers: list[str]

    @model_validator(mode="after")
    def validate_mappings(self) -> "CategoricalMappingsSpec":
        if self.row_jump_divisor <= 0:
            raise ValueError("row_jump_divisor must be > 0")
        for label, values in (
            ("motion_types", self.motion_types),
            ("hands", self.hands),
            ("fingers", self.fingers),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate entry in categorical_mappings.{label}")
        return self


class SeqFeaturesSpec(BaseModel):
    dtype: str
    layout: Literal["NCW"]
    shape: tuple[str, int, int]
    padding: str
    channels: list[str]


class NextKeyFeaturesSpec(BaseModel):
    dtype: str
    shape: tuple[str, int]
    features: list[str]


class OutputTensorSpec(BaseModel):
    dtype: str
    shape: tuple[str, int]
    calibration: str | None = None


class OutputsSpec(BaseModel):
    slip_logit: OutputTensorSpec
    next_log_iki_pred: OutputTensorSpec


class FatigueWeightsSpec(BaseModel):
    slip_prob: float
    iki_residual: float
    tempo_drift: float
    dwell_drift: float


class FatigueScoreSpec(BaseModel):
    range: tuple[float, float]
    ema_alpha: float
    weights: FatigueWeightsSpec
    formula: str

    @model_validator(mode="after")
    def validate_weights(self) -> "FatigueScoreSpec":
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("fatigue_score.ema_alpha must be in (0, 1]")
        weight_sum = (
            self.weights.slip_prob
            + self.weights.iki_residual
            + self.weights.tempo_drift
            + self.weights.dwell_drift
        )
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(f"fatigue_score.weights must sum to 1.0 (got {weight_sum})")
        return self


class TensorsSpec(BaseModel):
    seq_features: SeqFeaturesSpec
    next_key_features: NextKeyFeaturesSpec
    outputs: OutputsSpec
    fatigue_score: FatigueScoreSpec


class FeatureContract(BaseModel):
    schema_version: str
    contract_name: str
    scope: ScopeSpec
    clamping_and_validity: ClampingAndValiditySpec
    baseline_normalization: BaselineNormalizationSpec
    categorical_mappings: CategoricalMappingsSpec
    tensors: TensorsSpec
    edge_cases: dict[str, str]

    @model_validator(mode="after")
    def validate_shapes(self) -> "FeatureContract":
        if not (16 <= self.scope.window_size <= 32):
            raise ValueError(f"window_size ({self.scope.window_size}) must be in [16, 32]")
        seq_c = self.tensors.seq_features.shape[1]
        seq_w = self.tensors.seq_features.shape[2]
        channels = self.tensors.seq_features.channels
        if len(channels) != len(set(channels)):
            raise ValueError("Duplicate channel name in seq_features.channels")
        if seq_c != len(channels) or seq_w != self.scope.window_size:
            raise ValueError(
                f"seq_features.shape must be [batch, {len(channels)}, {self.scope.window_size}]"
            )
        next_f = self.tensors.next_key_features.shape[1]
        features = self.tensors.next_key_features.features
        if len(features) != len(set(features)):
            raise ValueError("Duplicate feature name in next_key_features.features")
        if next_f != len(features):
            raise ValueError(f"next_key_features.shape must be [batch, {len(features)}]")
        return self


def load_feature_contract(path: Path) -> FeatureContract:
    """Loads and validates `config/ml-features.yaml`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Feature contract at {path} must be a YAML mapping")
    return FeatureContract.model_validate(raw)
