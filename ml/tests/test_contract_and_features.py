"""Unit tests for Feature Contract validation, SQLite loading, splitting, and feature extraction."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from typing_ml.contract import load_feature_contract
from typing_ml.data import SQLiteSessionLoader
from typing_ml.features import BaselineFitter, FeatureExtractor, compute_fatigue_series
from typing_ml.split import TemporalSessionSplitter
from typing_ml.synthetic import generate_synthetic_db

CONTRACT_PATH = Path(__file__).resolve().parents[2] / "config" / "ml-features.yaml"


def test_load_feature_contract_validates_ssot() -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    assert contract.schema_version == "1.0.0"
    assert contract.scope.window_size == 24
    assert contract.tensors.seq_features.shape == ("batch", 23, 24)
    assert len(contract.tensors.seq_features.channels) == 23
    assert contract.tensors.next_key_features.shape == ("batch", 21)
    assert len(contract.tensors.next_key_features.features) == 21


def test_contract_rejects_mismatched_shape(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))
    raw["tensors"]["seq_features"]["shape"] = ["batch", 99, 24]
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="seq_features.shape"):
        load_feature_contract(bad_path)


def test_temporal_splitter_prevents_session_leakage(tmp_path: Path) -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    db_path = generate_synthetic_db(tmp_path / "synth.db", num_sessions=6, strokes_per_session=50)
    sessions = SQLiteSessionLoader().load(db_path, contract)

    split = TemporalSessionSplitter().split(sessions)
    train_ids = {s.session_id for s in split.train}
    val_ids = {s.session_id for s in split.val}
    test_ids = {s.session_id for s in split.test}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert max(s.started_at for s in split.train) < min(s.started_at for s in split.val)
    assert max(s.started_at for s in split.val) < min(s.started_at for s in split.test)

    with pytest.raises(ValueError, match="at least 3"):
        TemporalSessionSplitter().split(sessions[:2])


def test_feature_extractor_padding_masks_and_rollover(tmp_path: Path) -> None:
    contract = load_feature_contract(CONTRACT_PATH)
    db_path = generate_synthetic_db(tmp_path / "synth.db", num_sessions=4, strokes_per_session=45)
    sessions = SQLiteSessionLoader().load(db_path, contract)
    baseline = BaselineFitter().fit(sessions[1:], contract)
    extractor = FeatureExtractor(contract, baseline)

    # Session 0 is legacy (all dwell_ms and flight_ms are NULL)
    legacy_ds = extractor.extract_session(sessions[0])
    assert legacy_ds.seq_features.shape == (44, 23, 24)
    assert legacy_ds.next_key_features.shape == (44, 21)
    # First step (t=0) has 23 left-padded slots and 1 real slot at index 23
    assert np.allclose(legacy_ds.seq_features[0, 22, :23], 1.0)
    assert legacy_ds.seq_features[0, 22, 23] == 0.0
    # First keystroke has iki_valid = 0 and flight_missing = 1
    assert legacy_ds.seq_features[0, 1, 23] == 0.0
    assert legacy_ds.seq_features[0, 5, 23] == 1.0
    # Strict causality: opening drift must be 0.0 at t=0
    assert legacy_ds.next_key_features[0, 19] == 0.0
    assert legacy_ds.next_key_features[0, 20] == 0.0
    # All non-padded legacy dwell_missing and flight_missing flags must equal 1
    assert np.allclose(legacy_ds.seq_features[:, 3, -1], 1.0)
    assert np.allclose(legacy_ds.seq_features[:, 5, -1], 1.0)

    # Later session has real dwell/flight measurements (including negative rollover flight)
    modern_ds = extractor.extract_session(sessions[1])
    assert np.any(modern_ds.seq_features[:, 3, -1] == 0.0)
    assert np.any(modern_ds.seq_features[:, 5, -1] == 0.0)
    assert np.any(modern_ds.seq_features[:, 6, -1] == 1.0) or any(
        (r.flight_ms is not None and r.flight_ms < 0) for r in sessions[1].rows
    )

    fatigues = compute_fatigue_series(
        slip_probs=[0.1, 0.4, 0.8],
        actual_log_ikis=[-0.2, 0.3, 0.9],
        pred_log_ikis=[0.0, 0.0, 0.1],
        tempo_drifts=[-0.1, 0.2, 0.7],
        dwell_drifts=[0.0, 0.1, 0.5],
        contract=contract,
    )
    assert len(fatigues) == 3
    assert all(0.0 <= val <= 1.0 for val in fatigues)
    assert fatigues[0] < fatigues[1] < fatigues[2]
