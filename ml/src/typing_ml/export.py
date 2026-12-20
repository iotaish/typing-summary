"""ONNX export, onnxruntime parity verification, manifest and golden vector serialization."""

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from .calibration import CalibrationReport, sigmoid_probs
from .contract import FeatureContract
from .data import SessionSequence
from .features import ExtractedDataset, FeatureExtractor, PersonalBaseline, compute_fatigue_series
from .models import TypingRiskModel
from .trainer import predict_pytorch

MAX_MODEL_SIZE_BYTES = 500_000
PARITY_ATOL = 1e-5


@dataclass
class ExportResult:
    onnx_path: Path
    manifest_path: Path
    golden_vectors_path: Path
    model_size_bytes: int
    onnx_max_abs_diff: float
    golden_count: int


def _round_list(arr: np.ndarray, decimals: int = 7) -> Any:
    return np.round(arr.astype(np.float64), decimals).tolist()


def _serialize_stroke(row_obj: Any) -> dict[str, Any]:
    return {
        "expectedKey": row_obj.expected_key,
        "actualKey": row_obj.actual_key,
        "isCorrect": row_obj.is_correct == 1,
        "prevKey": row_obj.prev_key,
        "ikiMs": round(row_obj.iki_ms, 6),
        "dwellMs": None if row_obj.dwell_ms is None else round(row_obj.dwell_ms, 6),
        "flightMs": None if row_obj.flight_ms is None else round(row_obj.flight_ms, 6),
        "shiftKey": row_obj.shift_key == 1,
        "hand": row_obj.hand,
        "finger": row_obj.finger,
        "rowName": row_obj.row_name,
        "needsShift": row_obj.needs_shift == 1,
        "motionType": row_obj.motion_type,
        "rowJumpAbs": round(row_obj.row_jump_abs, 6),
    }


def _verify_onnx_parity(
    onnx_path: Path,
    model: TypingRiskModel,
    dataset: ExtractedDataset,
) -> float:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    pt_slip, pt_iki = predict_pytorch(model, dataset)

    ort_out = session.run(
        ["slip_logit", "next_log_iki_pred"],
        {
            "seq_features": dataset.seq_features.astype(np.float32),
            "next_key_features": dataset.next_key_features.astype(np.float32),
        },
    )
    ort_slip = np.asarray(ort_out[0], dtype=np.float32).reshape(-1)
    ort_iki = np.asarray(ort_out[1], dtype=np.float32).reshape(-1)

    diff_slip = float(np.max(np.abs(pt_slip - ort_slip))) if pt_slip.size > 0 else 0.0
    diff_iki = float(np.max(np.abs(pt_iki - ort_iki))) if pt_iki.size > 0 else 0.0
    max_diff = max(diff_slip, diff_iki)
    if max_diff > PARITY_ATOL:
        raise RuntimeError(
            f"ONNX parity check failed: max_abs_diff={max_diff:.3e} exceeds atol={PARITY_ATOL:.1e}"
        )
    return max_diff


def _build_golden_vectors(
    model: TypingRiskModel,
    contract: FeatureContract,
    baseline: PersonalBaseline,
    sample_sessions: list[SessionSequence],
    temperature: float,
    max_vectors: int = 12,
) -> list[dict[str, Any]]:
    extractor = FeatureExtractor(contract, baseline)
    window_size = contract.scope.window_size
    vectors: list[dict[str, Any]] = []

    for session in sample_sessions:
        extracted = extractor.extract_session(session)
        n_samples = extracted.seq_features.shape[0]
        if n_samples == 0:
            continue

        logits, iki_preds = predict_pytorch(model, extracted)
        probs = sigmoid_probs(logits, temperature)
        actual_ikis = [float(extracted.y_next_log_iki[i]) for i in range(n_samples)]
        tempo_drifts = [float(extracted.next_key_features[i, 19]) for i in range(n_samples)]
        dwell_drifts = [float(extracted.next_key_features[i, 20]) for i in range(n_samples)]
        fatigues = compute_fatigue_series(
            [float(p) for p in probs],
            actual_ikis,
            [float(v) for v in iki_preds],
            tempo_drifts,
            dwell_drifts,
            contract,
        )

        # Sample evenly including early left-padded steps and full-window steps
        indices = sorted(
            {
                0,
                min(3, n_samples - 1),
                min(window_size - 1, n_samples - 1),
                n_samples // 2,
                n_samples - 1,
            }
        )
        cum_ms = 0.0
        elapsed_arr: list[float] = []
        for idx, row in enumerate(session.rows):
            if idx > 0 and math.isfinite(row.iki_ms):
                cum_ms += max(
                    0.0, min(row.iki_ms, contract.clamping_and_validity.iki_ms.storage_max)
                )
            elapsed_arr.append(cum_ms)

        for t in indices:
            if len(vectors) >= max_vectors:
                return vectors
            start = max(0, t - window_size + 1)
            vectors.append(
                {
                    "id": f"s{session.session_id}_t{t}",
                    "session_id": session.session_id,
                    "step_index": t,
                    "total_strokes": len(session.rows),
                    "elapsed_ms": round(elapsed_arr[t], 6),
                    "raw_window": [_serialize_stroke(r) for r in session.rows[start : t + 1]],
                    "next_stroke": _serialize_stroke(session.rows[t + 1]),
                    "seq_features": _round_list(extracted.seq_features[t]),
                    "next_key_features": _round_list(extracted.next_key_features[t]),
                    "expected": {
                        "slip_logit": float(round(float(logits[t]), 7)),
                        "slip_prob": float(round(float(probs[t]), 7)),
                        "next_log_iki_pred": float(round(float(iki_preds[t]), 7)),
                        "fatigue_score": float(round(fatigues[t], 7)),
                    },
                }
            )
    return vectors


def _build_streaming_session(
    model: TypingRiskModel,
    contract: FeatureContract,
    baseline: PersonalBaseline,
    sample_sessions: list[SessionSequence],
    temperature: float,
    max_strokes: int = 32,
) -> dict[str, Any] | None:
    extractor = FeatureExtractor(contract, baseline)
    for session in sample_sessions:
        if len(session.rows) < 2:
            continue
        limit = min(len(session.rows), max_strokes)
        extracted = extractor.extract_session(session)
        n_steps = limit - 1
        logits, iki_preds = predict_pytorch(model, extracted)
        probs = sigmoid_probs(logits, temperature)
        actual_ikis = [float(extracted.y_next_log_iki[i]) for i in range(n_steps)]
        tempo_drifts = [float(extracted.next_key_features[i, 19]) for i in range(n_steps)]
        dwell_drifts = [float(extracted.next_key_features[i, 20]) for i in range(n_steps)]
        fatigues = compute_fatigue_series(
            [float(p) for p in probs[:n_steps]],
            actual_ikis,
            [float(v) for v in iki_preds[:n_steps]],
            tempo_drifts,
            dwell_drifts,
            contract,
        )

        cum_ms = 0.0
        elapsed_arr: list[float] = []
        for idx, row in enumerate(session.rows[:limit]):
            if idx > 0 and math.isfinite(row.iki_ms):
                cum_ms += max(
                    0.0, min(row.iki_ms, contract.clamping_and_validity.iki_ms.storage_max)
                )
            elapsed_arr.append(cum_ms)

        steps: list[dict[str, Any]] = []
        for t in range(n_steps):
            steps.append(
                {
                    "step_index": t,
                    "elapsed_ms": round(elapsed_arr[t], 6),
                    "actual_next_log_iki": float(round(actual_ikis[t], 7)),
                    "next_key_features": _round_list(extracted.next_key_features[t]),
                    "expected": {
                        "slip_logit": float(round(float(logits[t]), 7)),
                        "slip_prob": float(round(float(probs[t]), 7)),
                        "next_log_iki_pred": float(round(float(iki_preds[t]), 7)),
                        "fatigue_score": float(round(fatigues[t], 7)),
                    },
                }
            )
        return {
            "session_id": session.session_id,
            "strokes": [_serialize_stroke(r) for r in session.rows[:limit]],
            "steps": steps,
        }
    return None


class ArtifactExporter:
    """Exports model.onnx, model-manifest.json, and golden-vectors.json with parity verification."""

    def export(
        self,
        model: TypingRiskModel,
        contract: FeatureContract,
        baseline: PersonalBaseline,
        calibration: CalibrationReport,
        benchmark_results: dict[str, Any],
        selected_model_name: str,
        val_dataset: ExtractedDataset,
        sample_sessions: list[SessionSequence],
        out_dir: Path,
        model_version: str = "1.0.0",
    ) -> ExportResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = out_dir / "model.onnx"
        manifest_path = out_dir / "model-manifest.json"
        golden_path = out_dir / "golden-vectors.json"

        sidecar = out_dir / "model.onnx.data"
        if sidecar.exists():
            sidecar.unlink()

        model.eval()
        channels = len(contract.tensors.seq_features.channels)
        window_size = contract.scope.window_size
        next_dim = len(contract.tensors.next_key_features.features)
        dummy_seq = torch.zeros((1, channels, window_size), dtype=torch.float32)
        dummy_next = torch.zeros((1, next_dim), dtype=torch.float32)

        torch.onnx.export(
            model,
            (dummy_seq, dummy_next),
            str(onnx_path),
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
            input_names=["seq_features", "next_key_features"],
            output_names=["slip_logit", "next_log_iki_pred"],
            dynamic_axes={
                "seq_features": {0: "batch"},
                "next_key_features": {0: "batch"},
                "slip_logit": {0: "batch"},
                "next_log_iki_pred": {0: "batch"},
            },
        )

        if sidecar.exists():
            raise RuntimeError(f"Unexpected external ONNX data file emitted: {sidecar}")

        model_size_bytes = onnx_path.stat().st_size
        if model_size_bytes >= MAX_MODEL_SIZE_BYTES:
            raise RuntimeError(
                f"Exported ONNX model exceeds {MAX_MODEL_SIZE_BYTES} bytes limit (got {model_size_bytes})"
            )

        parity_subset_n = min(64, val_dataset.seq_features.shape[0])
        if parity_subset_n > 0:
            parity_data = ExtractedDataset(
                seq_features=val_dataset.seq_features[:parity_subset_n],
                next_key_features=val_dataset.next_key_features[:parity_subset_n],
                y_slip=val_dataset.y_slip[:parity_subset_n],
                slip_mask=val_dataset.slip_mask[:parity_subset_n],
                y_next_log_iki=val_dataset.y_next_log_iki[:parity_subset_n],
                iki_mask=val_dataset.iki_mask[:parity_subset_n],
                session_ids=val_dataset.session_ids[:parity_subset_n],
            )
            max_abs_diff = _verify_onnx_parity(onnx_path, model, parity_data)
        else:
            max_abs_diff = 0.0

        golden_vectors = _build_golden_vectors(
            model=model,
            contract=contract,
            baseline=baseline,
            sample_sessions=sample_sessions,
            temperature=calibration.temperature,
        )
        streaming_session = _build_streaming_session(
            model=model,
            contract=contract,
            baseline=baseline,
            sample_sessions=sample_sessions,
            temperature=calibration.temperature,
        )

        manifest = {
            "schema_version": contract.schema_version,
            "contract_name": contract.contract_name,
            "model_version": model_version,
            "model_arch": model.model_arch,
            "selected_model": selected_model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "onnx_file": "model.onnx",
            "model_size_bytes": model_size_bytes,
            "onnx_opset": 17,
            "onnx_max_abs_diff": round(max_abs_diff, 9),
            "scope": contract.scope.model_dump(),
            "clamping_and_validity": contract.clamping_and_validity.model_dump(),
            "baseline_normalization": contract.baseline_normalization.model_dump(),
            "categorical_mappings": contract.categorical_mappings.model_dump(),
            "tensors": contract.tensors.model_dump(),
            "calibration": calibration.to_dict(),
            "baseline": baseline.to_dict(),
            "benchmark": benchmark_results,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        golden_payload: dict[str, Any] = {
            "schema_version": contract.schema_version,
            "model_version": model_version,
            "model_arch": model.model_arch,
            "temperature": round(calibration.temperature, 10),
            "atol": PARITY_ATOL,
            "vectors": golden_vectors,
        }
        if streaming_session is not None:
            golden_payload["streaming_session"] = streaming_session
        golden_path.write_text(
            json.dumps(golden_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        return ExportResult(
            onnx_path=onnx_path,
            manifest_path=manifest_path,
            golden_vectors_path=golden_path,
            model_size_bytes=model_size_bytes,
            onnx_max_abs_diff=max_abs_diff,
            golden_count=len(golden_vectors),
        )
