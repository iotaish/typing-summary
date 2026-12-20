"""End-to-end tests for TrainingPipeline, ONNX export parity, manifests, and Typer CLI."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from typer.testing import CliRunner

from typing_ml.cli import app
from typing_ml.export import MAX_MODEL_SIZE_BYTES, PARITY_ATOL
from typing_ml.pipeline import TrainingPipeline
from typing_ml.synthetic import generate_synthetic_db
from typing_ml.trainer import TrainConfig

CONTRACT_PATH = Path(__file__).resolve().parents[2] / "config" / "ml-features.yaml"


def test_training_pipeline_end_to_end_and_onnx_parity(tmp_path: Path) -> None:
    db_path = generate_synthetic_db(
        tmp_path / "synthetic.db",
        num_sessions=6,
        strokes_per_session=90,
        seed=7,
    )
    out_dir = tmp_path / "artifacts"

    report = TrainingPipeline().run(
        db_path=db_path,
        contract_path=CONTRACT_PATH,
        out_dir=out_dir,
        train_config=TrainConfig(epochs=3, batch_size=32, seed=7),
    )

    assert set(report.all_metrics.keys()) == {"rule_based", "gbdt_hist", "tcn", "gru"}
    assert report.selected_model in {"tcn", "gru"}
    assert report.export_result.onnx_path.exists()
    assert not (out_dir / "model.onnx.data").exists()
    assert report.export_result.model_size_bytes < MAX_MODEL_SIZE_BYTES
    assert report.export_result.onnx_max_abs_diff <= PARITY_ATOL
    assert report.export_result.golden_count > 0

    manifest = json.loads(report.export_result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0.0"
    assert manifest["selected_model"] == report.selected_model
    assert manifest["calibration"]["temperature"] >= 0.25
    assert set(manifest["benchmark"]["models"].keys()) == {
        "rule_based",
        "gbdt_hist",
        "tcn",
        "gru",
    }

    golden = json.loads(report.export_result.golden_vectors_path.read_text(encoding="utf-8"))
    assert len(golden["vectors"]) == report.export_result.golden_count

    session = ort.InferenceSession(
        str(report.export_result.onnx_path),
        providers=["CPUExecutionProvider"],
    )
    for vec in golden["vectors"]:
        seq = np.asarray(vec["seq_features"], dtype=np.float32)[None, :, :]
        nxt = np.asarray(vec["next_key_features"], dtype=np.float32)[None, :]
        assert seq.shape == (1, 23, 24)
        assert nxt.shape == (1, 21)
        out_slip, out_iki = session.run(
            ["slip_logit", "next_log_iki_pred"],
            {"seq_features": seq, "next_key_features": nxt},
        )
        assert (
            abs(float(np.asarray(out_slip).item()) - vec["expected"]["slip_logit"]) <= PARITY_ATOL
        )
        assert (
            abs(float(np.asarray(out_iki).item()) - vec["expected"]["next_log_iki_pred"])
            <= PARITY_ATOL
        )


def test_cli_generate_and_train_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    db_path = tmp_path / "cli_synth.db"
    out_dir = tmp_path / "cli_out"

    gen_res = runner.invoke(
        app,
        ["generate-synthetic", "--out", str(db_path), "--sessions", "4", "--strokes", "60"],
    )
    assert gen_res.exit_code == 0, gen_res.output
    assert db_path.exists()

    train_res = runner.invoke(
        app,
        [
            "train",
            "--db",
            str(db_path),
            "--contract",
            str(CONTRACT_PATH),
            "--out",
            str(out_dir),
            "--epochs",
            "2",
        ],
    )
    assert train_res.exit_code == 0, train_res.output
    payload = json.loads(train_res.output)
    assert payload["selected_model"] in {"tcn", "gru"}
    assert (out_dir / "model.onnx").exists()
    assert (out_dir / "model-manifest.json").exists()
    assert (out_dir / "golden-vectors.json").exists()
