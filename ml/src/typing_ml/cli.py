"""Typer CLI entry point for Typing Summary ML pipeline."""

import json
from pathlib import Path

import typer

from .pipeline import TrainingPipeline
from .synthetic import generate_synthetic_db
from .trainer import TrainConfig

app = typer.Typer(
    name="typing-ml",
    help="PyTorch biomechanical time-series training, calibration, and ONNX export CLI.",
)


@app.command()
def train(
    db: Path = typer.Option(
        Path("../data/typing.db"),
        "--db",
        help="Path to the SQLite typing.db file (opened READ_ONLY via DuckDB).",
    ),
    contract: Path = typer.Option(
        Path("../config/ml-features.yaml"),
        "--contract",
        help="Path to the shared Feature Contract YAML (SSOT).",
    ),
    out: Path = typer.Option(
        Path("../data/ml"),
        "--out",
        help="Output directory for model.onnx, model-manifest.json, and golden-vectors.json.",
    ),
    epochs: int = typer.Option(
        25, "--epochs", min=1, help="Max training epochs per PyTorch model."
    ),
    batch_size: int = typer.Option(64, "--batch-size", min=4, help="Training batch size."),
    lr: float = typer.Option(2e-3, "--lr", help="AdamW learning rate."),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducible splits/training."),
    min_session_keystrokes: int | None = typer.Option(
        None,
        "--min-session-keystrokes",
        help="Override contract scope.min_session_keystrokes when needed.",
    ),
) -> None:
    """Train baselines & PyTorch models, calibrate logits, verify ONNX parity, and export artifacts."""
    cfg = TrainConfig(epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
    report = TrainingPipeline().run(
        db_path=db,
        contract_path=contract,
        out_dir=out,
        train_config=cfg,
        min_session_keystrokes=min_session_keystrokes,
    )
    typer.echo(json.dumps(report.summary_dict(), indent=2, ensure_ascii=False))


@app.command("generate-synthetic")
def generate_synthetic(
    out: Path = typer.Option(
        Path("artifacts/synthetic.db"),
        "--out",
        help="Destination path for the generated synthetic SQLite database.",
    ),
    sessions: int = typer.Option(8, "--sessions", min=3, help="Number of sessions to generate."),
    strokes: int = typer.Option(120, "--strokes", min=30, help="Keystrokes per session."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
) -> None:
    """Generate a deterministic synthetic SQLite typing DB for testing and reproducible demos."""
    db_path = generate_synthetic_db(
        db_path=out,
        num_sessions=sessions,
        strokes_per_session=strokes,
        seed=seed,
    )
    typer.echo(f"Generated synthetic database: {db_path}")


if __name__ == "__main__":
    app()
