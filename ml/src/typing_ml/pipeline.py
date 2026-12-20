"""End-to-end training, baseline benchmarking, calibration, and ONNX export pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .baselines import GradientBoostingBaseline, RuleBasedBaseline
from .calibration import CalibrationReport, TemperatureScaler, sigmoid_probs
from .contract import load_feature_contract
from .data import SQLiteSessionLoader
from .export import ArtifactExporter, ExportResult
from .features import BaselineFitter, FeatureExtractor
from .metrics import EvaluationMetrics, MetricsEvaluator
from .models import CausalTCNModel, LightweightGRUModel, TypingRiskModel
from .split import TemporalSessionSplitter
from .trainer import PyTorchTrainer, TrainConfig, predict_pytorch


@dataclass
class PipelineReport:
    selected_model: str
    selected_metrics: EvaluationMetrics
    all_metrics: dict[str, EvaluationMetrics]
    calibration: CalibrationReport
    export_result: ExportResult
    session_counts: dict[str, int]
    sample_counts: dict[str, int]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "selected_model": self.selected_model,
            "session_counts": self.session_counts,
            "sample_counts": self.sample_counts,
            "calibration": self.calibration.to_dict(),
            "metrics": {name: m.to_dict() for name, m in self.all_metrics.items()},
            "export": {
                "onnx_path": str(self.export_result.onnx_path),
                "manifest_path": str(self.export_result.manifest_path),
                "golden_vectors_path": str(self.export_result.golden_vectors_path),
                "model_size_bytes": self.export_result.model_size_bytes,
                "onnx_max_abs_diff": self.export_result.onnx_max_abs_diff,
                "golden_count": self.export_result.golden_count,
            },
        }


def _selection_score(metrics: EvaluationMetrics) -> tuple[float, float]:
    # Prefer higher PR-AUC; fall back to lower Brier score when test split has a single class.
    pr = -1.0 if metrics.pr_auc is None else metrics.pr_auc
    return (pr, -metrics.brier_score)


class TrainingPipeline:
    """Orchestrates load -> temporal split -> baseline fit -> benchmark -> calibrate -> export."""

    def run(
        self,
        db_path: Path,
        contract_path: Path,
        out_dir: Path,
        train_config: TrainConfig | None = None,
        min_session_keystrokes: int | None = None,
    ) -> PipelineReport:
        cfg = train_config or TrainConfig()
        contract = load_feature_contract(contract_path)
        loader = SQLiteSessionLoader()
        sessions = loader.load(
            db_path=db_path,
            contract=contract,
            min_session_keystrokes=min_session_keystrokes,
        )
        split = TemporalSessionSplitter().split(sessions)

        baseline = BaselineFitter().fit(split.train, contract)
        extractor = FeatureExtractor(contract, baseline)
        train_ds = extractor.extract_sessions(split.train)
        val_ds = extractor.extract_sessions(split.val)
        test_ds = extractor.extract_sessions(split.test)

        evaluator = MetricsEvaluator()
        all_metrics: dict[str, EvaluationMetrics] = {}

        # 1. Baselines
        for b_model in (RuleBasedBaseline(), GradientBoostingBaseline(seed=cfg.seed)):
            b_model.fit(train_ds)
            probs = b_model.predict_proba(test_ds)
            ikis = b_model.predict_next_log_iki(test_ds)
            all_metrics[b_model.name] = evaluator.evaluate(
                model_name=b_model.name,
                y_slip=test_ds.y_slip,
                slip_mask=test_ds.slip_mask,
                slip_prob=probs,
                y_next_log_iki=test_ds.y_next_log_iki,
                iki_mask=test_ds.iki_mask,
                next_log_iki_pred=ikis,
            )

        # 2. PyTorch time-series candidates
        seq_channels = len(contract.tensors.seq_features.channels)
        next_key_dim = len(contract.tensors.next_key_features.features)
        candidates: dict[str, TypingRiskModel] = {
            "tcn": CausalTCNModel(seq_channels=seq_channels, next_key_dim=next_key_dim),
            "gru": LightweightGRUModel(seq_channels=seq_channels, next_key_dim=next_key_dim),
        }

        trainer = PyTorchTrainer(cfg)
        scaler = TemperatureScaler()
        fitted_nn: dict[str, tuple[TypingRiskModel, CalibrationReport]] = {}

        for name, model in candidates.items():
            trainer.fit(model, train_ds, val_ds)
            val_logits, _ = predict_pytorch(model, val_ds)
            cal_report = scaler.fit(val_logits, val_ds.y_slip, val_ds.slip_mask)
            test_logits, test_ikis = predict_pytorch(model, test_ds)
            test_probs = sigmoid_probs(test_logits, cal_report.temperature)
            all_metrics[name] = evaluator.evaluate(
                model_name=name,
                y_slip=test_ds.y_slip,
                slip_mask=test_ds.slip_mask,
                slip_prob=test_probs,
                y_next_log_iki=test_ds.y_next_log_iki,
                iki_mask=test_ds.iki_mask,
                next_log_iki_pred=test_ikis,
            )
            fitted_nn[name] = (model, cal_report)

        # Choose the strongest PyTorch model for ONNX export (comparison table retains all baselines)
        best_nn_name = max(fitted_nn.keys(), key=lambda n: _selection_score(all_metrics[n]))
        best_model, best_cal = fitted_nn[best_nn_name]

        benchmark_payload = {
            "split": {
                "train_sessions": [s.session_id for s in split.train],
                "val_sessions": [s.session_id for s in split.val],
                "test_sessions": [s.session_id for s in split.test],
                "train_samples": int(train_ds.seq_features.shape[0]),
                "val_samples": int(val_ds.seq_features.shape[0]),
                "test_samples": int(test_ds.seq_features.shape[0]),
            },
            "models": {name: m.to_dict() for name, m in all_metrics.items()},
        }

        export_result = ArtifactExporter().export(
            model=best_model,
            contract=contract,
            baseline=baseline,
            calibration=best_cal,
            benchmark_results=benchmark_payload,
            selected_model_name=best_nn_name,
            val_dataset=val_ds,
            sample_sessions=split.test + split.val,
            out_dir=out_dir,
        )

        return PipelineReport(
            selected_model=best_nn_name,
            selected_metrics=all_metrics[best_nn_name],
            all_metrics=all_metrics,
            calibration=best_cal,
            export_result=export_result,
            session_counts={
                "train": len(split.train),
                "val": len(split.val),
                "test": len(split.test),
            },
            sample_counts={
                "train": int(train_ds.seq_features.shape[0]),
                "val": int(val_ds.seq_features.shape[0]),
                "test": int(test_ds.seq_features.shape[0]),
            },
        )
