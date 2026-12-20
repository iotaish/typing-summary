"""Deterministic PyTorch multitask trainer with early stopping and checkpoint restoration."""

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .features import ExtractedDataset
from .models import TypingRiskModel


@dataclass
class TrainConfig:
    epochs: int = 25
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    iki_loss_weight: float = 0.25
    seed: int = 42
    patience: int = 6


@dataclass
class TrainHistory:
    best_epoch: int
    best_val_loss: float
    train_losses: list[float]
    val_losses: list[float]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_pos_weight(train: ExtractedDataset) -> float:
    ys = train.y_slip[train.slip_mask]
    if ys.size == 0:
        return 1.0
    pos = float(np.sum(ys > 0.5))
    neg = float(ys.size - pos)
    if pos <= 0.0:
        return 1.0
    return max(1.0, min(20.0, neg / pos))


def _make_loader(
    dataset: ExtractedDataset, batch_size: int, shuffle: bool
) -> DataLoader[tuple[torch.Tensor, ...]]:
    tensors = TensorDataset(
        torch.from_numpy(dataset.seq_features),
        torch.from_numpy(dataset.next_key_features),
        torch.from_numpy(dataset.y_slip),
        torch.from_numpy(dataset.slip_mask.astype(np.float32)),
        torch.from_numpy(dataset.y_next_log_iki),
        torch.from_numpy(dataset.iki_mask.astype(np.float32)),
    )
    return DataLoader(tensors, batch_size=batch_size, shuffle=shuffle)


def predict_pytorch(
    model: TypingRiskModel, dataset: ExtractedDataset
) -> tuple[np.ndarray, np.ndarray]:
    """Runs CPU eval inference returning `(slip_logits, next_log_iki_pred)` as 1D float32 arrays."""
    model.eval()
    if dataset.seq_features.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    with torch.no_grad():
        seq_t = torch.from_numpy(dataset.seq_features)
        next_t = torch.from_numpy(dataset.next_key_features)
        slip_logit, iki_pred = model(seq_t, next_t)
    return (
        slip_logit.squeeze(-1).cpu().numpy().astype(np.float32),
        iki_pred.squeeze(-1).cpu().numpy().astype(np.float32),
    )


class PyTorchTrainer:
    """Trains multitask slip-logit + next-log-IKI models with masked losses."""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config

    def _compute_loss(
        self,
        slip_logit: torch.Tensor,
        iki_pred: torch.Tensor,
        y_slip: torch.Tensor,
        slip_mask: torch.Tensor,
        y_iki: torch.Tensor,
        iki_mask: torch.Tensor,
        bce_loss: nn.BCEWithLogitsLoss,
        iki_loss: nn.SmoothL1Loss,
    ) -> torch.Tensor:
        s_logit = slip_logit.squeeze(-1)
        i_pred = iki_pred.squeeze(-1)

        slip_denom = torch.clamp(slip_mask.sum(), min=1.0)
        masked_slip = (bce_loss(s_logit, y_slip) * slip_mask).sum() / slip_denom

        iki_denom = torch.clamp(iki_mask.sum(), min=1.0)
        masked_iki = (iki_loss(i_pred, y_iki) * iki_mask).sum() / iki_denom

        return masked_slip + self.config.iki_loss_weight * masked_iki

    def fit(
        self,
        model: TypingRiskModel,
        train: ExtractedDataset,
        val: ExtractedDataset,
    ) -> TrainHistory:
        seed_everything(self.config.seed)
        pos_weight = torch.tensor([_compute_pos_weight(train)], dtype=torch.float32)
        bce_loss = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
        iki_loss = nn.SmoothL1Loss(reduction="none")
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay
        )

        train_loader = _make_loader(train, self.config.batch_size, shuffle=True)
        val_loader = _make_loader(val, self.config.batch_size, shuffle=False)

        best_val_loss = float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())
        train_losses: list[float] = []
        val_losses: list[float] = []
        stale_epochs = 0

        for epoch in range(1, self.config.epochs + 1):
            model.train()
            tr_total = 0.0
            tr_steps = 0
            for seq_b, next_b, ys_b, sm_b, yi_b, im_b in train_loader:
                optimizer.zero_grad()
                slip_logit, iki_pred = model(seq_b, next_b)
                loss = self._compute_loss(
                    slip_logit, iki_pred, ys_b, sm_b, yi_b, im_b, bce_loss, iki_loss
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                tr_total += float(loss.item())
                tr_steps += 1
            train_losses.append(tr_total / max(tr_steps, 1))

            model.eval()
            va_total = 0.0
            va_steps = 0
            with torch.no_grad():
                for seq_b, next_b, ys_b, sm_b, yi_b, im_b in val_loader:
                    slip_logit, iki_pred = model(seq_b, next_b)
                    loss = self._compute_loss(
                        slip_logit, iki_pred, ys_b, sm_b, yi_b, im_b, bce_loss, iki_loss
                    )
                    va_total += float(loss.item())
                    va_steps += 1
            val_loss = va_total / max(va_steps, 1)
            val_losses.append(val_loss)

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.config.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        return TrainHistory(
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            train_losses=train_losses,
            val_losses=val_losses,
        )
