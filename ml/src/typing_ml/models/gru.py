"""Lightweight 1-layer GRU multitask model for fixed-window sequence encoding."""

import torch
from torch import nn

from .base import TypingRiskModel


class LightweightGRUModel(TypingRiskModel):
    """Single-layer GRU fusing final hidden state with next-key biomechanical features."""

    model_arch = "gru"

    def __init__(
        self,
        seq_channels: int,
        next_key_dim: int,
        hidden_size: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=seq_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        fusion_dim = hidden_size + next_key_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.GELU(),
        )
        self.slip_head = nn.Linear(16, 1)
        self.iki_head = nn.Linear(16, 1)

    def forward(
        self, seq_features: torch.Tensor, next_key_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # [B, C, W] -> [B, W, C]
        seq_t = seq_features.transpose(1, 2)
        _, hidden = self.gru(seq_t)
        seq_repr = hidden[-1]
        fused = self.fusion(torch.cat([seq_repr, next_key_features], dim=1))
        return self.slip_head(fused), self.iki_head(fused)
