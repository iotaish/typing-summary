"""Causal dilated 1D-CNN (TCN) multitask model with strict left-only padding."""

import torch
import torch.nn.functional as F
from torch import nn

from .base import TypingRiskModel


class _CausalConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x, (self.left_pad, 0))
        out = self.drop(self.act(self.conv(padded)))
        return out + self.residual(x)


class CausalTCNModel(TypingRiskModel):
    """Compact causal TCN fusing sequence encoding with next-key biomechanical features."""

    model_arch = "tcn"

    def __init__(
        self,
        seq_channels: int,
        next_key_dim: int,
        hidden_channels: int = 24,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_ch = seq_channels
        for dilation in dilations:
            blocks.append(
                _CausalConvBlock(
                    in_channels=in_ch,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_ch = hidden_channels
        self.encoder = nn.Sequential(*blocks)

        fusion_dim = hidden_channels + next_key_dim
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
        encoded = self.encoder(seq_features)
        seq_repr = encoded[:, :, -1]
        fused = self.fusion(torch.cat([seq_repr, next_key_features], dim=1))
        return self.slip_head(fused), self.iki_head(fused)
