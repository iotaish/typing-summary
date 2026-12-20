"""Base class for multitask typing risk and next-IKI PyTorch models."""

import torch
from torch import nn


class TypingRiskModel(nn.Module):
    """Shared interface returning `(slip_logit, next_log_iki_pred)` each shaped `[B, 1]`."""

    model_arch: str = "base"

    def forward(
        self, seq_features: torch.Tensor, next_key_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError
