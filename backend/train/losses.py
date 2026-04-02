"""Loss functions for multitask connectome training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(slots=True)
class LossBreakdown:
    """Per-task loss components."""

    total: torch.Tensor
    disorder: torch.Tensor
    cognitive: torch.Tensor
    reconstruction: torch.Tensor


class MultiTaskLoss(nn.Module):
    """Weighted multitask objective."""

    def __init__(
        self,
        lambda_disorder: float = 1.0,
        lambda_cognitive: float = 1.0,
        lambda_reconstruction: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_disorder = lambda_disorder
        self.lambda_cognitive = lambda_cognitive
        self.lambda_reconstruction = lambda_reconstruction
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()

    def forward(
        self,
        disorder_logits: torch.Tensor,
        cognitive_logits: torch.Tensor,
        reconstruction: torch.Tensor,
        disorder_target: torch.Tensor,
        cognitive_target: torch.Tensor,
        reconstruction_target: torch.Tensor,
    ) -> LossBreakdown:
        """Compute multitask loss terms."""

        disorder = self.ce(disorder_logits.unsqueeze(0) if disorder_logits.dim() == 1 else disorder_logits, disorder_target)
        cognitive = self.ce(cognitive_logits.unsqueeze(0) if cognitive_logits.dim() == 1 else cognitive_logits, cognitive_target)
        reconstruction_loss = self.mse(reconstruction, reconstruction_target)
        total = (
            self.lambda_disorder * disorder
            + self.lambda_cognitive * cognitive
            + self.lambda_reconstruction * reconstruction_loss
        )
        return LossBreakdown(total=total, disorder=disorder, cognitive=cognitive, reconstruction=reconstruction_loss)

