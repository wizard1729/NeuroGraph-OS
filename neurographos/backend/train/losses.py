"""Loss functions for NeuroGraph OS."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(slots=True)
class MultiTaskLossOutput:
    """Structured loss output."""

    total: Tensor
    disorder: Tensor
    cognitive: Tensor
    reconstruction: Tensor


class MultiTaskLoss(nn.Module):
    """Weighted multi-task objective."""

    def __init__(self, lambda_disorder: float = 1.0, lambda_cognitive: float = 1.0, lambda_reconstruction: float = 0.3) -> None:
        super().__init__()
        self.lambda_disorder = lambda_disorder
        self.lambda_cognitive = lambda_cognitive
        self.lambda_reconstruction = lambda_reconstruction
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()

    def forward(
        self,
        disorder_logits: Tensor,
        cognitive_logits: Tensor,
        reconstruction: Tensor,
        disorder_targets: Tensor,
        cognitive_targets: Tensor,
        reconstruction_targets: Tensor,
    ) -> MultiTaskLossOutput:
        """Compute weighted loss terms."""

        disorder_loss = self.ce(disorder_logits, disorder_targets)
        cognitive_loss = self.ce(cognitive_logits, cognitive_targets)
        reconstruction_loss = self.mse(reconstruction, reconstruction_targets)
        total = (
            self.lambda_disorder * disorder_loss
            + self.lambda_cognitive * cognitive_loss
            + self.lambda_reconstruction * reconstruction_loss
        )
        return MultiTaskLossOutput(total=total, disorder=disorder_loss, cognitive=cognitive_loss, reconstruction=reconstruction_loss)
