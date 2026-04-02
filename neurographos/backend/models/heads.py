"""Task heads and perturbation simulators."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


class DisorderClassifier(nn.Module):
    """Predict disorder probabilities."""

    def __init__(self, input_dim: int = 512, n_classes: int = 5) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes),
        )

    def forward(self, embedding: Tensor) -> Tensor:
        """Forward classifier pass."""

        return self.network(embedding)


class CognitiveDecoder(nn.Module):
    """Decode cognitive state probabilities."""

    def __init__(self, input_dim: int = 512, n_states: int = 5) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_states),
        )

    def forward(self, embedding: Tensor) -> Tensor:
        """Forward decoder pass."""

        return self.network(embedding)


@dataclass(slots=True)
class LesionSimulationResult:
    """Result of a lesion perturbation."""

    roi_index: int
    delta_fc: Tensor
    disrupted_networks: list[tuple[int, float]]
    disorder_shift: Tensor
    cognitive_shift: Tensor


@dataclass(slots=True)
class DrugSimulationResult:
    """Predicted effect of a drug perturbation."""

    roi_mask: Tensor
    cognitive_shift: Tensor
    disorder_shift: Tensor


class LesionSimulator:
    """Gradient-free lesion simulation via repeated forward passes."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @torch.no_grad()
    def simulate(self, graph: dict[str, Tensor], roi_index: int) -> LesionSimulationResult:
        """Remove one node and recompute outputs."""

        baseline = self.model(**graph)
        x = graph["x"].clone()
        adjacency = graph["adjacency"].clone()
        x[roi_index] = 0.0
        adjacency[roi_index, :] = 0.0
        adjacency[:, roi_index] = 0.0
        lesion_graph = {**graph, "x": x, "adjacency": adjacency}
        lesion_graph["edge_index"], lesion_graph["edge_attr"] = self._adjacency_to_edges(adjacency)
        lesioned = self.model(**lesion_graph)
        delta_fc = adjacency - graph["adjacency"]
        disruption_scores = delta_fc.abs().sum(dim=-1)
        ranking = torch.argsort(disruption_scores, descending=True)
        disrupted = [(int(idx), float(disruption_scores[idx])) for idx in ranking[:10]]
        return LesionSimulationResult(
            roi_index=roi_index,
            delta_fc=delta_fc,
            disrupted_networks=disrupted,
            disorder_shift=lesioned["disorder_probs"] - baseline["disorder_probs"],
            cognitive_shift=lesioned["cognitive_probs"] - baseline["cognitive_probs"],
        )

    @staticmethod
    def _adjacency_to_edges(adjacency: Tensor) -> tuple[Tensor, Tensor]:
        mask = adjacency.abs() > 0
        src, dst = torch.where(mask)
        return torch.stack([src, dst], dim=0), adjacency[src, dst].unsqueeze(-1)


class DrugTargetPredictor:
    """Feature perturbation simulator over targeted ROI masks."""

    def __init__(self, model: nn.Module, perturbation_scale: float = 0.15) -> None:
        self.model = model
        self.perturbation_scale = perturbation_scale

    @torch.no_grad()
    def simulate(self, graph: dict[str, Tensor], roi_mask: Tensor) -> DrugSimulationResult:
        """Shift ROI activity and compare predictions."""

        baseline = self.model(**graph)
        x = graph["x"].clone()
        roi_mask = roi_mask.bool()
        x[roi_mask] = x[roi_mask] * (1.0 + self.perturbation_scale)
        shifted = self.model(**{**graph, "x": x})
        return DrugSimulationResult(
            roi_mask=roi_mask,
            cognitive_shift=shifted["cognitive_probs"] - baseline["cognitive_probs"],
            disorder_shift=shifted["disorder_probs"] - baseline["disorder_probs"],
        )
