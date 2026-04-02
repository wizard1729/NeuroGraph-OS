"""Task heads and perturbation simulators for NeuroGraph OS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data


DISORDER_CLASSES = ["healthy", "ASD", "MDD", "Alzheimer's", "Schizophrenia"]
COGNITIVE_STATES = ["rest", "working_memory", "social_cognition", "language", "motor"]


class DisorderClassifier(nn.Module):
    """Predict disorder labels from graph-level embeddings."""

    def __init__(self, input_dim: int = 512, n_classes: int = 5) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CognitiveDecoder(nn.Module):
    """Predict cognitive state labels from graph-level embeddings."""

    def __init__(self, input_dim: int = 512, n_states: int = 5) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, n_states),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ReconstructionHead(nn.Module):
    """Project graph embeddings back into latent graph statistics."""

    def __init__(self, input_dim: int = 512, output_dim: int = 512) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@dataclass(slots=True)
class LesionSimulationResult:
    """Result from a lesion perturbation experiment."""

    roi_index: int
    delta_fc: np.ndarray
    disrupted_networks: list[dict[str, float]]
    disorder_shift: dict[str, float]
    cognitive_shift: dict[str, float]


class LesionSimulator:
    """Run gradient-free node ablation experiments on a trained model."""

    def __init__(self, inference_fn: Callable[[Data], dict[str, torch.Tensor]], top_k: int = 10) -> None:
        self.inference_fn = inference_fn
        self.top_k = top_k

    @torch.no_grad()
    def simulate(self, graph: Data, roi_index: int) -> LesionSimulationResult:
        """Remove a node and compare inference outputs before and after ablation."""

        original = self.inference_fn(graph)
        lesioned = graph.clone()
        lesioned.x = lesioned.x.clone()
        lesioned.x[roi_index] = 0.0
        if hasattr(lesioned, "fc"):
            lesioned.fc = lesioned.fc.clone()
            lesioned.fc[roi_index, :] = 0.0
            lesioned.fc[:, roi_index] = 0.0
        after = self.inference_fn(lesioned)

        delta_fc = (lesioned.fc - graph.fc).detach().cpu().numpy() if hasattr(graph, "fc") else np.zeros((graph.x.shape[0], graph.x.shape[0]))
        impact = np.abs(delta_fc).sum(axis=1)
        ranked_indices = np.argsort(impact)[::-1][: self.top_k]
        disrupted = [
            {"roi_index": float(index), "impact_score": float(impact[index])}
            for index in ranked_indices
        ]
        return LesionSimulationResult(
            roi_index=roi_index,
            delta_fc=delta_fc,
            disrupted_networks=disrupted,
            disorder_shift=self._delta_dict(original["disorder_probs"], after["disorder_probs"], DISORDER_CLASSES),
            cognitive_shift=self._delta_dict(original["cognitive_probs"], after["cognitive_probs"], COGNITIVE_STATES),
        )

    @staticmethod
    def _delta_dict(before: torch.Tensor, after: torch.Tensor, labels: list[str]) -> dict[str, float]:
        delta = (after - before).detach().cpu().numpy().reshape(-1)
        return {label: float(value) for label, value in zip(labels, delta)}


@dataclass(slots=True)
class DrugSimulationResult:
    """Result from pharmacological ROI perturbation."""

    cognitive_state_shift: dict[str, float]
    disorder_score_change: dict[str, float]
    perturbed_rois: list[int]


class DrugTargetPredictor:
    """Simulate pharmacological perturbations as masked feature shifts."""

    def __init__(self, inference_fn: Callable[[Data], dict[str, torch.Tensor]], perturbation_scale: float = 0.2) -> None:
        self.inference_fn = inference_fn
        self.perturbation_scale = perturbation_scale

    @torch.no_grad()
    def simulate(self, graph: Data, roi_mask: list[int], mechanism: str) -> DrugSimulationResult:
        """Perturb ROI features according to a mechanistic mask."""

        original = self.inference_fn(graph)
        perturbed = graph.clone()
        perturbed.x = perturbed.x.clone()
        direction = -1.0 if "decrease" in mechanism.lower() else 1.0
        perturbed.x[roi_mask] = perturbed.x[roi_mask] * (1.0 + direction * self.perturbation_scale)
        after = self.inference_fn(perturbed)
        return DrugSimulationResult(
            cognitive_state_shift=LesionSimulator._delta_dict(original["cognitive_probs"], after["cognitive_probs"], COGNITIVE_STATES),
            disorder_score_change=LesionSimulator._delta_dict(original["disorder_probs"], after["disorder_probs"], DISORDER_CLASSES),
            perturbed_rois=roi_mask,
        )

