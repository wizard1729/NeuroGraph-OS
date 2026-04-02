"""Explainability utilities for trained graph models."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig


@dataclass(slots=True)
class ExplanationResult:
    """Serializable explanation output."""

    node_mask: list[list[float]]
    edge_mask: list[float]
    target: str


class ConnectomeExplainer:
    """Wrapper around PyG GNNExplainer."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=100),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config=ModelConfig(mode="multiclass_classification", task_level="graph", return_type="probs"),
        )

    def explain(self, data: Data, target: str = "disorder_probs") -> ExplanationResult:
        """Generate a graph-level explanation."""

        explanation = self.explainer(
            x=data.x,
            edge_index=data.edge_index,
            edge_attr=data.edge_attr,
            adjacency=data.adjacency,
            batch=getattr(data, "batch", None),
            modality=getattr(data, "modality", "fmri"),
        )
        return ExplanationResult(
            node_mask=explanation.node_mask.detach().cpu().tolist(),
            edge_mask=explanation.edge_mask.detach().cpu().tolist(),
            target=target,
        )
