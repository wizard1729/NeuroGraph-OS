"""GNN explainability wrapper."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer, ModelConfig


@dataclass(slots=True)
class ExplanationPayload:
    """Serializable explanation output."""

    node_mask: torch.Tensor
    edge_mask: torch.Tensor


class ConnectomeExplainer:
    """Run GNNExplainer over NeuroGraph OS predictions."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.explainer = Explainer(
            model=self._wrapped_model,
            algorithm=GNNExplainer(epochs=100),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config=ModelConfig(
                mode="multiclass_classification",
                task_level="graph",
                return_type="raw",
            ),
        )

    def explain_graph(self, graph: Data, modality: str = "fmri") -> ExplanationPayload:
        """Explain a single graph prediction."""

        explanation = self.explainer(
            x=graph.x,
            edge_index=graph.edge_index,
            edge_attr=getattr(graph, "edge_attr", None),
            graph=graph,
            modality=modality,
        )
        return ExplanationPayload(
            node_mask=explanation.node_mask.detach().cpu(),
            edge_mask=explanation.edge_mask.detach().cpu(),
        )

    def _wrapped_model(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        graph: Data | None = None,
        modality: str = "fmri",
    ) -> torch.Tensor:
        graph = graph.clone() if graph is not None else Data()
        graph.x = x
        graph.edge_index = edge_index
        graph.edge_attr = edge_attr
        output = self.model(graph, modality=modality)
        return output.disorder_logits.unsqueeze(0) if output.disorder_logits.dim() == 1 else output.disorder_logits

