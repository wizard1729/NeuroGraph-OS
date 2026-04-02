"""Hierarchical graph pooling for multi-scale connectome summarization."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch_geometric.nn import dense_mincut_pool
from torch_geometric.utils import to_dense_adj


@dataclass(slots=True)
class PoolingOutput:
    """Outputs from hierarchical pooling."""

    level_embeddings: list[torch.Tensor]
    graph_embedding: torch.Tensor
    assignments: list[torch.Tensor]


class HierarchicalPooling(nn.Module):
    """Apply MinCut pooling from ROI to mesoscale to macroscale graphs."""

    def __init__(self, input_dim: int, cluster_sizes: tuple[int, int] = (20, 5)) -> None:
        super().__init__()
        self.assignment_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, input_dim),
                    nn.GELU(),
                    nn.Linear(input_dim, cluster_sizes[0]),
                ),
                nn.Sequential(
                    nn.Linear(input_dim, input_dim),
                    nn.GELU(),
                    nn.Linear(input_dim, cluster_sizes[1]),
                ),
            ]
        )
        self.cluster_sizes = cluster_sizes

    def forward(
        self,
        node_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> PoolingOutput:
        """Pool node embeddings hierarchically."""

        if node_embeddings.dim() == 2:
            x = node_embeddings.unsqueeze(0)
        else:
            x = node_embeddings
        adjacency = to_dense_adj(
            edge_index,
            edge_attr=edge_attr.squeeze(-1) if edge_attr is not None and edge_attr.dim() > 1 else edge_attr,
        )
        if adjacency.dim() == 2:
            adjacency = adjacency.unsqueeze(0)

        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        level_embeddings = [x.mean(dim=1)]
        assignments: list[torch.Tensor] = []
        pooled_x, pooled_adj = x, adjacency

        for assigner in self.assignment_mlps:
            assignment = assigner(pooled_x)
            pooled_x, pooled_adj, _, _ = dense_mincut_pool(pooled_x, pooled_adj, assignment, mask=None if pooled_x.dim() == 3 else mask)
            level_embeddings.append(pooled_x.mean(dim=1))
            assignments.append(assignment)

        graph_embedding = torch.cat(level_embeddings, dim=-1)
        return PoolingOutput(
            level_embeddings=level_embeddings,
            graph_embedding=graph_embedding.squeeze(0),
            assignments=assignments,
        )

