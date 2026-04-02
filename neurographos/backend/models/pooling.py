"""Hierarchical graph pooling for ROI coarsening."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.nn.dense import dense_mincut_pool
from torch_geometric.utils import to_dense_adj, to_dense_batch


@dataclass(slots=True)
class PoolingOutput:
    """Outputs from hierarchical pooling."""

    graph_embedding: Tensor
    pooled_assignments: list[Tensor]
    auxiliary_losses: Tensor


class HierarchicalGraphPooling(nn.Module):
    """Dense MinCut pooling over successive graph resolutions."""

    def __init__(self, hidden_dim: int = 256, cluster_sizes: tuple[int, int] = (20, 5)) -> None:
        super().__init__()
        self.assignment_mlps = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, clusters))
                for clusters in cluster_sizes
            ]
        )

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor) -> PoolingOutput:
        """Pool node embeddings across multiple levels."""

        dense_x, mask = to_dense_batch(x, batch)
        dense_adj = to_dense_adj(edge_index, batch=batch)
        pooled_embeddings: list[Tensor] = []
        assignments: list[Tensor] = []
        total_aux_loss = x.new_tensor(0.0)
        current_x = dense_x
        current_adj = dense_adj
        current_mask = mask
        for assign_net in self.assignment_mlps:
            s = assign_net(current_x)
            current_x, current_adj, mincut_loss, ortho_loss = dense_mincut_pool(current_x, current_adj, s, current_mask)
            pooled_embeddings.append(current_x.mean(dim=1))
            assignments.append(s)
            total_aux_loss = total_aux_loss + mincut_loss + ortho_loss
            current_mask = torch.ones(current_x.shape[:2], dtype=torch.bool, device=current_x.device)
        return PoolingOutput(
            graph_embedding=torch.cat(pooled_embeddings, dim=-1),
            pooled_assignments=assignments,
            auxiliary_losses=total_aux_loss,
        )
