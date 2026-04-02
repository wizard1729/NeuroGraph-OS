"""Graph data augmentation utilities."""

from __future__ import annotations

import torch
from torch_geometric.data import Data


def graph_dropout(data: Data, node_keep_prob: float = 0.9) -> Data:
    """Apply node dropout while preserving graph structure metadata."""

    keep_mask = torch.rand(data.num_nodes, device=data.x.device) < node_keep_prob
    if keep_mask.sum() == 0:
        keep_mask[0] = True
    idx = torch.where(keep_mask)[0]
    mapping = -torch.ones(data.num_nodes, dtype=torch.long, device=data.x.device)
    mapping[idx] = torch.arange(idx.numel(), device=data.x.device)
    edge_mask = keep_mask[data.edge_index[0]] & keep_mask[data.edge_index[1]]
    augmented = Data(
        x=data.x[idx],
        edge_index=mapping[data.edge_index[:, edge_mask]],
        edge_attr=data.edge_attr[edge_mask],
        adjacency=data.adjacency[idx][:, idx],
        subject_id=getattr(data, "subject_id", "unknown"),
        modality=getattr(data, "modality", "unknown"),
    )
    augmented.num_nodes = augmented.x.shape[0]
    return augmented


def edge_masking(data: Data, edge_keep_prob: float = 0.9) -> Data:
    """Randomly mask edges in a graph."""

    keep_mask = torch.rand(data.edge_index.shape[1], device=data.edge_index.device) < edge_keep_prob
    if keep_mask.sum() == 0:
        keep_mask[0] = True
    augmented = Data(
        x=data.x,
        edge_index=data.edge_index[:, keep_mask],
        edge_attr=data.edge_attr[keep_mask],
        adjacency=data.adjacency,
        subject_id=getattr(data, "subject_id", "unknown"),
        modality=getattr(data, "modality", "unknown"),
    )
    augmented.num_nodes = data.num_nodes
    return augmented
