"""Graph augmentation operators for robust connectome learning."""

from __future__ import annotations

import torch
from torch_geometric.data import Data


def graph_dropout(data: Data, drop_prob: float = 0.1) -> Data:
    """Randomly drop edges from a graph."""

    if drop_prob <= 0.0 or data.edge_index.numel() == 0:
        return data
    keep_mask = torch.rand(data.edge_index.shape[1], device=data.edge_index.device) > drop_prob
    augmented = data.clone()
    augmented.edge_index = data.edge_index[:, keep_mask]
    if getattr(data, "edge_attr", None) is not None:
        augmented.edge_attr = data.edge_attr[keep_mask]
    return augmented


def edge_masking(data: Data, mask_prob: float = 0.1) -> Data:
    """Mask edge weights while preserving topology."""

    if getattr(data, "edge_attr", None) is None or mask_prob <= 0.0:
        return data
    augmented = data.clone()
    mask = torch.rand_like(augmented.edge_attr) > mask_prob
    augmented.edge_attr = augmented.edge_attr * mask.float()
    return augmented


def feature_jitter(data: Data, sigma: float = 0.01) -> Data:
    """Inject small Gaussian noise into node features."""

    if sigma <= 0.0:
        return data
    augmented = data.clone()
    augmented.x = augmented.x + torch.randn_like(augmented.x) * sigma
    return augmented

