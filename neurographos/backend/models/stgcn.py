"""Spatio-temporal graph convolution network for connectomics."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv


@dataclass(slots=True)
class STGCNOutput:
    """Structured ST-GCN outputs."""

    node_embeddings: Tensor
    temporal_features: Tensor
    spatial_features: Tensor


class DilatedTemporalBlock(nn.Module):
    """Manual dilated temporal convolutions across ROI time series."""

    def __init__(self, in_channels: int, hidden_channels: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=3,
            dilation=dilation,
            padding=dilation,
        )
        self.norm = nn.BatchNorm1d(hidden_channels)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        """Apply a dilated temporal convolution."""

        return self.act(self.norm(self.conv(x)))


class SpatioTemporalGCN(nn.Module):
    """Temporal convolution stack followed by spatial GCN fusion."""

    def __init__(self, n_timepoints: int, hidden_channels: int = 256, num_layers: int = 3) -> None:
        super().__init__()
        self.temporal_blocks = nn.ModuleList(
            [
                DilatedTemporalBlock(1 if idx == 0 else hidden_channels, hidden_channels, dilation)
                for idx, dilation in enumerate([1, 2, 4])
            ]
        )
        self.temporal_projection = nn.Linear(hidden_channels, hidden_channels)
        self.spatial_layers = nn.ModuleList(
            [GCNConv(hidden_channels if layer_idx > 0 else n_timepoints, hidden_channels) for layer_idx in range(num_layers)]
        )
        self.spatial_norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(num_layers)])
        self.fusion_gate = nn.Linear(hidden_channels * 2, hidden_channels)
        self.output_norm = nn.LayerNorm(hidden_channels)

    def forward(self, x: Tensor, edge_index: Tensor, batch: Tensor | None = None) -> STGCNOutput:
        """Encode node time series into graph-aware embeddings."""

        del batch
        if x.dim() == 2:
            x = x.unsqueeze(0)
        batch_size, n_rois, n_timepoints = x.shape
        temporal = x.reshape(batch_size * n_rois, 1, n_timepoints)
        for block in self.temporal_blocks:
            temporal = block(temporal)
        temporal = self.temporal_projection(temporal.mean(dim=-1)).reshape(batch_size, n_rois, -1)

        spatial = x.reshape(batch_size * n_rois, n_timepoints)
        for conv, norm in zip(self.spatial_layers, self.spatial_norms, strict=True):
            spatial = torch.nn.functional.gelu(norm(conv(spatial, edge_index)))
        spatial = spatial.reshape(batch_size, n_rois, -1)

        gate = torch.sigmoid(self.fusion_gate(torch.cat([spatial, temporal], dim=-1)))
        fused = gate * spatial + (1.0 - gate) * temporal
        return STGCNOutput(
            node_embeddings=self.output_norm(fused),
            temporal_features=temporal,
            spatial_features=spatial,
        )
