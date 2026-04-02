"""Spatiotemporal GCN encoder for connectome sequences."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch_geometric.nn import GCNConv


@dataclass(slots=True)
class STGCNOutput:
    """Structured output from the spatiotemporal encoder."""

    node_embeddings: torch.Tensor
    temporal_features: torch.Tensor
    spatial_features: torch.Tensor


class DilatedTemporalBlock(nn.Module):
    """Manual dilated temporal convolution stack over ROI time series.

    Parameters
    ----------
    in_channels:
        Number of input temporal channels.
    out_channels:
        Number of hidden channels.
    dilation:
        Dilation factor for the 1D convolution.
    """

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        padding = dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )
        self.norm = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a dilated temporal convolution.

        Parameters
        ----------
        x:
            Tensor of shape ``(batch_nodes, channels, timepoints)``.
        """

        return self.activation(self.norm(self.conv(x)))


class SpatioTemporalGCN(nn.Module):
    """Encode ROI signals with temporal convolutions and spatial GCN layers.

    Parameters
    ----------
    input_timepoints:
        Number of input timepoints per node.
    hidden_dim:
        Shared hidden dimension for spatial and temporal pathways.
    num_gcn_layers:
        Number of spatial graph convolution layers.
    """

    def __init__(
        self,
        input_timepoints: int,
        hidden_dim: int = 256,
        num_gcn_layers: int = 3,
    ) -> None:
        super().__init__()
        self.input_timepoints = input_timepoints
        self.hidden_dim = hidden_dim
        self.temporal_blocks = nn.ModuleList(
            [
                DilatedTemporalBlock(1, 64, dilation=1),
                DilatedTemporalBlock(64, 128, dilation=2),
                DilatedTemporalBlock(128, hidden_dim, dilation=4),
            ]
        )
        self.temporal_projection = nn.Linear(input_timepoints * hidden_dim, hidden_dim)
        self.spatial_input = nn.Linear(input_timepoints, hidden_dim)
        self.spatial_layers = nn.ModuleList(
            GCNConv(hidden_dim, hidden_dim) for _ in range(num_gcn_layers)
        )
        self.spatial_norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_gcn_layers))
        self.gate_linear = nn.Linear(hidden_dim * 2, hidden_dim)
        self.output_linear = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> STGCNOutput:
        """Encode node time series.

        Parameters
        ----------
        x:
            Node feature tensor of shape ``(n_nodes, n_timepoints)`` or
            ``(batch, n_nodes, n_timepoints)``.
        edge_index:
            Edge index tensor in COO format.
        edge_attr:
            Optional scalar edge weights.

        Returns
        -------
        STGCNOutput
            Enriched node embeddings and pathway-specific activations.
        """

        if x.dim() == 3:
            batch_size, n_nodes, n_timepoints = x.shape
            flat_x = x.reshape(batch_size * n_nodes, n_timepoints)
        else:
            batch_size = 1
            n_nodes, n_timepoints = x.shape
            flat_x = x

        temporal = flat_x.unsqueeze(1)
        for block in self.temporal_blocks:
            temporal = block(temporal)
        temporal_features = self.temporal_projection(temporal.flatten(start_dim=1))

        spatial = self.spatial_input(flat_x)
        edge_weight = edge_attr.squeeze(-1) if edge_attr is not None and edge_attr.dim() > 1 else edge_attr
        for layer, norm in zip(self.spatial_layers, self.spatial_norms):
            spatial = layer(spatial, edge_index, edge_weight=edge_weight)
            spatial = self.activation(norm(spatial))

        gate = torch.sigmoid(self.gate_linear(torch.cat([spatial, temporal_features], dim=-1)))
        fused = gate * spatial + (1.0 - gate) * temporal_features
        fused = self.output_linear(self.activation(fused))

        if batch_size > 1:
            fused = fused.view(batch_size, n_nodes, self.hidden_dim)
            temporal_features = temporal_features.view(batch_size, n_nodes, self.hidden_dim)
            spatial = spatial.view(batch_size, n_nodes, self.hidden_dim)

        return STGCNOutput(
            node_embeddings=fused,
            temporal_features=temporal_features,
            spatial_features=spatial,
        )

