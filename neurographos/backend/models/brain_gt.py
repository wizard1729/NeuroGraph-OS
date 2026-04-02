"""Brain graph transformer with Laplacian positional encodings."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5

import torch
from torch import Tensor, nn
from torch_geometric.nn import TransformerConv


@dataclass(slots=True)
class BrainGTOutput:
    """Structured BrainGT outputs."""

    node_embeddings: Tensor
    layer_embeddings: list[Tensor]
    attention_pool: Tensor


class BrainGraphTransformer(nn.Module):
    """Transformer-based connectome encoder with cached Laplacian PE."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, heads: int = 8, num_layers: int = 4, pe_dim: int = 8) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim + pe_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                TransformerConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    edge_dim=1,
                    dropout=0.1,
                    beta=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.cross_layer_attn = nn.MultiheadAttention(hidden_dim, num_heads=heads, batch_first=True)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.pe_dim = pe_dim
        self._pe_cache: dict[str, Tensor] = {}

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, adjacency: Tensor) -> BrainGTOutput:
        """Encode a connectome graph."""

        pe = self._laplacian_positional_encoding(adjacency)
        pe = pe.to(x.device)
        hidden = self.input_projection(torch.cat([x, pe], dim=-1))
        layers: list[Tensor] = []
        for conv, norm in zip(self.layers, self.layer_norms, strict=True):
            hidden = torch.nn.functional.gelu(norm(conv(hidden, edge_index, edge_attr)))
            layers.append(hidden)
        stacked = torch.stack(layers, dim=1)
        pooled, _ = self.cross_layer_attn(
            stacked[:, -1:, :],
            stacked.reshape(stacked.shape[0], -1, stacked.shape[-1]),
            stacked.reshape(stacked.shape[0], -1, stacked.shape[-1]),
        )
        pooled = pooled.squeeze(1)
        return BrainGTOutput(
            node_embeddings=self.output_norm(layers[-1] + pooled),
            layer_embeddings=layers,
            attention_pool=pooled,
        )

    def _laplacian_positional_encoding(self, adjacency: Tensor) -> Tensor:
        cache_key = md5(adjacency.detach().cpu().numpy().tobytes(), usedforsecurity=False).hexdigest()
        if cache_key in self._pe_cache:
            return self._pe_cache[cache_key]
        adjacency = adjacency.float()
        degree = adjacency.sum(dim=-1)
        inv_sqrt_degree = torch.pow(degree.clamp_min(1e-6), -0.5)
        d_inv = torch.diag(inv_sqrt_degree)
        laplacian = torch.eye(adjacency.shape[0], device=adjacency.device) - d_inv @ adjacency @ d_inv
        _, eigvecs = torch.linalg.eigh(laplacian)
        pe = eigvecs[:, 1 : self.pe_dim + 1]
        if pe.shape[1] < self.pe_dim:
            pad = torch.zeros(pe.shape[0], self.pe_dim - pe.shape[1], device=pe.device)
            pe = torch.cat([pe, pad], dim=-1)
        self._pe_cache[cache_key] = pe.detach().cpu()
        return pe
