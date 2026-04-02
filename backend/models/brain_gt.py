"""Brain Graph Transformer with Laplacian positional encodings."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1

import torch
from torch import nn
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import get_laplacian, to_dense_adj


@dataclass(slots=True)
class BrainGTOutput:
    """Structured transformer output."""

    node_embeddings: torch.Tensor
    pooled_embedding: torch.Tensor
    layer_stack: torch.Tensor
    positional_encoding: torch.Tensor


class BrainGraphTransformer(nn.Module):
    """Transformer over connectome graphs with Laplacian positional encoding.

    Parameters
    ----------
    input_dim:
        Node feature dimension.
    hidden_dim:
        Model hidden dimension.
    num_layers:
        Number of TransformerConv layers.
    heads:
        Number of attention heads.
    pe_dim:
        Number of Laplacian eigenvectors to append.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        heads: int = 8,
        pe_dim: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pe_dim = pe_dim
        self.input_linear = nn.Linear(input_dim + pe_dim, hidden_dim)
        self.layers = nn.ModuleList(
            TransformerConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // heads,
                heads=heads,
                concat=True,
                beta=True,
                edge_dim=1,
                dropout=0.1,
            )
            for _ in range(num_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        self.cross_layer_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True,
        )
        self.output_linear = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()
        self._pe_cache: dict[str, torch.Tensor] = {}

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> BrainGTOutput:
        """Apply the Brain Graph Transformer."""

        pe = self.laplacian_positional_encoding(x, edge_index, edge_attr)
        hidden = self.input_linear(torch.cat([x, pe], dim=-1))
        layer_outputs: list[torch.Tensor] = []
        edge_features = edge_attr if edge_attr is not None else torch.ones(edge_index.shape[1], 1, device=x.device)

        for layer, norm in zip(self.layers, self.norms):
            hidden = layer(hidden, edge_index, edge_attr=edge_features)
            hidden = self.activation(norm(hidden))
            layer_outputs.append(hidden)

        layer_stack = torch.stack(layer_outputs, dim=1)
        query = layer_outputs[-1].unsqueeze(1)
        attended, _ = self.cross_layer_attention(query=query, key=layer_stack, value=layer_stack)
        pooled = attended.squeeze(1)
        enriched = self.output_linear(self.activation(layer_outputs[-1] + pooled))

        return BrainGTOutput(
            node_embeddings=enriched,
            pooled_embedding=enriched.mean(dim=0),
            layer_stack=layer_stack,
            positional_encoding=pe,
        )

    def laplacian_positional_encoding(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute and cache graph Laplacian positional encodings."""

        cache_key = self._cache_key(edge_index, edge_attr, x.device)
        if cache_key in self._pe_cache:
            return self._pe_cache[cache_key].to(x.device)

        weights = edge_attr.squeeze(-1) if edge_attr is not None and edge_attr.dim() > 1 else edge_attr
        lap_index, lap_weight = get_laplacian(edge_index, weights, normalization="sym", num_nodes=x.shape[0])
        laplacian = to_dense_adj(lap_index, edge_attr=lap_weight, max_num_nodes=x.shape[0]).squeeze(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(laplacian)
        order = torch.argsort(eigenvalues)
        eigenvectors = eigenvectors[:, order]
        usable = eigenvectors[:, 1 : self.pe_dim + 1]
        if usable.shape[1] < self.pe_dim:
            usable = torch.nn.functional.pad(usable, (0, self.pe_dim - usable.shape[1]))
        self._pe_cache[cache_key] = usable.detach().cpu()
        return usable

    @staticmethod
    def _cache_key(edge_index: torch.Tensor, edge_attr: torch.Tensor | None, device: torch.device) -> str:
        payload = [edge_index.detach().cpu().numpy().tobytes()]
        if edge_attr is not None:
            payload.append(edge_attr.detach().cpu().numpy().tobytes())
        payload.append(str(device).encode("utf-8"))
        return sha1(b"".join(payload)).hexdigest()
