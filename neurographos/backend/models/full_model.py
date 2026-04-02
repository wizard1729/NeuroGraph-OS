"""Full NeuroGraph OS multi-modal connectome model."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_mean_pool

from .brain_gt import BrainGraphTransformer
from .heads import CognitiveDecoder, DisorderClassifier, DrugTargetPredictor, LesionSimulator
from .pooling import HierarchicalGraphPooling
from .stgcn import SpatioTemporalGCN


class NeuroGraphOS(nn.Module):
    """End-to-end model for connectome classification and simulation."""

    def __init__(self, fmri_timepoints: int = 30, eeg_timepoints: int = 256, hidden_dim: int = 256, n_disorders: int = 5, n_cognitive_states: int = 5) -> None:
        super().__init__()
        self.fmri_encoder = SpatioTemporalGCN(n_timepoints=fmri_timepoints, hidden_channels=hidden_dim)
        self.eeg_encoder = SpatioTemporalGCN(n_timepoints=eeg_timepoints, hidden_channels=hidden_dim)
        self.transformer = BrainGraphTransformer(input_dim=hidden_dim, hidden_dim=hidden_dim)
        self.pooler = HierarchicalGraphPooling(hidden_dim=hidden_dim)
        head_dim = hidden_dim * 3
        self.disorder_head = DisorderClassifier(head_dim, n_disorders)
        self.cognitive_head = CognitiveDecoder(head_dim, n_cognitive_states)
        self.reconstruction_head = nn.Sequential(nn.Linear(head_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.lesion_simulator = LesionSimulator(self)
        self.drug_predictor = DrugTargetPredictor(self)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        adjacency: Tensor,
        batch: Tensor | None = None,
        modality: str = "fmri",
        is_dynamic: bool = False,
    ) -> dict[str, Tensor]:
        """Forward pass for either fMRI or EEG graphs."""

        del is_dynamic
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        encoder = self.fmri_encoder if modality == "fmri" else self.eeg_encoder
        stgcn_out = encoder(x, edge_index, batch=batch)
        node_embeddings = stgcn_out.node_embeddings.squeeze(0)
        transformer_out = self.transformer(node_embeddings, edge_index, edge_attr, adjacency)
        pooled = self.pooler(transformer_out.node_embeddings, edge_index, batch)
        node_summary = global_mean_pool(transformer_out.node_embeddings, batch)
        graph_embedding = torch.cat([node_summary, pooled.graph_embedding], dim=-1)
        disorder_logits = self.disorder_head(graph_embedding)
        cognitive_logits = self.cognitive_head(graph_embedding)
        return {
            "graph_embedding": graph_embedding,
            "node_embeddings": transformer_out.node_embeddings,
            "disorder_logits": disorder_logits,
            "cognitive_logits": cognitive_logits,
            "disorder_probs": torch.softmax(disorder_logits, dim=-1),
            "cognitive_probs": torch.softmax(cognitive_logits, dim=-1),
            "reconstruction": self.reconstruction_head(graph_embedding),
            "pooling_aux_loss": pooled.auxiliary_losses.unsqueeze(0),
        }

    def predict_from_data(self, data: Data | Batch) -> dict[str, Any]:
        """Convenience wrapper for PyG graph data."""

        outputs = self(
            x=data.x,
            edge_index=data.edge_index,
            edge_attr=data.edge_attr,
            adjacency=data.adjacency,
            batch=getattr(data, "batch", None),
            modality=getattr(data, "modality", "fmri"),
        )
        return {key: value.detach().cpu() if torch.is_tensor(value) else value for key, value in outputs.items()}
