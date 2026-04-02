"""Unified multimodal NeuroGraph OS model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch_geometric.data import Data

from backend.models.brain_gt import BrainGraphTransformer
from backend.models.heads import (
    COGNITIVE_STATES,
    DISORDER_CLASSES,
    CognitiveDecoder,
    DisorderClassifier,
    DrugTargetPredictor,
    LesionSimulator,
    ReconstructionHead,
)
from backend.models.pooling import HierarchicalPooling
from backend.models.stgcn import SpatioTemporalGCN


@dataclass(slots=True)
class NeuroGraphOutput:
    """Structured model output."""

    node_embeddings: torch.Tensor
    graph_embedding: torch.Tensor
    disorder_logits: torch.Tensor
    cognitive_logits: torch.Tensor
    reconstruction: torch.Tensor
    disorder_probs: torch.Tensor
    cognitive_probs: torch.Tensor


class NeuroGraphOS(nn.Module):
    """End-to-end connectome intelligence network for fMRI and EEG.

    Parameters
    ----------
    input_timepoints:
        Number of timepoints per node feature sequence.
    hidden_dim:
        Latent dimension used across the architecture.
    """

    def __init__(self, input_timepoints: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fmri_encoder = SpatioTemporalGCN(input_timepoints=input_timepoints, hidden_dim=hidden_dim)
        self.eeg_encoder = SpatioTemporalGCN(input_timepoints=input_timepoints, hidden_dim=hidden_dim)
        self.graph_transformer = BrainGraphTransformer(input_dim=hidden_dim, hidden_dim=hidden_dim)
        self.pooling = HierarchicalPooling(input_dim=hidden_dim)
        graph_dim = hidden_dim + 20 * 0 + hidden_dim * 2
        self.graph_projection = nn.Sequential(
            nn.Linear(hidden_dim * 4, 512),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.disorder_head = DisorderClassifier(input_dim=512, n_classes=len(DISORDER_CLASSES))
        self.cognitive_head = CognitiveDecoder(input_dim=512, n_states=len(COGNITIVE_STATES))
        self.reconstruction_head = ReconstructionHead(input_dim=512, output_dim=512)

    def forward(
        self,
        graph: Data,
        modality: str = "fmri",
        dynamic: bool = False,
    ) -> NeuroGraphOutput:
        """Run multimodal forward inference.

        Parameters
        ----------
        graph:
            PyG graph with node time-series and weighted edges.
        modality:
            Either ``"fmri"`` or ``"eeg"``.
        dynamic:
            Whether the caller is supplying a dynamic graph snapshot.
        """

        encoder = self.fmri_encoder if modality == "fmri" else self.eeg_encoder
        st_output = encoder(graph.x, graph.edge_index, getattr(graph, "edge_attr", None))
        gt_output = self.graph_transformer(
            st_output.node_embeddings if st_output.node_embeddings.dim() == 2 else st_output.node_embeddings.squeeze(0),
            graph.edge_index,
            getattr(graph, "edge_attr", None),
        )
        pooling_output = self.pooling(gt_output.node_embeddings, graph.edge_index, getattr(graph, "edge_attr", None))
        graph_embedding = torch.cat(
            [
                gt_output.pooled_embedding,
                gt_output.node_embeddings.mean(dim=0),
                pooling_output.graph_embedding.reshape(-1)[: self.hidden_dim * 2],
            ],
            dim=-1,
        )
        graph_embedding = self.graph_projection(graph_embedding)
        disorder_logits = self.disorder_head(graph_embedding)
        cognitive_logits = self.cognitive_head(graph_embedding)
        reconstruction = self.reconstruction_head(graph_embedding)
        return NeuroGraphOutput(
            node_embeddings=gt_output.node_embeddings,
            graph_embedding=graph_embedding,
            disorder_logits=disorder_logits,
            cognitive_logits=cognitive_logits,
            reconstruction=reconstruction,
            disorder_probs=torch.softmax(disorder_logits, dim=-1),
            cognitive_probs=torch.softmax(cognitive_logits, dim=-1),
        )

    @torch.no_grad()
    def inference_dict(self, graph: Data, modality: str = "fmri") -> dict[str, torch.Tensor]:
        """Run inference and emit a dictionary suited for downstream simulators."""

        output = self.forward(graph, modality=modality)
        return {
            "graph_embedding": output.graph_embedding,
            "disorder_logits": output.disorder_logits,
            "cognitive_logits": output.cognitive_logits,
            "disorder_probs": output.disorder_probs,
            "cognitive_probs": output.cognitive_probs,
            "reconstruction": output.reconstruction,
        }

    def build_lesion_simulator(self, modality: str = "fmri") -> LesionSimulator:
        """Return a configured lesion simulator."""

        return LesionSimulator(lambda graph: self.inference_dict(graph, modality=modality))

    def build_drug_target_predictor(self, modality: str = "fmri") -> DrugTargetPredictor:
        """Return a configured drug perturbation simulator."""

        return DrugTargetPredictor(lambda graph: self.inference_dict(graph, modality=modality))

