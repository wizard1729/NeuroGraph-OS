"""Tests for model forward passes."""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from backend.models.full_model import NeuroGraphOS


def make_graph(n_nodes: int = 8, n_timepoints: int = 32) -> Data:
    x = torch.randn(n_nodes, n_timepoints)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4], [1, 0, 2, 1, 3, 2, 4, 3]],
        dtype=torch.long,
    )
    edge_attr = torch.rand(edge_index.shape[1], 1)
    fc = torch.eye(n_nodes)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, fc=fc, modality="fmri")


def test_model_forward_shapes() -> None:
    model = NeuroGraphOS(input_timepoints=32)
    graph = make_graph()
    output = model(graph)
    assert output.node_embeddings.shape[-1] == 256
    assert output.graph_embedding.shape[-1] == 512
    assert output.disorder_probs.shape[-1] == 5
    assert output.cognitive_probs.shape[-1] == 5


def test_lesion_and_drug_simulators() -> None:
    model = NeuroGraphOS(input_timepoints=32)
    graph = make_graph()
    lesion = model.build_lesion_simulator().simulate(graph, roi_index=1)
    drug = model.build_drug_target_predictor().simulate(graph, roi_mask=[1, 2], mechanism="increase dopamine")
    assert lesion.roi_index == 1
    assert set(drug.perturbed_rois) == {1, 2}

