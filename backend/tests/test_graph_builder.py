"""Tests for graph building utilities."""

from __future__ import annotations

import numpy as np

from backend.data.graph_builder import GraphBuilder


def test_static_graph_builder_shapes() -> None:
    builder = GraphBuilder(topk_percent=0.5)
    roi_time_series = np.random.randn(40, 10).astype(np.float32)
    connectivity = np.corrcoef(roi_time_series.T)
    graph = builder.build_fmri_graph(roi_time_series, connectivity, subject_id="sub-001")
    assert graph.x.shape == (10, 40)
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_attr.shape[1] == 1
    assert graph.subject_id == "sub-001"


def test_dynamic_graph_builder_returns_batch() -> None:
    builder = GraphBuilder(topk_percent=0.5)
    roi_time_series = np.random.randn(40, 10).astype(np.float32)
    dynamic_fc = np.stack([np.eye(10, dtype=np.float32), np.ones((10, 10), dtype=np.float32)], axis=0)
    batch = builder.build_fmri_graph(
        roi_time_series,
        np.eye(10, dtype=np.float32),
        dynamic_connectivity=dynamic_fc,
        mode="dynamic",
    )
    assert batch.num_graphs == 2

