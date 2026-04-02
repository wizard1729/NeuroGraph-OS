"""Graph construction utilities for static and dynamic connectomes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch_geometric.data import Batch, Data


GraphMode = Literal["static", "dynamic"]


@dataclass(slots=True)
class GraphMetadata:
    """Metadata emitted alongside a graph batch."""

    mode: GraphMode
    threshold_percentile: float
    n_nodes: int
    n_edges: int


class GraphBuilder:
    """Convert connectivity matrices into PyG data structures."""

    def __init__(self, topk_percent: float = 0.2, include_self_loops: bool = False) -> None:
        self.topk_percent = topk_percent
        self.include_self_loops = include_self_loops

    def build_fmri_graph(
        self,
        roi_time_series: np.ndarray,
        connectivity: np.ndarray,
        dynamic_connectivity: np.ndarray | None = None,
        subject_id: str | None = None,
        mode: GraphMode = "static",
    ) -> Data | Batch:
        """Build a static or dynamic fMRI graph.

        Parameters
        ----------
        roi_time_series:
            Array of shape ``(n_timepoints, n_rois)``.
        connectivity:
            Static FC matrix.
        dynamic_connectivity:
            Optional dynamic FC tensor of shape ``(n_windows, n_rois, n_rois)``.
        subject_id:
            Optional subject identifier.
        mode:
            Either ``"static"`` or ``"dynamic"``.
        """

        node_features = torch.as_tensor(roi_time_series.T, dtype=torch.float32)
        if mode == "static" or dynamic_connectivity is None:
            edge_index, edge_attr = self._matrix_to_edges(connectivity)
            return Data(
                x=node_features,
                edge_index=edge_index,
                edge_attr=edge_attr,
                fc=torch.as_tensor(connectivity, dtype=torch.float32),
                subject_id=subject_id,
                modality="fmri",
            )

        graphs: list[Data] = []
        for window_index, matrix in enumerate(dynamic_connectivity):
            edge_index, edge_attr = self._matrix_to_edges(matrix)
            graphs.append(
                Data(
                    x=node_features,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    fc=torch.as_tensor(matrix, dtype=torch.float32),
                    subject_id=subject_id,
                    modality="fmri",
                    window_index=window_index,
                )
            )
        return Batch.from_data_list(graphs)

    def build_eeg_graph(
        self,
        time_series: np.ndarray,
        connectivity: np.ndarray,
        dynamic_connectivity: np.ndarray | None = None,
        subject_id: str | None = None,
        mode: GraphMode = "static",
    ) -> Data | Batch:
        """Build a static or dynamic EEG coherence graph."""

        node_features = torch.as_tensor(time_series.T, dtype=torch.float32)
        if mode == "static" or dynamic_connectivity is None:
            edge_index, edge_attr = self._matrix_to_edges(connectivity)
            return Data(
                x=node_features,
                edge_index=edge_index,
                edge_attr=edge_attr,
                fc=torch.as_tensor(connectivity, dtype=torch.float32),
                subject_id=subject_id,
                modality="eeg",
            )

        graphs = []
        for window_index, matrix in enumerate(dynamic_connectivity):
            edge_index, edge_attr = self._matrix_to_edges(matrix)
            graphs.append(
                Data(
                    x=node_features,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    fc=torch.as_tensor(matrix, dtype=torch.float32),
                    subject_id=subject_id,
                    modality="eeg",
                    window_index=window_index,
                )
            )
        return Batch.from_data_list(graphs)

    def metadata_from_graph(self, graph: Data | Batch, mode: GraphMode) -> GraphMetadata:
        """Return metadata for a graph or graph batch."""

        return GraphMetadata(
            mode=mode,
            threshold_percentile=self.topk_percent,
            n_nodes=int(graph.x.shape[0]) if hasattr(graph, "x") else 0,
            n_edges=int(graph.edge_index.shape[1]) if hasattr(graph, "edge_index") else 0,
        )

    def _matrix_to_edges(self, matrix: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        matrix = np.nan_to_num(matrix.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        n_nodes = matrix.shape[0]
        upper_mask = np.triu(np.ones_like(matrix, dtype=bool), k=0 if self.include_self_loops else 1)
        candidate_weights = np.abs(matrix[upper_mask])
        cutoff_index = max(int((1.0 - self.topk_percent) * candidate_weights.size), 0)
        threshold = np.partition(candidate_weights, cutoff_index)[cutoff_index] if candidate_weights.size else 0.0
        selection = upper_mask & (np.abs(matrix) >= threshold)
        row, col = np.where(selection)
        if not self.include_self_loops:
            valid = row != col
            row = row[valid]
            col = col[valid]
        if row.size == 0:
            row = np.arange(n_nodes - 1, dtype=np.int64)
            col = np.arange(1, n_nodes, dtype=np.int64)

        weights = matrix[row, col]
        undirected_row = np.concatenate([row, col])
        undirected_col = np.concatenate([col, row])
        undirected_weights = np.concatenate([weights, weights])
        edge_index = torch.as_tensor(np.stack([undirected_row, undirected_col]), dtype=torch.long)
        edge_attr = torch.as_tensor(undirected_weights[:, None], dtype=torch.float32)
        return edge_index, edge_attr

