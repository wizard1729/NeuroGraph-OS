"""Graph builders for static and dynamic connectomes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch_geometric.data import Data

ConnectivityMode = Literal["static", "dynamic"]


@dataclass(slots=True)
class DynamicConnectivityResult:
    """Stores dynamic FC windows and connectivity matrices."""

    windows: np.ndarray
    fc_matrices: np.ndarray


class GraphBuilder:
    """Convert ROI time series or EEG coherence to PyG graphs."""

    def __init__(self, edge_percentile: float = 0.8) -> None:
        self.edge_percentile = edge_percentile

    def build_fmri_graph(
        self,
        timeseries: np.ndarray,
        subject_id: str,
        mode: ConnectivityMode = "static",
        window_size: int = 30,
        step_size: int = 1,
    ) -> Data | list[Data]:
        """Build graph(s) from ROI time series."""

        if mode == "dynamic":
            dynamic = self.compute_dynamic_fc(timeseries, window_size, step_size)
            return [
                self._fc_to_data(window, fc_matrix, subject_id=f"{subject_id}_w{idx}", modality="fmri", window_index=idx)
                for idx, (window, fc_matrix) in enumerate(zip(dynamic.windows, dynamic.fc_matrices, strict=True))
            ]
        fc_matrix = self.compute_static_fc(timeseries)
        return self._fc_to_data(timeseries, fc_matrix, subject_id=subject_id, modality="fmri")

    def build_eeg_graph(self, signals: np.ndarray, coherence_matrix: np.ndarray, subject_id: str) -> Data:
        """Build a graph from EEG channel signals and coherence."""

        return self._fc_to_data(signals.T, coherence_matrix, subject_id=subject_id, modality="eeg")

    def compute_static_fc(self, timeseries: np.ndarray) -> np.ndarray:
        """Compute Pearson ROI connectivity."""

        fc = np.corrcoef(timeseries.T)
        fc = np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(fc, 1.0)
        return fc.astype(np.float32)

    def compute_dynamic_fc(self, timeseries: np.ndarray, window_size: int = 30, step_size: int = 1) -> DynamicConnectivityResult:
        """Compute sliding-window dynamic connectivity."""

        if timeseries.shape[0] < window_size:
            raise ValueError("Time series length must be at least as large as window_size.")
        windows: list[np.ndarray] = []
        matrices: list[np.ndarray] = []
        for start in range(0, timeseries.shape[0] - window_size + 1, step_size):
            window = timeseries[start : start + window_size]
            windows.append(window)
            matrices.append(self.compute_static_fc(window))
        return DynamicConnectivityResult(
            windows=np.stack(windows, axis=0).astype(np.float32),
            fc_matrices=np.stack(matrices, axis=0).astype(np.float32),
        )

    def _fc_to_data(
        self,
        node_features: np.ndarray,
        connectivity: np.ndarray,
        subject_id: str,
        modality: str,
        window_index: int | None = None,
    ) -> Data:
        edge_index, edge_attr = self._threshold_connectivity(connectivity)
        x = torch.as_tensor(node_features.T, dtype=torch.float32)
        adjacency = torch.as_tensor(connectivity, dtype=torch.float32)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, adjacency=adjacency, subject_id=subject_id, modality=modality)
        if window_index is not None:
            data.window_index = window_index
        data.num_nodes = x.shape[0]
        return data

    def _threshold_connectivity(self, connectivity: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        weights = np.abs(connectivity.copy())
        np.fill_diagonal(weights, 0.0)
        threshold = np.quantile(weights[weights > 0], self.edge_percentile) if np.any(weights > 0) else 0.0
        mask = weights >= threshold
        edge_sources, edge_targets = np.where(mask)
        edge_index = torch.as_tensor(np.vstack([edge_sources, edge_targets]), dtype=torch.long)
        edge_attr = torch.as_tensor(connectivity[edge_sources, edge_targets], dtype=torch.float32).unsqueeze(-1)
        return edge_index, edge_attr

    @staticmethod
    def serialize_graph(data: Data) -> dict[str, Any]:
        """Serialize a graph into API-safe JSON."""

        return {
            "subject_id": getattr(data, "subject_id", "unknown"),
            "modality": getattr(data, "modality", "unknown"),
            "num_nodes": int(data.num_nodes),
            "x": data.x.detach().cpu().tolist(),
            "edge_index": data.edge_index.detach().cpu().tolist(),
            "edge_attr": data.edge_attr.detach().cpu().squeeze(-1).tolist(),
            "adjacency": data.adjacency.detach().cpu().tolist(),
            "window_index": getattr(data, "window_index", None),
        }
