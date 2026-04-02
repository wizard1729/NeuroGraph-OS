"""EEG ingestion utilities for coherence-based graph generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
from scipy.signal import coherence


@dataclass(slots=True)
class EEGSubject:
    """Container describing an EEG-derived connectivity graph."""

    subject_id: str
    channel_names: list[str]
    sampling_rate: float
    time_series: np.ndarray
    coherence_matrix: np.ndarray
    dynamic_connectivity: np.ndarray


class EEGLoader:
    """Load EDF files and compute coherence graphs from EEG signals."""

    def __init__(
        self,
        fmin: float = 1.0,
        fmax: float = 40.0,
        dynamic_window_seconds: float = 3.0,
        dynamic_step_seconds: float = 0.5,
    ) -> None:
        self.fmin = fmin
        self.fmax = fmax
        self.dynamic_window_seconds = dynamic_window_seconds
        self.dynamic_step_seconds = dynamic_step_seconds

    def load_subject(self, edf_path: str | Path, subject_id: str | None = None) -> EEGSubject:
        """Load an EDF recording and compute static and dynamic coherence."""

        edf_path = Path(edf_path)
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
        raw.filter(self.fmin, self.fmax, verbose="ERROR")
        time_series = raw.get_data().T.astype(np.float32)
        sfreq = float(raw.info["sfreq"])
        coherence_matrix = self._coherence_matrix(time_series, sfreq)
        dynamic_connectivity = self._dynamic_coherence(time_series, sfreq)
        return EEGSubject(
            subject_id=subject_id or edf_path.stem,
            channel_names=[str(ch) for ch in raw.ch_names],
            sampling_rate=sfreq,
            time_series=time_series,
            coherence_matrix=coherence_matrix.astype(np.float32),
            dynamic_connectivity=dynamic_connectivity.astype(np.float32),
        )

    def _coherence_matrix(self, time_series: np.ndarray, sfreq: float) -> np.ndarray:
        n_channels = time_series.shape[1]
        matrix = np.eye(n_channels, dtype=np.float32)
        for i in range(n_channels):
            for j in range(i + 1, n_channels):
                freqs, values = coherence(time_series[:, i], time_series[:, j], fs=sfreq, nperseg=min(256, len(time_series)))
                band_mask = (freqs >= self.fmin) & (freqs <= self.fmax)
                score = float(values[band_mask].mean()) if np.any(band_mask) else 0.0
                matrix[i, j] = score
                matrix[j, i] = score
        return matrix

    def _dynamic_coherence(self, time_series: np.ndarray, sfreq: float) -> np.ndarray:
        window = max(int(self.dynamic_window_seconds * sfreq), 8)
        step = max(int(self.dynamic_step_seconds * sfreq), 1)
        n_timepoints = time_series.shape[0]
        if n_timepoints < window:
            return self._coherence_matrix(time_series, sfreq)[None, ...]

        frames: list[np.ndarray] = []
        for start in range(0, n_timepoints - window + 1, step):
            end = start + window
            frames.append(self._coherence_matrix(time_series[start:end], sfreq))
        return np.stack(frames, axis=0)

