"""EEG loading and graph construction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np


@dataclass(slots=True)
class EEGSubjectData:
    """Container for EEG-derived graph features."""

    subject_id: str
    signals: np.ndarray
    coherence_matrix: np.ndarray
    channel_names: list[str]
    sfreq: float
    metadata: dict[str, Any]


class EEGLoader:
    """Load EDF files and compute coherence-based connectivity."""

    def __init__(self, fmin: float = 1.0, fmax: float = 45.0, method: str = "coh", montage: str | None = "standard_1020") -> None:
        self.fmin = fmin
        self.fmax = fmax
        self.method = method
        self.montage = montage

    def load_subject(self, file_path: str | Path, subject_id: str) -> EEGSubjectData:
        """Load EDF, preprocess channels, and compute coherence graph."""

        raw = mne.io.read_raw_edf(str(file_path), preload=True, verbose="ERROR")
        raw.pick_types(eeg=True, meg=False, ecg=False, emg=False, misc=False)
        if self.montage:
            raw.set_montage(self.montage, on_missing="warn")
        raw.filter(self.fmin, self.fmax, verbose="ERROR")
        data = raw.get_data().astype(np.float32)
        coherence = self._compute_coherence(data, raw.info["sfreq"])
        return EEGSubjectData(
            subject_id=subject_id,
            signals=data.T,
            coherence_matrix=coherence,
            channel_names=list(raw.ch_names),
            sfreq=float(raw.info["sfreq"]),
            metadata={"source_path": str(file_path), "n_channels": len(raw.ch_names), "n_samples": int(data.shape[1])},
        )

    def _compute_coherence(self, data: np.ndarray, sfreq: float) -> np.ndarray:
        """Compute channel-wise coherence matrix using Welch spectra."""

        n_channels = data.shape[0]
        coherence = np.eye(n_channels, dtype=np.float32)
        _, psd = mne.time_frequency.psd_array_welch(
            data,
            sfreq=sfreq,
            fmin=self.fmin,
            fmax=self.fmax,
            n_fft=min(512, data.shape[1]),
            verbose="ERROR",
        )
        for i in range(n_channels):
            for j in range(i + 1, n_channels):
                xi = data[i] - data[i].mean()
                xj = data[j] - data[j].mean()
                cpsd = np.fft.rfft(xi) * np.conj(np.fft.rfft(xj))
                denom = np.sqrt(np.sum(np.abs(psd[i])) * np.sum(np.abs(psd[j]))) + 1e-8
                value = float(np.abs(cpsd).mean() / denom)
                coherence[i, j] = value
                coherence[j, i] = value
        return coherence
