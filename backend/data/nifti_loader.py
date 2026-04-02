"""Utilities for loading fMRI NIfTI volumes and extracting ROI time series."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
from nilearn import datasets, image, maskers, signal


AtlasName = Literal["schaefer200", "aal116"]


@dataclass(slots=True)
class FMRISubject:
    """Container describing a preprocessed fMRI subject.

    Parameters
    ----------
    subject_id:
        Stable identifier for the subject.
    atlas_name:
        Name of the parcellation atlas used for ROI aggregation.
    roi_time_series:
        Array of shape ``(n_timepoints, n_rois)`` containing mean ROI BOLD signals.
    connectivity:
        Static Pearson functional connectivity matrix of shape ``(n_rois, n_rois)``.
    dynamic_connectivity:
        Dynamic functional connectivity tensor of shape
        ``(n_windows, n_rois, n_rois)``.
    tr:
        Repetition time in seconds.
    roi_labels:
        Human-readable ROI labels.
    """

    subject_id: str
    atlas_name: AtlasName
    roi_time_series: np.ndarray
    connectivity: np.ndarray
    dynamic_connectivity: np.ndarray
    tr: float
    roi_labels: list[str]


class NiftiLoader:
    """Load 4D fMRI NIfTI files and build ROI-level representations.

    Notes
    -----
    The loader performs:
    1. Spatial parcellation via Schaefer-200 or AAL-116 atlas
    2. Temporal detrending, band-pass filtering, and z-scoring
    3. Static and dynamic Pearson functional connectivity estimation
    """

    def __init__(
        self,
        atlas_name: AtlasName = "schaefer200",
        low_pass: float = 0.1,
        high_pass: float = 0.01,
        dynamic_window: int = 30,
        dynamic_step: int = 1,
    ) -> None:
        self.atlas_name = atlas_name
        self.low_pass = low_pass
        self.high_pass = high_pass
        self.dynamic_window = dynamic_window
        self.dynamic_step = dynamic_step
        self._atlas_cache: tuple[maskers.NiftiLabelsMasker, list[str]] | None = None

    def load_subject(self, nifti_path: str | Path, subject_id: str | None = None) -> FMRISubject:
        """Load a single subject from a NIfTI file.

        Parameters
        ----------
        nifti_path:
            Path to a 4D NIfTI file.
        subject_id:
            Optional identifier. Defaults to the file stem.

        Returns
        -------
        FMRISubject
            Fully preprocessed subject representation.
        """

        nifti_path = Path(nifti_path)
        img = nib.load(str(nifti_path))
        tr = float(img.header.get_zooms()[-1]) if len(img.header.get_zooms()) >= 4 else 0.72
        masker, labels = self._get_masker()
        smoothed = image.clean_img(img, detrend=False, standardize=False)
        roi_time_series = masker.fit_transform(smoothed)
        roi_time_series = signal.clean(
            roi_time_series,
            detrend=True,
            standardize="zscore_sample",
            low_pass=self.low_pass,
            high_pass=self.high_pass,
            t_r=tr,
        )
        connectivity = self._correlation_matrix(roi_time_series)
        dynamic_connectivity = self._dynamic_fc(roi_time_series)
        return FMRISubject(
            subject_id=subject_id or nifti_path.stem.replace(".nii", ""),
            atlas_name=self.atlas_name,
            roi_time_series=roi_time_series.astype(np.float32),
            connectivity=connectivity.astype(np.float32),
            dynamic_connectivity=dynamic_connectivity.astype(np.float32),
            tr=tr,
            roi_labels=labels,
        )

    def batch_load(self, nifti_paths: list[str | Path]) -> np.ndarray:
        """Load multiple subjects into a batch time-series tensor.

        Parameters
        ----------
        nifti_paths:
            Collection of input NIfTI paths.

        Returns
        -------
        np.ndarray
            Array with shape ``(n_subjects, n_timepoints, n_rois)``.
        """

        subjects = [self.load_subject(path) for path in nifti_paths]
        min_timepoints = min(subject.roi_time_series.shape[0] for subject in subjects)
        return np.stack(
            [subject.roi_time_series[:min_timepoints] for subject in subjects],
            axis=0,
        ).astype(np.float32)

    def _get_masker(self) -> tuple[maskers.NiftiLabelsMasker, list[str]]:
        if self._atlas_cache is not None:
            return self._atlas_cache

        if self.atlas_name == "schaefer200":
            atlas = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
            labels = [label.decode("utf-8") if isinstance(label, bytes) else str(label) for label in atlas.labels]
            masker = maskers.NiftiLabelsMasker(
                labels_img=atlas.maps,
                standardize=False,
                memory="nilearn_cache",
                verbose=0,
            )
        else:
            atlas = datasets.fetch_atlas_aal()
            labels = [str(label) for label in atlas.labels]
            masker = maskers.NiftiLabelsMasker(
                labels_img=atlas.maps,
                standardize=False,
                memory="nilearn_cache",
                verbose=0,
            )

        self._atlas_cache = (masker, labels)
        return self._atlas_cache

    @staticmethod
    def _correlation_matrix(roi_time_series: np.ndarray) -> np.ndarray:
        matrix = np.corrcoef(roi_time_series.T)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(matrix, 1.0)
        return matrix

    def _dynamic_fc(self, roi_time_series: np.ndarray) -> np.ndarray:
        n_timepoints = roi_time_series.shape[0]
        if n_timepoints < self.dynamic_window:
            return self._correlation_matrix(roi_time_series)[None, ...]

        windows: list[np.ndarray] = []
        for start in range(0, n_timepoints - self.dynamic_window + 1, self.dynamic_step):
            end = start + self.dynamic_window
            windows.append(self._correlation_matrix(roi_time_series[start:end]))
        return np.stack(windows, axis=0)

