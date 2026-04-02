"""Utilities for loading and preprocessing fMRI NIfTI data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import nibabel as nib
import numpy as np
from nilearn import datasets, image, masking
from nilearn.signal import clean

AtlasName = Literal["schaefer200", "aal116"]


@dataclass(slots=True)
class FMRISubjectData:
    """Container for preprocessed fMRI subject data."""

    subject_id: str
    timeseries: np.ndarray
    roi_labels: list[str]
    tr: float
    affine: np.ndarray
    metadata: dict[str, Any]


class NiftiLoader:
    """Load 4D fMRI images and extract atlas-based ROI time series."""

    def __init__(
        self,
        atlas_name: AtlasName = "schaefer200",
        low_pass: float = 0.1,
        high_pass: float = 0.01,
        detrend: bool = True,
        standardize: str = "zscore_sample",
        smoothing_fwhm: float | None = None,
    ) -> None:
        self.atlas_name = atlas_name
        self.low_pass = low_pass
        self.high_pass = high_pass
        self.detrend = detrend
        self.standardize = standardize
        self.smoothing_fwhm = smoothing_fwhm
        self._atlas_cache: tuple[Any, np.ndarray, list[str]] | None = None

    def load_subject(
        self,
        file_path: str | Path,
        subject_id: str,
        tr: float,
        confounds: np.ndarray | None = None,
    ) -> FMRISubjectData:
        """Load and preprocess one fMRI NIfTI scan."""

        img = nib.load(str(file_path))
        atlas_img, atlas_data, roi_labels = self._load_atlas()
        if self.smoothing_fwhm is not None:
            img = image.smooth_img(img, self.smoothing_fwhm)
        img = image.resample_to_img(img, atlas_img, interpolation="continuous")
        roi_ts = self._extract_roi_timeseries(img, atlas_data, roi_labels, tr, confounds)
        return FMRISubjectData(
            subject_id=subject_id,
            timeseries=roi_ts,
            roi_labels=roi_labels,
            tr=tr,
            affine=np.asarray(img.affine),
            metadata={
                "atlas_name": self.atlas_name,
                "source_path": str(file_path),
                "original_shape": tuple(int(dim) for dim in img.shape),
                "n_rois": len(roi_labels),
                "n_timepoints": int(roi_ts.shape[0]),
            },
        )

    def load_group(
        self,
        file_paths: list[str | Path],
        subject_ids: list[str],
        trs: list[float],
        confounds: list[np.ndarray | None] | None = None,
    ) -> np.ndarray:
        """Load multiple subjects into a common tensor."""

        if confounds is None:
            confounds = [None] * len(file_paths)
        series = [
            self.load_subject(path, subject_id, tr, confound).timeseries
            for path, subject_id, tr, confound in zip(file_paths, subject_ids, trs, confounds, strict=True)
        ]
        return np.stack(series, axis=0)

    def _load_atlas(self) -> tuple[Any, np.ndarray, list[str]]:
        if self._atlas_cache is not None:
            return self._atlas_cache
        if self.atlas_name == "schaefer200":
            atlas = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, resolution_mm=2)
            atlas_img = nib.load(atlas.maps)
            atlas_data = np.asarray(atlas_img.get_fdata(), dtype=np.int32)
            labels = [label.decode("utf-8") if isinstance(label, bytes) else str(label) for label in atlas.labels]
        else:
            atlas = datasets.fetch_atlas_aal(version="SPM12")
            atlas_img = nib.load(atlas.maps)
            atlas_data = np.asarray(atlas_img.get_fdata(), dtype=np.int32)
            labels = list(atlas.labels)
        self._atlas_cache = (atlas_img, atlas_data, labels)
        return self._atlas_cache

    def _extract_roi_timeseries(
        self,
        img: Any,
        atlas_data: np.ndarray,
        roi_labels: list[str],
        tr: float,
        confounds: np.ndarray | None,
    ) -> np.ndarray:
        mask = atlas_data > 0
        img_data = masking.apply_mask(img, mask)
        atlas_flat = atlas_data[mask].astype(np.int32)
        roi_ids = np.unique(atlas_flat)
        roi_ids = roi_ids[roi_ids > 0]
        raw_ts = np.zeros((img.shape[-1], len(roi_ids)), dtype=np.float32)
        for idx, roi_id in enumerate(roi_ids):
            roi_mask = atlas_flat == roi_id
            raw_ts[:, idx] = img_data[:, roi_mask].mean(axis=1)
        cleaned = clean(
            raw_ts,
            detrend=self.detrend,
            standardize=self.standardize,
            low_pass=self.low_pass,
            high_pass=self.high_pass,
            t_r=tr,
            confounds=confounds,
        )
        if cleaned.shape[1] != len(roi_labels):
            roi_labels = roi_labels[: cleaned.shape[1]]
        return cleaned.astype(np.float32)
