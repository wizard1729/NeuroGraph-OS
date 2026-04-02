"""Pydantic schemas for API payloads."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GraphJSON(BaseModel):
    """Serialized graph payload."""

    subject_id: str
    modality: str
    num_nodes: int
    x: list[list[float]]
    edge_index: list[list[int]]
    edge_attr: list[float]
    adjacency: list[list[float]]
    window_index: int | None = None


class PredictionRequest(BaseModel):
    """Prediction request payload."""

    graph: GraphJSON
    modality: Literal["fmri", "eeg"] = "fmri"


class PredictionResponse(BaseModel):
    """Prediction response payload."""

    disorder_scores: dict[str, float]
    cognitive_scores: dict[str, float]


class LesionRequest(BaseModel):
    """Lesion simulation request payload."""

    graph: GraphJSON
    roi_index: int = Field(ge=0)
    modality: Literal["fmri", "eeg"] = "fmri"


class DrugSimulationRequest(BaseModel):
    """Drug perturbation request payload."""

    graph: GraphJSON
    roi_mask: list[bool]
    mechanism: str
    modality: Literal["fmri", "eeg"] = "fmri"


class ExplanationResponse(BaseModel):
    """Explainability response payload."""

    subject_id: str
    node_mask: list[list[float]]
    edge_mask: list[float]
    target: str


class UploadResponse(BaseModel):
    """Upload endpoint response."""

    job_id: str
    graph: GraphJSON | None = None
    status: str
