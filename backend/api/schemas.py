"""Pydantic schemas for NeuroGraph OS API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GraphPayload(BaseModel):
    """Serialized graph payload."""

    subject_id: str
    modality: Literal["fmri", "eeg"]
    node_features: list[list[float]]
    edge_index: list[list[int]]
    edge_attr: list[float]
    fc_matrix: list[list[float]]
    dynamic_fc: list[list[list[float]]] | None = None


class UploadResponse(BaseModel):
    """Upload response schema."""

    job_id: str | None = None
    graph: GraphPayload | None = None


class PredictRequest(BaseModel):
    """Inference request schema."""

    subject_id: str
    modality: Literal["fmri", "eeg"]
    node_features: list[list[float]]
    edge_index: list[list[int]]
    edge_attr: list[float]
    fc_matrix: list[list[float]]


class PredictResponse(BaseModel):
    """Inference response schema."""

    disorder_scores: dict[str, float]
    cognitive_scores: dict[str, float]
    graph_embedding: list[float]


class LesionRequest(BaseModel):
    """Lesion simulation request."""

    graph: PredictRequest
    roi_index: int = Field(ge=0)


class DrugRequest(BaseModel):
    """Drug perturbation request."""

    graph: PredictRequest
    roi_mask: list[int]
    mechanism: str


class ExplanationResponse(BaseModel):
    """Explanation endpoint response."""

    subject_id: str
    node_mask: list[list[float]]
    edge_mask: list[float]


class TokenResponse(BaseModel):
    """JWT auth response."""

    access_token: str
    token_type: str = "bearer"


class ErrorResponse(BaseModel):
    """Generic error payload."""

    detail: str
    metadata: dict[str, Any] | None = None

