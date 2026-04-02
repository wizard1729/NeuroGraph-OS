"""Shared API dependencies and singleton services."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import jwt
import torch
from celery import Celery
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from torch_geometric.data import Data

from backend.api.schemas import GraphPayload
from backend.data.eeg_loader import EEGLoader
from backend.data.graph_builder import GraphBuilder
from backend.data.nifti_loader import NiftiLoader
from backend.explain.gnn_explainer import ConnectomeExplainer
from backend.models.full_model import NeuroGraphOS


JWT_SECRET = os.getenv("NEUROGRAPH_JWT_SECRET", "neurograph-development-secret")
JWT_ALGORITHM = "HS256"
security = HTTPBearer(auto_error=False)
celery_app = Celery(
    "neurograph_os",
    broker=os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0"),
    backend=os.getenv("CELERY_RESULT_BACKEND", "redis://redis:6379/0"),
)
MODEL = NeuroGraphOS(input_timepoints=256)
GRAPH_BUILDER = GraphBuilder()
NIFTI_LOADER = NiftiLoader()
EEG_LOADER = EEGLoader()
EXPLAINER = ConnectomeExplainer(MODEL)
EXPLANATION_CACHE: dict[str, dict[str, list[float] | list[list[float]]]] = {}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> str:
    """Validate a JWT bearer token."""

    if credentials is None:
        raise HTTPException(status_code=401, detail="Missing bearer token")
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid token") from exc
    expiry = payload.get("exp")
    if expiry is not None and datetime.now(timezone.utc).timestamp() > float(expiry):
        raise HTTPException(status_code=401, detail="Expired token")
    return str(payload["sub"])


def payload_to_graph(payload: GraphPayload | dict[str, object]) -> Data:
    """Convert a graph payload into a PyG Data object."""

    parsed = payload if isinstance(payload, GraphPayload) else GraphPayload(**payload)
    edge_attr = torch.tensor(parsed.edge_attr, dtype=torch.float32).unsqueeze(-1)
    return Data(
        x=torch.tensor(parsed.node_features, dtype=torch.float32),
        edge_index=torch.tensor(parsed.edge_index, dtype=torch.long),
        edge_attr=edge_attr,
        fc=torch.tensor(parsed.fc_matrix, dtype=torch.float32),
        subject_id=parsed.subject_id,
        modality=parsed.modality,
    )


def serialize_graph(graph: Data, dynamic_fc: list[list[list[float]]] | None = None) -> dict[str, object]:
    """Serialize a PyG Data object into API payload format."""

    return {
        "subject_id": getattr(graph, "subject_id", Path("unknown")).__str__(),
        "modality": getattr(graph, "modality", "fmri"),
        "node_features": graph.x.detach().cpu().tolist(),
        "edge_index": graph.edge_index.detach().cpu().tolist(),
        "edge_attr": graph.edge_attr.squeeze(-1).detach().cpu().tolist(),
        "fc_matrix": graph.fc.detach().cpu().tolist(),
        "dynamic_fc": dynamic_fc,
    }
