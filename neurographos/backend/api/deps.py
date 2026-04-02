"""Shared API dependencies."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
import torch
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

JWT_SECRET = os.getenv("NEUROGRAPH_JWT_SECRET", "neurograph-secret")
JWT_ALGORITHM = "HS256"
auth_scheme = HTTPBearer(auto_error=True)


def create_access_token(subject: str, minutes: int = 60) -> str:
    """Create a signed JWT token."""

    payload = {"sub": subject, "exp": datetime.now(timezone.utc) + timedelta(minutes=minutes)}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(credentials: Annotated[HTTPAuthorizationCredentials, Depends(auth_scheme)]) -> str:
    """Validate bearer token and return the subject."""

    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc
    return str(payload["sub"])


def graph_json_to_tensors(graph: dict) -> dict[str, torch.Tensor | str]:
    """Convert API graph JSON into tensors."""

    return {
        "x": torch.tensor(graph["x"], dtype=torch.float32),
        "edge_index": torch.tensor(graph["edge_index"], dtype=torch.long),
        "edge_attr": torch.tensor(graph["edge_attr"], dtype=torch.float32).unsqueeze(-1),
        "adjacency": torch.tensor(graph["adjacency"], dtype=torch.float32),
        "modality": graph.get("modality", "fmri"),
    }
