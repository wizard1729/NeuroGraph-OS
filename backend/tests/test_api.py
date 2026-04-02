"""API smoke tests."""

from __future__ import annotations

import jwt
from fastapi.testclient import TestClient

from backend.api.deps import JWT_ALGORITHM, JWT_SECRET
from backend.api.main import app


def _auth_header() -> dict[str, str]:
    token = jwt.encode({"sub": "tester"}, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return {"Authorization": f"Bearer {token}"}


def test_health() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200


def test_predict_endpoint() -> None:
    client = TestClient(app)
    payload = {
        "subject_id": "sub-1",
        "modality": "fmri",
        "node_features": [[0.1] * 32 for _ in range(8)],
        "edge_index": [[0, 1, 1, 2], [1, 0, 2, 1]],
        "edge_attr": [0.9, 0.9, 0.7, 0.7],
        "fc_matrix": [[1.0 if i == j else 0.1 for j in range(8)] for i in range(8)],
    }
    response = client.post("/predict", json=payload, headers=_auth_header())
    assert response.status_code == 200
    body = response.json()
    assert "disorder_scores" in body
    assert "cognitive_scores" in body

