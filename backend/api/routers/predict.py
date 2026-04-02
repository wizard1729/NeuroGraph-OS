"""Inference routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.api.deps import MODEL, get_current_user, payload_to_graph
from backend.api.schemas import PredictRequest, PredictResponse
from backend.models.heads import COGNITIVE_STATES, DISORDER_CLASSES


router = APIRouter()


@router.post("", response_model=PredictResponse)
async def predict(request: PredictRequest, _: str = Depends(get_current_user)) -> PredictResponse:
    """Run full GNN inference."""

    graph = payload_to_graph(request.model_dump())
    output = MODEL.forward(graph, modality=request.modality)
    return PredictResponse(
        disorder_scores={
            label: float(value)
            for label, value in zip(DISORDER_CLASSES, output.disorder_probs.detach().cpu().tolist())
        },
        cognitive_scores={
            label: float(value)
            for label, value in zip(COGNITIVE_STATES, output.cognitive_probs.detach().cpu().tolist())
        },
        graph_embedding=output.graph_embedding.detach().cpu().tolist(),
    )

