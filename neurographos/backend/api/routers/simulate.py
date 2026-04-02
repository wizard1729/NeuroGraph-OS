"""Simulation and explainability routes."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import torch
from fastapi import APIRouter, Depends

from backend.api.deps import get_current_user, graph_json_to_tensors
from backend.api.schemas import DrugSimulationRequest, ExplanationResponse, LesionRequest

router = APIRouter(tags=["simulate"])


@router.post("/simulate/lesion")
async def simulate_lesion(
    payload: LesionRequest,
    model: Any = Depends(lambda request=None: request.app.state.model if request is not None else None),
    current_user: Annotated[str, Depends(get_current_user)] = "",
) -> dict[str, object]:
    """Run lesion simulation for a selected ROI."""

    del current_user
    graph = graph_json_to_tensors(payload.graph.model_dump())
    result = await asyncio.to_thread(model.lesion_simulator.simulate, graph, payload.roi_index)
    return {
        "roi_index": result.roi_index,
        "delta_fc": result.delta_fc.cpu().tolist(),
        "disrupted_networks": result.disrupted_networks,
        "disorder_shift": result.disorder_shift.squeeze(0).cpu().tolist(),
        "cognitive_shift": result.cognitive_shift.squeeze(0).cpu().tolist(),
    }


@router.post("/simulate/drug")
async def simulate_drug(
    payload: DrugSimulationRequest,
    model: Any = Depends(lambda request=None: request.app.state.model if request is not None else None),
    current_user: Annotated[str, Depends(get_current_user)] = "",
) -> dict[str, object]:
    """Run drug-target perturbation over masked ROIs."""

    del current_user
    graph = graph_json_to_tensors(payload.graph.model_dump())
    roi_mask = torch.tensor(payload.roi_mask, dtype=torch.bool)
    result = await asyncio.to_thread(model.drug_predictor.simulate, graph, roi_mask)
    return {
        "mechanism": payload.mechanism,
        "roi_mask": result.roi_mask.cpu().tolist(),
        "disorder_shift": result.disorder_shift.squeeze(0).cpu().tolist(),
        "cognitive_shift": result.cognitive_shift.squeeze(0).cpu().tolist(),
    }


@router.get("/explain/{subject_id}", response_model=ExplanationResponse)
async def explain_subject(
    subject_id: str,
    current_user: Annotated[str, Depends(get_current_user)],
    request: Any,
) -> ExplanationResponse:
    """Return stored explanation maps."""

    del current_user
    explanation = request.app.state.explanations.get(subject_id)
    if explanation is None:
        return ExplanationResponse(subject_id=subject_id, node_mask=[], edge_mask=[], target="unavailable")
    return ExplanationResponse(subject_id=subject_id, node_mask=explanation.node_mask, edge_mask=explanation.edge_mask, target=explanation.target)
