"""Simulation routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.api.deps import MODEL, get_current_user, payload_to_graph
from backend.api.schemas import DrugRequest, LesionRequest


router = APIRouter()


@router.post("/lesion")
async def lesion(request: LesionRequest, _: str = Depends(get_current_user)) -> dict[str, object]:
    """Run lesion simulation on a selected ROI."""

    graph = payload_to_graph(request.graph.model_dump())
    simulator = MODEL.build_lesion_simulator(modality=request.graph.modality)
    result = simulator.simulate(graph, request.roi_index)
    return {
        "roi_index": result.roi_index,
        "delta_fc": result.delta_fc.tolist(),
        "disrupted_networks": result.disrupted_networks,
        "disorder_shift": result.disorder_shift,
        "cognitive_shift": result.cognitive_shift,
    }


@router.post("/drug")
async def drug(request: DrugRequest, _: str = Depends(get_current_user)) -> dict[str, object]:
    """Run pharmacological ROI perturbation."""

    graph = payload_to_graph(request.graph.model_dump())
    predictor = MODEL.build_drug_target_predictor(modality=request.graph.modality)
    result = predictor.simulate(graph, request.roi_mask, request.mechanism)
    return {
        "cognitive_state_shift": result.cognitive_state_shift,
        "disorder_score_change": result.disorder_score_change,
        "perturbed_rois": result.perturbed_rois,
    }

