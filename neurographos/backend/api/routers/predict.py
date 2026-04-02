"""Prediction and upload routes."""

from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from backend.api.deps import get_current_user
from backend.api.schemas import PredictionRequest, PredictionResponse, UploadResponse
from backend.data.eeg_loader import EEGLoader
from backend.data.graph_builder import GraphBuilder
from backend.data.nifti_loader import NiftiLoader

router = APIRouter(tags=["predict"])


@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    subject_id: str = Form(...),
    modality: str = Form("fmri"),
    tr: float = Form(2.0),
    current_user: Annotated[str, Depends(get_current_user)] = "",
) -> UploadResponse:
    """Accept NIfTI or EDF data, preprocess, and return graph JSON."""

    del current_user
    suffix = Path(file.filename or "").suffix or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(await file.read())
        tmp_path = Path(handle.name)
    graph_builder = GraphBuilder()
    job_id = str(uuid.uuid4())
    try:
        if modality == "fmri":
            graph = await asyncio.to_thread(_process_nifti, tmp_path, subject_id, tr, graph_builder)
        elif modality == "eeg":
            graph = await asyncio.to_thread(_process_eeg, tmp_path, subject_id, graph_builder)
        else:
            raise HTTPException(status_code=400, detail="Unsupported modality")
    finally:
        tmp_path.unlink(missing_ok=True)
    return UploadResponse(job_id=job_id, graph=graph_builder.serialize_graph(graph), status="completed")


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    payload: PredictionRequest,
    model: Any = Depends(lambda request=None: request.app.state.model if request is not None else None),
    current_user: Annotated[str, Depends(get_current_user)] = "",
) -> PredictionResponse:
    """Run full GNN inference and return disorder and cognitive predictions."""

    del current_user
    tensors = request_graph_to_tensors(payload.graph.model_dump())
    outputs = await asyncio.to_thread(model, **tensors)
    disorders = ["healthy", "ASD", "MDD", "Alzheimer's", "Schizophrenia"]
    cognition = ["rest", "working_memory", "social_cognition", "language", "motor"]
    return PredictionResponse(
        disorder_scores={label: float(score) for label, score in zip(disorders, outputs["disorder_probs"][0], strict=True)},
        cognitive_scores={label: float(score) for label, score in zip(cognition, outputs["cognitive_probs"][0], strict=True)},
    )


def request_graph_to_tensors(graph: dict[str, Any]) -> dict[str, Any]:
    """Convert graph JSON into model-ready tensors."""

    from backend.api.deps import graph_json_to_tensors

    return graph_json_to_tensors(graph)


def _process_nifti(path: Path, subject_id: str, tr: float, graph_builder: GraphBuilder):
    loader = NiftiLoader()
    subject = loader.load_subject(path, subject_id=subject_id, tr=tr)
    return graph_builder.build_fmri_graph(subject.timeseries, subject_id=subject.subject_id, mode="static")


def _process_eeg(path: Path, subject_id: str, graph_builder: GraphBuilder):
    loader = EEGLoader()
    subject = loader.load_subject(path, subject_id=subject_id)
    return graph_builder.build_eeg_graph(subject.signals, subject.coherence_matrix, subject.subject_id)
