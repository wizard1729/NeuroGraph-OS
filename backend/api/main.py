"""Main FastAPI application for NeuroGraph OS."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import jwt
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.api.deps import (
    EEG_LOADER,
    EXPLAINER,
    EXPLANATION_CACHE,
    GRAPH_BUILDER,
    JWT_ALGORITHM,
    JWT_SECRET,
    NIFTI_LOADER,
    celery_app,
    get_current_user,
    serialize_graph,
)
from backend.api.routers.predict import router as predict_router
from backend.api.routers.simulate import router as simulate_router
from backend.api.routers.stream import router as stream_router
from backend.api.schemas import GraphPayload, TokenResponse, UploadResponse


limiter = Limiter(key_func=get_remote_address)


def create_app() -> FastAPI:
    """Create the FastAPI app."""

    app = FastAPI(title="NeuroGraph OS", version="1.0.0")
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(predict_router, prefix="/predict", tags=["predict"])
    app.include_router(simulate_router, prefix="/simulate", tags=["simulate"])
    app.include_router(stream_router, prefix="", tags=["stream"])

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/auth/token", response_model=TokenResponse)
    async def create_token(username: str) -> TokenResponse:
        expires = datetime.now(timezone.utc) + timedelta(hours=12)
        token = jwt.encode({"sub": username, "exp": expires.timestamp()}, JWT_SECRET, algorithm=JWT_ALGORITHM)
        return TokenResponse(access_token=token)

    @app.post("/upload", response_model=UploadResponse)
    @limiter.limit("10/minute")
    async def upload(
        request: Request,
        file=File(...),
        _: str = Depends(get_current_user),
    ) -> UploadResponse:
        suffix = Path(file.filename or "").suffix.lower()
        blob = await file.read()
        temp_dir = Path("tmp_uploads")
        temp_dir.mkdir(exist_ok=True)
        temp_path = temp_dir / f"{uuid4()}_{file.filename}"
        temp_path.write_bytes(blob)

        if suffix in {".nii", ".gz"}:
            job = preprocess_nifti.delay(str(temp_path))
            return UploadResponse(job_id=str(job.id))
        if suffix == ".edf":
            job = preprocess_edf.delay(str(temp_path))
            return UploadResponse(job_id=str(job.id))
        raise HTTPException(status_code=400, detail="Unsupported file type")

    @app.get("/jobs/{job_id}", response_model=UploadResponse)
    async def get_job(job_id: str, _: str = Depends(get_current_user)) -> UploadResponse:
        result = celery_app.AsyncResult(job_id)
        if not result.ready():
            return UploadResponse(job_id=job_id, graph=None)
        return UploadResponse(job_id=job_id, graph=GraphPayload(**result.get()))

    @app.get("/explain/{subject_id}")
    async def explain(subject_id: str, _: str = Depends(get_current_user)) -> dict[str, object]:
        if subject_id not in EXPLANATION_CACHE:
            raise HTTPException(status_code=404, detail="Explanation not found")
        return {"subject_id": subject_id, **EXPLANATION_CACHE[subject_id]}

    return app


@celery_app.task(name="preprocess_nifti")
def preprocess_nifti(path: str) -> dict[str, object]:
    """Background preprocessing for NIfTI uploads."""

    subject = NIFTI_LOADER.load_subject(path)
    graph = GRAPH_BUILDER.build_fmri_graph(
        subject.roi_time_series,
        subject.connectivity,
        subject.dynamic_connectivity,
        subject_id=subject.subject_id,
        mode="static",
    )
    explanation = EXPLAINER.explain_graph(graph, modality="fmri")
    EXPLANATION_CACHE[subject.subject_id] = {
        "node_mask": explanation.node_mask.tolist(),
        "edge_mask": explanation.edge_mask.tolist(),
    }
    return serialize_graph(graph, subject.dynamic_connectivity.tolist())


@celery_app.task(name="preprocess_edf")
def preprocess_edf(path: str) -> dict[str, object]:
    """Background preprocessing for EDF uploads."""

    subject = EEG_LOADER.load_subject(path)
    graph = GRAPH_BUILDER.build_eeg_graph(
        subject.time_series,
        subject.coherence_matrix,
        subject.dynamic_connectivity,
        subject_id=subject.subject_id,
        mode="static",
    )
    explanation = EXPLAINER.explain_graph(graph, modality="eeg")
    EXPLANATION_CACHE[subject.subject_id] = {
        "node_mask": explanation.node_mask.tolist(),
        "edge_mask": explanation.edge_mask.tolist(),
    }
    return serialize_graph(graph, subject.dynamic_connectivity.tolist())


app = create_app()
