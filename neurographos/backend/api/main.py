"""FastAPI entrypoint for NeuroGraph OS."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from celery import Celery
from fastapi import FastAPI
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.api.deps import create_access_token
from backend.api.routers.predict import router as predict_router
from backend.api.routers.simulate import router as simulate_router
from backend.api.routers.stream import router as stream_router
from backend.models.full_model import NeuroGraphOS

celery_app = Celery("neurographos", broker="redis://redis:6379/0", backend="redis://redis:6379/0")
limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize global application state."""

    app.state.model = NeuroGraphOS()
    app.state.model.eval()
    app.state.explanations = {}
    yield


app = FastAPI(title="NeuroGraph OS API", version="1.0.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.include_router(predict_router)
app.include_router(simulate_router)
app.include_router(stream_router)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe."""

    return {"status": "ok"}


@app.get("/auth/demo-token")
async def demo_token() -> dict[str, str]:
    """Mint a development token for local testing."""

    return {"access_token": create_access_token("demo-user")}


@celery_app.task(name="neurographos.preprocess")
def preprocess_job(file_path: str, modality: str, subject_id: str, tr: float = 2.0) -> dict[str, str]:
    """Background preprocessing task placeholder."""

    del tr
    return {"file_path": file_path, "modality": modality, "subject_id": subject_id, "status": "queued"}
