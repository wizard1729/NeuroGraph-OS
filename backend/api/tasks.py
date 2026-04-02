"""Celery task definitions for long-running preprocessing jobs."""

from __future__ import annotations

import os
from uuid import uuid4

from celery import Celery

from backend.data.eeg_loader import EEGLoader
from backend.data.graph_builder import GraphBuilder, serialize_graph
from backend.data.nifti_loader import NiftiLoader


celery_app = Celery(
    "neurographos",
    broker=os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0"),
    backend=os.getenv("CELERY_RESULT_BACKEND", "redis://redis:6379/1"),
)


@celery_app.task(name="preprocess_upload")
def preprocess_upload(file_path: str, modality: str) -> dict[str, object]:
    """Preprocess uploaded brain data and return a graph preview."""

    builder = GraphBuilder()
    if modality == "eeg":
        graph = builder.from_eeg(EEGLoader().load_subject(file_path)).graphs[0]
    else:
        graph = builder.from_fmri(NiftiLoader().load_subject(file_path)).graphs[0]
    return {"job_id": str(uuid4()), "status": "completed", "graph_preview": serialize_graph(graph)}
