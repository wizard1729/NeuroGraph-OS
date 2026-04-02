"""WebSocket EEG streaming routes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect


router = APIRouter()


async def eeg_graph_stream() -> AsyncGenerator[dict[str, object], None]:
    """Yield synthetic EEG graph updates at 10 Hz."""

    n_channels = 32
    while True:
        matrix = np.random.normal(loc=0.0, scale=0.25, size=(n_channels, n_channels)).astype(np.float32)
        matrix = (matrix + matrix.T) / 2.0
        np.fill_diagonal(matrix, 1.0)
        anomaly_score = float((np.abs(matrix).mean() - 0.0) / max(np.abs(matrix).std(), 1e-6))
        yield {
            "timestamp": asyncio.get_running_loop().time(),
            "connectivity": matrix.tolist(),
            "anomaly": anomaly_score > 3.0,
            "z_score": anomaly_score,
        }
        await asyncio.sleep(0.1)


@router.websocket("/stream")
async def stream(websocket: WebSocket) -> None:
    """Push live EEG connectivity updates."""

    await websocket.accept()
    try:
        async for frame in eeg_graph_stream():
            await websocket.send_json(frame)
    except WebSocketDisconnect:
        return

