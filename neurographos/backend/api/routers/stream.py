"""Real-time EEG graph streaming routes."""

from __future__ import annotations

import asyncio
import math
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from backend.api.deps import get_current_user

router = APIRouter(tags=["stream"])


async def eeg_stream_generator(n_nodes: int = 32):
    """Yield synthetic EEG connectivity updates at 10 Hz."""

    t = 0.0
    while True:
        base = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                value = 0.5 + 0.5 * math.sin(t + (i + j) * 0.1)
                base[i, j] = value
                base[j, i] = value
        yield {"timestamp": t, "adjacency": base.tolist()}
        t += 0.1
        await asyncio.sleep(0.1)


@router.websocket("/stream")
async def stream_eeg(websocket: WebSocket) -> None:
    """Push real-time EEG graph updates to clients."""

    await websocket.accept()
    try:
        async for payload in eeg_stream_generator():
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        await websocket.close()
