"""Shared application state."""

from __future__ import annotations

from functools import lru_cache

from backend.models.full_model import NeuroGraphOS


@lru_cache(maxsize=1)
def get_model() -> NeuroGraphOS:
    """Return a singleton model instance for inference."""

    model = NeuroGraphOS()
    model.eval()
    return model
