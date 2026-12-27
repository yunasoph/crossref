"""Batched BAAI/bge-base-en-v1.5 (768-dim) embedding helpers."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence

import numpy as np

from backend.pipeline.tracer import claim_cold_start_ms

BGE_MODEL_NAME = "BAAI/bge-base-en-v1.5"
BGE_EMBEDDING_DIM = 768

_MODEL_LOCK = threading.Lock()
_CACHED_MODELS: dict[str, object] = {}


def format_pgvector(values: Sequence[float], expected_dim: int = BGE_EMBEDDING_DIM) -> str:
    """Serialize a float vector into PostgreSQL pgvector literal format."""
    if len(values) != expected_dim:
        raise ValueError(f"Expected {expected_dim}-dim vector, received {len(values)}.")
    parts: list[str] = []
    for v in values:
        f = float(v)
        if not math.isfinite(f):
            raise ValueError("Vector contains non-finite value (NaN or Inf).")
        parts.append(f"{f:.7f}")
    return "[" + ",".join(parts) + "]"


def _get_onnx_model(model_name: str) -> tuple[object, int]:
    with _MODEL_LOCK:
        cached = _CACHED_MODELS.get(model_name)
        if cached is not None:
            return cached, 0

        from fastembed import TextEmbedding

        started = time.perf_counter()
        model = TextEmbedding(model_name=model_name)
        load_ms = int((time.perf_counter() - started) * 1000.0)
        _CACHED_MODELS[model_name] = model
        return model, claim_cold_start_ms(load_ms)


def embed_texts_onnx(
    texts: Sequence[str],
    *,
    model_name: str = BGE_MODEL_NAME,
    batch_size: int = 32,
) -> tuple[list[list[float]], int]:
    """Compute L2-normalized 768-dim embeddings via fastembed ONNX (CPU fallback / local dev)."""
    if not texts:
        return [], 0

    model, cold_start_ms = _get_onnx_model(model_name)
    raw_vectors = list(model.embed(list(texts), batch_size=batch_size))  # type: ignore[attr-defined]
    matrix = np.asarray(raw_vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    normalized = matrix / norms
    vectors: list[list[float]] = [row.tolist() for row in normalized]
    return vectors, cold_start_ms
