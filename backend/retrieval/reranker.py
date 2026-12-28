"""ONNX CPU cross-encoder reranker (ms-marco-MiniLM-L-6-v2)."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Sequence
from typing import Protocol

from backend.retrieval.encoders import run_with_hf_401_fallback

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class RerankerProtocol(Protocol):
    def score_pairs(self, query: str, passages: Sequence[str]) -> tuple[list[float], float]: ...


class OnnxCrossEncoderReranker:
    """Lazy ONNX CPU cross-encoder powered by fastembed TextCrossEncoder."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        *,
        hf_token: str = "",
    ) -> None:
        self._model_name = model_name
        self._hf_token = hf_token
        self._lock = threading.Lock()
        self._model: object | None = None

    def _get_model(self) -> object:
        with self._lock:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                def _load_reranker(_tok: str | bool | None) -> object:
                    return TextCrossEncoder(model_name=self._model_name)

                self._model = run_with_hf_401_fallback(_load_reranker, self._hf_token)
            return self._model

    def score_pairs(self, query: str, passages: Sequence[str]) -> tuple[list[float], float]:
        if not passages:
            return [], 0.0
        t0 = time.perf_counter()
        model = self._get_model()
        raw_scores = list(model.rerank(query, list(passages)))  # type: ignore[attr-defined]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return [float(s) for s in raw_scores], elapsed_ms
