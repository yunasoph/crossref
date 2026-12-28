"""CPU-first ONNX query encoders (BGE-base + SigLIP text tower) with bounded LRU cache."""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_HF_PLACEHOLDERS = {"", "hf_token", "hf_your_huggingface_token"}
_SIGLIP_MAX_LENGTH = 64
_SIGLIP_EOS_PAD_ID = 1


@dataclass(frozen=True)
class EncodedQuery:
    bge_vector: list[float] | None
    siglip_vector: list[float] | None
    encode_bge_ms: float
    encode_siglip_ms: float
    cache_hit: bool


class QueryEncoderProtocol(Protocol):
    @property
    def is_ready(self) -> bool: ...

    def encode(
        self,
        query: str,
        *,
        need_bge: bool,
        need_siglip: bool,
    ) -> EncodedQuery: ...


def _l2_normalize(vector: np.ndarray) -> list[float]:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return [float(x) for x in arr.tolist()]


def _normalize_cache_key(query: str) -> str:
    return " ".join(query.strip().split()).lower()


def _configure_hf_token(token: str) -> str | None:
    cleaned = token.strip()
    if cleaned and cleaned not in _HF_PLACEHOLDERS:
        os.environ.setdefault("HF_TOKEN", cleaned)
        return cleaned
    return None


def _is_hf_auth_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "401" in msg or "unauthorized" in msg or "invalid username or password" in msg


def run_with_hf_401_fallback[T](loader: Callable[[str | bool | None], T], hf_token: str) -> T:
    """Invoke a HuggingFace loader and retry anonymously if a configured token returns 401."""
    token_arg = _configure_hf_token(hf_token)
    try:
        return loader(token_arg)
    except Exception as exc:
        if not _is_hf_auth_error(exc):
            raise
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        return loader(False)


class SiglipOnnxTextEncoder:
    """Quantized ONNX CPU encoder for the SigLIP-base-patch16-384 text tower."""

    def __init__(
        self,
        model_name: str = "Xenova/siglip-base-patch16-384",
        *,
        onnx_filename: str = "onnx/text_model_quantized.onnx",
        hf_token: str = "",
    ) -> None:
        self._model_name = model_name
        self._onnx_filename = onnx_filename
        self._hf_token = hf_token
        self._lock = threading.Lock()
        self._tokenizer: object | None = None
        self._session: object | None = None
        self._input_name: str = "input_ids"
        self._output_index: int = 0

    def _ensure_loaded(self) -> tuple[object, object]:
        with self._lock:
            if self._tokenizer is not None and self._session is not None:
                return self._tokenizer, self._session

            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            def _download_siglip_files(tok: str | bool | None) -> tuple[str, str]:
                t_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename="tokenizer.json",
                    token=tok,
                )
                m_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename=self._onnx_filename,
                    token=tok,
                )
                return t_path, m_path

            tok_path, model_path = run_with_hf_401_fallback(
                _download_siglip_files,
                self._hf_token,
            )

            tokenizer = Tokenizer.from_file(tok_path)
            session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

            inputs = session.get_inputs()
            if inputs:
                self._input_name = str(inputs[0].name)

            outputs = session.get_outputs()
            chosen_idx = 0
            for idx, out in enumerate(outputs):
                name_low = str(out.name).lower()
                if "text_embeds" in name_low or "pooler_output" in name_low:
                    chosen_idx = idx
                    break
            self._output_index = chosen_idx
            self._tokenizer = tokenizer
            self._session = session
            return tokenizer, session

    def encode(self, query: str) -> list[float]:
        tokenizer, session = self._ensure_loaded()
        encoding = tokenizer.encode(query.strip().lower())  # type: ignore[attr-defined]
        ids: list[int] = list(encoding.ids)
        # Match SiglipTokenizer: truncate to max_length - 1, append EOS=1, right-pad with 1.
        if len(ids) >= _SIGLIP_MAX_LENGTH:
            ids = ids[: _SIGLIP_MAX_LENGTH - 1] + [_SIGLIP_EOS_PAD_ID]
        elif not ids or ids[-1] != _SIGLIP_EOS_PAD_ID:
            ids.append(_SIGLIP_EOS_PAD_ID)
        if len(ids) < _SIGLIP_MAX_LENGTH:
            ids.extend([_SIGLIP_EOS_PAD_ID] * (_SIGLIP_MAX_LENGTH - len(ids)))

        input_ids = np.asarray([ids], dtype=np.int64)
        outputs = session.run(None, {self._input_name: input_ids})  # type: ignore[attr-defined]
        selected = np.asarray(outputs[self._output_index], dtype=np.float32)
        if selected.ndim > 2:
            # Safety fallback if a model outputs sequence states instead of pooled embeds.
            selected = selected[:, -1, :]
        return _l2_normalize(selected[0])


class OnnxQueryEncoderService:
    """Thread-safe lazy ONNX BGE-base + SigLIP text encoders with bounded LRU query cache."""

    def __init__(
        self,
        *,
        bge_model_name: str = "BAAI/bge-base-en-v1.5",
        siglip_onnx_model_name: str = "Xenova/siglip-base-patch16-384",
        cache_maxsize: int = 256,
        hf_token: str = "",
    ) -> None:
        self._bge_model_name = bge_model_name
        self._siglip_onnx_model_name = siglip_onnx_model_name
        self._cache_maxsize = max(0, int(cache_maxsize))
        self._hf_token = hf_token

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, dict[str, list[float] | None]] = OrderedDict()
        self._bge_model: object | None = None
        self._siglip_encoder = SiglipOnnxTextEncoder(
            siglip_onnx_model_name,
            hf_token=hf_token,
        )
        self.models_loaded: bool = False

    @property
    def is_ready(self) -> bool:
        try:
            import fastembed  # noqa: F401
            import onnxruntime  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_bge_model(self) -> object:
        if self._bge_model is None:
            from fastembed import TextEmbedding

            def _load_bge(_tok: str | bool | None) -> object:
                return TextEmbedding(model_name=self._bge_model_name)

            self._bge_model = run_with_hf_401_fallback(_load_bge, self._hf_token)
            self.models_loaded = True
        return self._bge_model

    def _encode_bge(self, query: str) -> list[float]:
        model = self._get_bge_model()
        if hasattr(model, "query_embed"):
            raw = next(iter(model.query_embed(query)))
        else:
            raw = next(iter(model.embed([query])))  # type: ignore[attr-defined]
        return _l2_normalize(np.asarray(raw, dtype=np.float32))

    def _encode_siglip(self, query: str) -> list[float]:
        vec = self._siglip_encoder.encode(query)
        self.models_loaded = True
        return vec

    def encode(
        self,
        query: str,
        *,
        need_bge: bool,
        need_siglip: bool,
    ) -> EncodedQuery:
        if not need_bge and not need_siglip:
            return EncodedQuery(
                bge_vector=None,
                siglip_vector=None,
                encode_bge_ms=0.0,
                encode_siglip_ms=0.0,
                cache_hit=True,
            )

        key = _normalize_cache_key(query)
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                self._cache.move_to_end(key)
            cached_bge = entry.get("bge") if entry else None
            cached_siglip = entry.get("siglip") if entry else None

        miss_bge = need_bge and cached_bge is None
        miss_siglip = need_siglip and cached_siglip is None
        cache_hit = not miss_bge and not miss_siglip

        bge_vec = cached_bge
        siglip_vec = cached_siglip
        bge_ms = 0.0
        siglip_ms = 0.0

        if miss_bge:
            t0 = time.perf_counter()
            bge_vec = self._encode_bge(query)
            bge_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if miss_siglip:
            t0 = time.perf_counter()
            siglip_vec = self._encode_siglip(query)
            siglip_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if self._cache_maxsize > 0 and (miss_bge or miss_siglip):
            with self._lock:
                existing = self._cache.get(key, {"bge": None, "siglip": None})
                if bge_vec is not None:
                    existing["bge"] = bge_vec
                if siglip_vec is not None:
                    existing["siglip"] = siglip_vec
                self._cache[key] = existing
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_maxsize:
                    self._cache.popitem(last=False)

        return EncodedQuery(
            bge_vector=bge_vec if need_bge else None,
            siglip_vector=siglip_vec if need_siglip else None,
            encode_bge_ms=bge_ms,
            encode_siglip_ms=siglip_ms,
            cache_hit=cache_hit,
        )
