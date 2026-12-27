"""Modal serverless entrypoint for CrossRef API gateway and GPU fan-out workers."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import modal

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENV_FILE = _REPO_ROOT / ".env"

if _ENV_FILE.exists():
    _SECRETS = [modal.Secret.from_dotenv(path=_REPO_ROOT, filename=".env")]
else:
    _SECRETS = [modal.Secret.from_name("crossref-env")]

app = modal.App("crossref")

api_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi>=0.115.0,<1.0.0",
        "psycopg[binary,pool]>=3.2.0,<4.0.0",
        "pydantic>=2.9.0,<3.0.0",
        "pydantic-settings>=2.6.0,<3.0.0",
        "boto3>=1.35.0,<2.0.0",
        "httpx>=0.27.0",
        "numpy>=1.26.0,<3.0.0",
    )
    .add_local_python_source("backend")
)

orchestrator_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install(
        "psycopg[binary,pool]>=3.2.0,<4.0.0",
        "pydantic>=2.9.0,<3.0.0",
        "pydantic-settings>=2.6.0,<3.0.0",
        "boto3>=1.35.0,<2.0.0",
        "httpx>=0.27.0",
        "numpy>=1.26.0,<3.0.0",
        "yt-dlp>=2025.1.0",
        "youtube-transcript-api>=1.0.0,<2.0.0",
        "imageio-ffmpeg>=0.5.1",
    )
    .add_local_python_source("backend")
)

whisper_gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install(
        "faster-whisper>=1.1.0",
        "boto3>=1.35.0,<2.0.0",
        "httpx>=0.27.0",
        "psycopg[binary]>=3.2.0,<4.0.0",
        "pydantic-settings>=2.6.0,<3.0.0",
    )
    .run_commands(
        'python -c "from faster_whisper.utils import download_model; '
        "download_model('Systran/faster-distil-whisper-large-v3')\""
    )
    .add_local_python_source("backend")
)

bge_gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "sentence-transformers>=3.2.0",
        "numpy>=1.26.0,<3.0.0",
        "psycopg[binary]>=3.2.0,<4.0.0",
        "pydantic-settings>=2.6.0,<3.0.0",
    )
    .run_commands(
        'python -c "from sentence_transformers import SentenceTransformer; '
        "SentenceTransformer('BAAI/bge-base-en-v1.5')\""
    )
    .add_local_python_source("backend")
)

_WHISPER_CACHE: dict[str, object] = {}
_BGE_CACHE: dict[str, object] = {}


@app.function(
    image=whisper_gpu_image,
    gpu="T4",
    min_containers=0,
    timeout=600,
    secrets=_SECRETS,
)
def transcribe_chunk_gpu(payload: dict[str, Any]) -> dict[str, Any]:
    """Transcribe a single staged 5-min audio chunk on a Modal T4 GPU."""
    from faster_whisper import WhisperModel

    from backend.config import get_settings
    from backend.pipeline.tracer import claim_cold_start_ms, current_worker_id, sync_worker_span
    from backend.storage.r2 import R2Presigner

    settings = get_settings()
    model_name = str(payload.get("model_name") or settings.whisper_model_name)
    chunk_index = int(payload["chunk_index"])
    start_sec = float(payload["start_sec"])
    end_sec = float(payload["end_sec"])
    core_end_sec = float(payload["core_end_sec"])
    r2_key = str(payload["r2_key"])
    job_id = UUID(str(payload["job_id"]))
    workspace_id = UUID(str(payload["workspace_id"]))
    job_started_at = datetime.fromisoformat(str(payload["job_started_at"]))

    cold_ms = 0
    model = _WHISPER_CACHE.get(model_name)
    if model is None:
        t0 = time.perf_counter()
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        load_ms = int((time.perf_counter() - t0) * 1000.0)
        cold_ms = claim_cold_start_ms(load_ms)
        _WHISPER_CACHE[model_name] = model

    worker_id = current_worker_id("whisper-t4")
    storage = R2Presigner(settings)
    words: list[dict[str, Any]] = []

    with sync_worker_span(
        settings.database_url,
        job_id=job_id,
        workspace_id=workspace_id,
        job_started_at=job_started_at,
        stage="FANOUT_EXTRACT",
        label=f"Whisper chunk {chunk_index} ({int(start_sec)}s-{int(end_sec)}s)",
        hardware_tier="GPU_T4",
        worker_id=worker_id,
        cold_start_ms=cold_ms,
    ):
        with tempfile.TemporaryDirectory(prefix="cr_chunk_") as tmp:
            local_audio = Path(tmp) / f"chunk_{chunk_index:03d}.mp3"
            storage.download_to_path(r2_key, local_audio)
            segments, _ = model.transcribe(  # type: ignore[attr-defined]
                str(local_audio),
                word_timestamps=True,
                vad_filter=True,
            )
            for seg in segments:
                for w in getattr(seg, "words", None) or []:
                    token = str(w.word).strip()
                    if token:
                        words.append(
                            {
                                "word": token,
                                "start_sec": start_sec + float(w.start),
                                "end_sec": start_sec + float(w.end),
                            }
                        )

    return {
        "chunk_index": chunk_index,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "core_end_sec": core_end_sec,
        "words": words,
        "worker_id": worker_id,
        "cold_start_ms": cold_ms,
    }


@app.function(
    image=bge_gpu_image,
    gpu="T4",
    min_containers=0,
    timeout=300,
    secrets=_SECRETS,
)
def embed_batch_gpu(payload: dict[str, Any]) -> list[list[float]]:
    """Compute L2-normalized 768-dim BGE-base embeddings on a Modal T4 GPU."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    from backend.config import get_settings
    from backend.pipeline.tracer import claim_cold_start_ms, current_worker_id, sync_worker_span

    settings = get_settings()
    model_name = str(payload.get("model_name") or settings.bge_model_name)
    texts: list[str] = [str(t) for t in payload["texts"]]
    batch_index = int(payload.get("batch_index", 0))
    job_id = UUID(str(payload["job_id"]))
    workspace_id = UUID(str(payload["workspace_id"]))
    job_started_at = datetime.fromisoformat(str(payload["job_started_at"]))

    cold_ms = 0
    model = _BGE_CACHE.get(model_name)
    if model is None:
        t0 = time.perf_counter()
        model = SentenceTransformer(model_name, device="cuda")
        load_ms = int((time.perf_counter() - t0) * 1000.0)
        cold_ms = claim_cold_start_ms(load_ms)
        _BGE_CACHE[model_name] = model

    worker_id = current_worker_id("bge-t4")
    with sync_worker_span(
        settings.database_url,
        job_id=job_id,
        workspace_id=workspace_id,
        job_started_at=job_started_at,
        stage="EMBEDDING",
        label=f"Embed batch {batch_index} ({len(texts)} segments)",
        hardware_tier="GPU_T4",
        worker_id=worker_id,
        cold_start_ms=cold_ms,
    ):
        matrix = np.asarray(
            model.encode(texts, batch_size=32, normalize_embeddings=True),  # type: ignore[attr-defined]
            dtype=np.float32,
        )
    result: list[list[float]] = [row.tolist() for row in matrix]
    return result


@app.function(
    image=orchestrator_image,
    cpu=2.0,
    memory=2048,
    min_containers=0,
    timeout=900,
    secrets=_SECRETS,
)
async def ingest_workspace_job(workspace_id_str: str, job_id_str: str) -> dict[str, Any]:
    """Orchestrate Phase 2 audio acquisition, parallel GPU Whisper fan-out, BGE, and chapters."""
    from backend.config import get_settings
    from backend.db.pool import DatabasePoolManager
    from backend.db.repository import WorkspaceRepository
    from backend.pipeline.audio import ChunkTranscriptResult, TimedWord
    from backend.pipeline.orchestrator import ChunkDispatchItem, run_workspace_ingestion
    from backend.pipeline.tracer import JobTracer
    from backend.storage.r2 import R2Presigner

    settings = get_settings()
    pool = DatabasePoolManager()
    await pool.open(settings.database_url)
    repository = WorkspaceRepository(pool)
    storage = R2Presigner(settings)
    workspace_id = UUID(workspace_id_str)
    job_id = UUID(job_id_str)

    async def _modal_transcribe(
        items: Sequence[ChunkDispatchItem],
        tracer: JobTracer,
        cfg: Any,
    ) -> list[ChunkTranscriptResult]:
        payloads = [
            {
                "chunk_index": item.spec.chunk_index,
                "start_sec": item.spec.start_sec,
                "end_sec": item.spec.end_sec,
                "core_end_sec": item.spec.core_end_sec,
                "r2_key": item.r2_key or "",
                "model_name": cfg.whisper_model_name,
                "job_id": str(tracer.job_id),
                "workspace_id": str(tracer.workspace_id),
                "job_started_at": tracer.job_started_at.astimezone(UTC).isoformat(),
            }
            for item in items
        ]
        results: list[ChunkTranscriptResult] = []
        async for raw in transcribe_chunk_gpu.map.aio(payloads):
            results.append(
                ChunkTranscriptResult(
                    chunk_index=int(raw["chunk_index"]),
                    start_sec=float(raw["start_sec"]),
                    end_sec=float(raw["end_sec"]),
                    core_end_sec=float(raw["core_end_sec"]),
                    words=[
                        TimedWord(
                            word=str(w["word"]),
                            start_sec=float(w["start_sec"]),
                            end_sec=float(w["end_sec"]),
                        )
                        for w in raw["words"]
                    ],
                    worker_id=str(raw["worker_id"]),
                    cold_start_ms=int(raw["cold_start_ms"]),
                )
            )
        return results

    async def _modal_embed(
        texts: Sequence[str],
        tracer: JobTracer,
        cfg: Any,
    ) -> list[list[float]]:
        batch_size = 64
        batches = [list(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
        payloads = [
            {
                "batch_index": idx,
                "texts": batch,
                "model_name": cfg.bge_model_name,
                "job_id": str(tracer.job_id),
                "workspace_id": str(tracer.workspace_id),
                "job_started_at": tracer.job_started_at.astimezone(UTC).isoformat(),
            }
            for idx, batch in enumerate(batches)
        ]
        vectors: list[list[float]] = []
        async for batch_vecs in embed_batch_gpu.map.aio(payloads):
            vectors.extend(batch_vecs)
        return vectors

    try:
        return await run_workspace_ingestion(
            repository=repository,
            settings=settings,
            storage=storage,
            workspace_id=workspace_id,
            job_id=job_id,
            transcribe_chunks_fn=_modal_transcribe,
            embed_texts_fn=_modal_embed,
        )
    finally:
        await pool.close()


@app.function(
    image=api_image,
    scaledown_window=60,
    secrets=_SECRETS,
)
@modal.asgi_app()
def fastapi_app() -> object:
    """Serve the CrossRef FastAPI gateway on a CPU container with 60s scaledown."""
    from backend.main import create_app

    async def _spawn_modal_job(workspace_id: UUID, job_id: UUID) -> None:
        await ingest_workspace_job.spawn.aio(str(workspace_id), str(job_id))

    return create_app(job_dispatcher=_spawn_modal_job)
