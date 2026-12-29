"""Modal serverless entrypoint for CrossRef API gateway and GPU fan-out workers."""

from __future__ import annotations

import asyncio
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
        "fastembed>=0.4.0",
    )
    .run_commands(
        'python -c "from fastembed import TextEmbedding; '
        "from fastembed.rerank.cross_encoder import TextCrossEncoder; "
        "from huggingface_hub import hf_hub_download; "
        "TextEmbedding('BAAI/bge-base-en-v1.5'); "
        "TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2'); "
        "hf_hub_download('Xenova/siglip-base-patch16-384', 'tokenizer.json'); "
        "hf_hub_download('Xenova/siglip-base-patch16-384', 'onnx/text_model_quantized.onnx'); "
        "hf_hub_download('Xenova/nli-deberta-v3-small', 'config.json'); "
        "hf_hub_download('Xenova/nli-deberta-v3-small', 'tokenizer.json'); "
        "hf_hub_download('Xenova/nli-deberta-v3-small', 'onnx/model_quantized.onnx')\""
    )
    .add_local_python_source("backend")
)

orchestrator_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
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
        "Pillow>=10.4.0",
        "ImageHash>=4.3.1",
        "pymupdf>=1.24.0",
        "tree-sitter>=0.23.0",
        "tree-sitter-python>=0.23.0",
        "tree-sitter-javascript>=0.23.0",
        "tree-sitter-typescript>=0.23.0",
        "tree-sitter-java>=0.23.0",
        "tree-sitter-go>=0.23.0",
        "tree-sitter-rust>=0.23.0",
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

vision_l4_gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "transformers>=4.49.0",
        "accelerate>=0.34.0",
        "bitsandbytes>=0.45.0",
        "qwen-vl-utils>=0.0.8",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "Pillow>=10.4.0",
        "numpy>=1.26.0,<3.0.0",
        "boto3>=1.35.0,<2.0.0",
        "httpx>=0.27.0",
        "psycopg[binary]>=3.2.0,<4.0.0",
        "pydantic-settings>=2.6.0,<3.0.0",
    )
    .run_commands(
        'python -c "from transformers import AutoProcessor, AutoModel; '
        "AutoProcessor.from_pretrained('google/siglip-base-patch16-384'); "
        "AutoModel.from_pretrained('google/siglip-base-patch16-384')\""
    )
    .add_local_python_source("backend")
)

_WHISPER_CACHE: dict[str, object] = {}
_BGE_CACHE: dict[str, object] = {}
_VISION_CACHE: dict[str, Any] = {}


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
        label=f"Embed batch {batch_index} ({len(texts)} items)",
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
    image=vision_l4_gpu_image,
    gpu="L4",
    min_containers=0,
    timeout=900,
    secrets=_SECRETS,
)
def analyze_frames_l4_gpu(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Run Qwen2.5-VL-7B (4-bit) + SigLIP-base-patch16-384 over a batch of WebP frames."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import (
        AutoModel,
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2_5_VLForConditionalGeneration,
    )

    from backend.config import get_settings
    from backend.pipeline.tracer import claim_cold_start_ms, current_worker_id, sync_worker_span
    from backend.pipeline.vision import build_vlm_prompt, parse_vlm_structured_json
    from backend.storage.r2 import R2Presigner

    settings = get_settings()
    vlm_name = str(payload.get("vlm_model_name") or settings.vlm_model_name)
    siglip_name = str(payload.get("siglip_model_name") or settings.siglip_model_name)
    batch_index = int(payload.get("batch_index", 0))
    frames_meta: list[dict[str, Any]] = list(payload["frames"])
    job_id = UUID(str(payload["job_id"]))
    workspace_id = UUID(str(payload["workspace_id"]))
    job_started_at = datetime.fromisoformat(str(payload["job_started_at"]))

    cold_ms = 0
    cache_key = f"{vlm_name}|{siglip_name}"
    bundle = _VISION_CACHE.get(cache_key)
    if bundle is None:
        t0 = time.perf_counter()
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_name,
            quantization_config=bnb_config,
            device_map="auto",
        )
        vlm_processor = AutoProcessor.from_pretrained(vlm_name)
        siglip_processor = AutoProcessor.from_pretrained(siglip_name)
        siglip_model = AutoModel.from_pretrained(
            siglip_name,
            torch_dtype=torch.float16,
        ).to("cuda")
        siglip_model.eval()
        load_ms = int((time.perf_counter() - t0) * 1000.0)
        cold_ms = claim_cold_start_ms(load_ms)
        bundle = (vlm_model, vlm_processor, siglip_model, siglip_processor)
        _VISION_CACHE[cache_key] = bundle

    vlm_model, vlm_processor, siglip_model, siglip_processor = bundle
    worker_id = current_worker_id("vision-l4")
    storage = R2Presigner(settings)
    prompt_text = build_vlm_prompt()

    outputs: list[dict[str, Any]] = []
    non_speaker_positions: list[int] = []
    non_speaker_images: list[Any] = []

    with sync_worker_span(
        settings.database_url,
        job_id=job_id,
        workspace_id=workspace_id,
        job_started_at=job_started_at,
        stage="FANOUT_EXTRACT",
        label=f"Qwen2.5-VL + SigLIP batch {batch_index} ({len(frames_meta)} frames)",
        hardware_tier="GPU_L4",
        worker_id=worker_id,
        cold_start_ms=cold_ms,
    ):
        with tempfile.TemporaryDirectory(prefix="cr_frames_") as tmp:
            tmp_path = Path(tmp)
            for idx, meta in enumerate(frames_meta):
                local_img = tmp_path / f"frame_{idx:03d}.webp"
                source = str(meta.get("r2_key") or meta.get("frame_url"))
                storage.download_to_path(source, local_img)
                pil_img = Image.open(local_img).convert("RGB")

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pil_img},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
                chat_text = vlm_processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = vlm_processor(
                    text=[chat_text],
                    images=[pil_img],
                    padding=True,
                    return_tensors="pt",
                ).to(vlm_model.device)

                with torch.inference_mode():
                    generated_ids = vlm_model.generate(
                        **inputs,
                        max_new_tokens=320,
                        do_sample=False,
                    )
                trimmed = [
                    out_ids[len(in_ids) :]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids, strict=True)
                ]
                raw_reply = vlm_processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
                parsed = parse_vlm_structured_json(str(raw_reply))

                outputs.append(
                    {
                        "frame_type": parsed.frame_type,
                        "caption": parsed.caption,
                        "ocr_text": parsed.ocr_text,
                        "detected_symbols": parsed.detected_symbols,
                        "detected_files": parsed.detected_files,
                        "visual_embedding": None,
                    }
                )
                if parsed.frame_type != "speaker":
                    non_speaker_positions.append(idx)
                    non_speaker_images.append(pil_img)

            # Compute 768-dim L2-normalized SigLIP visual embeddings for non-speaker frames.
            if non_speaker_images:
                sig_inputs = siglip_processor(
                    images=non_speaker_images,
                    return_tensors="pt",
                ).to("cuda")
                with torch.inference_mode():
                    img_features = siglip_model.get_image_features(**sig_inputs)
                matrix = np.asarray(img_features.float().cpu().numpy(), dtype=np.float32)
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms = np.where(norms == 0.0, 1.0, norms)
                normalized = matrix / norms
                for pos, vec in zip(non_speaker_positions, normalized, strict=True):
                    outputs[pos]["visual_embedding"] = vec.tolist()

    return outputs


@app.function(
    image=orchestrator_image,
    cpu=2.0,
    memory=2048,
    min_containers=0,
    timeout=900,
    secrets=_SECRETS,
)
async def ingest_workspace_job(workspace_id_str: str, job_id_str: str) -> dict[str, Any]:
    """Orchestrate concurrent Branch A (audio/chapters) and Branch B (keyframes/VLM/SigLIP)."""
    from backend.config import get_settings
    from backend.db.pool import DatabasePoolManager
    from backend.db.repository import WorkspaceRepository
    from backend.pipeline.audio import ChunkTranscriptResult, TimedWord
    from backend.pipeline.orchestrator import ChunkDispatchItem, run_workspace_ingestion
    from backend.pipeline.tracer import JobTracer
    from backend.pipeline.vision import ExtractedKeyframe, VLMFrameAnalysis, normalize_frame_type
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

    async def _modal_analyze_frames(
        keyframes: Sequence[ExtractedKeyframe],
        tracer: JobTracer,
        cfg: Any,
    ) -> list[VLMFrameAnalysis]:
        batch_size = max(1, int(cfg.vision_batch_size))
        batches = [
            list(keyframes[i : i + batch_size]) for i in range(0, len(keyframes), batch_size)
        ]
        spawned_calls = []
        for idx, batch in enumerate(batches):
            payload = {
                "batch_index": idx,
                "vlm_model_name": cfg.vlm_model_name,
                "siglip_model_name": cfg.siglip_model_name,
                "frames": [
                    {
                        "r2_key": kf.r2_key,
                        "frame_url": kf.frame_url,
                        "timestamp_sec": kf.timestamp_sec,
                    }
                    for kf in batch
                ],
                "job_id": str(tracer.job_id),
                "workspace_id": str(tracer.workspace_id),
                "job_started_at": tracer.job_started_at.astimezone(UTC).isoformat(),
            }
            spawned_calls.append(await analyze_frames_l4_gpu.spawn.aio(payload))

        batch_results = await asyncio.gather(*(call.get.aio() for call in spawned_calls))
        analyses: list[VLMFrameAnalysis] = []
        for batch_out in batch_results:
            for item in batch_out:
                analyses.append(
                    VLMFrameAnalysis(
                        frame_type=normalize_frame_type(item.get("frame_type")),
                        caption=str(item.get("caption") or ""),
                        ocr_text=str(item.get("ocr_text") or ""),
                        detected_symbols=list(item.get("detected_symbols") or []),
                        detected_files=list(item.get("detected_files") or []),
                        visual_embedding=(
                            list(item["visual_embedding"])
                            if item.get("visual_embedding") is not None
                            else None
                        ),
                    )
                )
        return analyses

    try:
        return await run_workspace_ingestion(
            repository=repository,
            settings=settings,
            storage=storage,
            workspace_id=workspace_id,
            job_id=job_id,
            transcribe_chunks_fn=_modal_transcribe,
            embed_texts_fn=_modal_embed,
            analyze_frames_fn=_modal_analyze_frames,
        )
    finally:
        await pool.close()


@app.function(
    image=orchestrator_image,
    cpu=2.0,
    memory=2048,
    min_containers=0,
    timeout=600,
    secrets=_SECRETS,
)
async def attach_companion_job(
    workspace_id_str: str,
    job_id_str: str,
    source_id_str: str,
) -> dict[str, Any]:
    """Attach & align a PDF or GitHub companion without re-running Whisper or VLM."""
    from backend.config import get_settings
    from backend.db.pool import DatabasePoolManager
    from backend.db.repository import WorkspaceRepository
    from backend.pipeline.orchestrator import run_attach_companion_ingestion
    from backend.pipeline.tracer import JobTracer
    from backend.storage.s3 import S3ObjectStorage

    settings = get_settings()
    pool = DatabasePoolManager()
    await pool.open(settings.database_url)
    repository = WorkspaceRepository(pool)
    storage = S3ObjectStorage(settings)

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
        return await run_attach_companion_ingestion(
            repository=repository,
            settings=settings,
            storage=storage,
            workspace_id=UUID(workspace_id_str),
            job_id=UUID(job_id_str),
            source_id=UUID(source_id_str),
            embed_texts_fn=_modal_embed,
        )
    finally:
        await pool.close()


@app.function(
    image=api_image,
    cpu=4.0,
    memory=4096,
    region="ap-southeast",
    min_containers=0,
    scaledown_window=60,
    secrets=_SECRETS,
)
@modal.concurrent(max_inputs=50, target_inputs=10)
@modal.asgi_app()
def fastapi_app() -> object:
    """Serve the CrossRef FastAPI gateway on a CPU container with 60s scaledown."""
    from backend.main import create_app

    async def _spawn_modal_job(workspace_id: UUID, job_id: UUID) -> None:
        await ingest_workspace_job.spawn.aio(str(workspace_id), str(job_id))

    async def _spawn_companion_job(workspace_id: UUID, job_id: UUID, source_id: UUID) -> None:
        await attach_companion_job.spawn.aio(str(workspace_id), str(job_id), str(source_id))

    return create_app(
        job_dispatcher=_spawn_modal_job,
        companion_dispatcher=_spawn_companion_job,
    )
