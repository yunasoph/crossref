"""End-to-end Phase 2 & 3 workspace ingestion orchestrator (concurrent Audio + Vision)."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from backend.config import Settings
from backend.pipeline.audio import (
    AudioChunkSpec,
    ChunkTranscriptResult,
    MediaAcquisitionError,
    TimedWord,
    TranscriptSegmentDraft,
    acquire_media,
    build_sentence_snapped_segments,
    deduplicate_chunk_overlaps,
    plan_audio_chunks,
    slice_audio_chunks,
)
from backend.pipeline.chapters import detect_semantic_chapters
from backend.pipeline.embedder import embed_texts_onnx, format_pgvector
from backend.pipeline.tracer import (
    JobTracer,
    claim_cold_start_ms,
    compute_trace_summary,
    current_worker_id,
)
from backend.pipeline.vision import (
    SIGLIP_EMBEDDING_DIM,
    ExtractedKeyframe,
    VLMFrameAnalysis,
    compose_frame_embedding_text,
    extract_and_upload_keyframes,
)
from backend.storage.r2 import R2Presigner


@dataclass(frozen=True)
class ChunkDispatchItem:
    spec: AudioChunkSpec
    local_path: Path | None
    r2_key: str | None


TranscribeChunksFn = Callable[
    [Sequence[ChunkDispatchItem], JobTracer, Settings],
    Awaitable[list[ChunkTranscriptResult]],
]

EmbedTextsFn = Callable[
    [Sequence[str], JobTracer, Settings],
    Awaitable[list[list[float]]],
]

AnalyzeFramesFn = Callable[
    [Sequence[ExtractedKeyframe], JobTracer, Settings],
    Awaitable[list[VLMFrameAnalysis]],
]


def _transcribe_chunk_local(
    item: ChunkDispatchItem,
    settings: Settings,
) -> ChunkTranscriptResult:
    """Local CPU/GPU faster-whisper worker fallback when Modal isn't deployed."""
    if item.local_path is None:
        raise MediaAcquisitionError(f"Chunk {item.spec.chunk_index} has no local audio file.")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise MediaAcquisitionError(
            "Local transcription requires 'faster-whisper'. "
            "Run via Modal GPU workers (`modal serve backend/modal_app.py`) "
            "or install faster-whisper locally."
        ) from exc

    import time

    started = time.perf_counter()
    model = WhisperModel(settings.whisper_model_name, device="cpu", compute_type="int8")
    load_ms = int((time.perf_counter() - started) * 1000.0)
    cold_ms = claim_cold_start_ms(load_ms)

    segments, _ = model.transcribe(
        str(item.local_path),
        word_timestamps=True,
        vad_filter=True,
    )
    words: list[TimedWord] = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            token = str(w.word).strip()
            if token:
                words.append(
                    TimedWord(
                        word=token,
                        start_sec=item.spec.start_sec + float(w.start),
                        end_sec=item.spec.start_sec + float(w.end),
                    )
                )

    return ChunkTranscriptResult(
        chunk_index=item.spec.chunk_index,
        start_sec=item.spec.start_sec,
        end_sec=item.spec.end_sec,
        core_end_sec=item.spec.core_end_sec,
        words=words,
        worker_id=current_worker_id("whisper-local"),
        cold_start_ms=cold_ms,
    )


async def default_local_transcribe(
    items: Sequence[ChunkDispatchItem],
    tracer: JobTracer,
    settings: Settings,
) -> list[ChunkTranscriptResult]:
    """Fan out local chunk transcriptions concurrently across a bounded thread pool."""
    if not items:
        return []
    loop = asyncio.get_running_loop()
    max_workers = min(4, len(items))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:

        async def _run_one(item: ChunkDispatchItem) -> ChunkTranscriptResult:
            label = f"Transcribe chunk {item.spec.chunk_index} ({int(item.spec.start_sec)}s)"
            async with tracer.span("FANOUT_EXTRACT", label, hardware_tier="CPU"):
                return await loop.run_in_executor(pool, _transcribe_chunk_local, item, settings)

        results = await asyncio.gather(*(_run_one(item) for item in items))
    return list(results)


async def default_local_embed(
    texts: Sequence[str],
    tracer: JobTracer,
    settings: Settings,
) -> list[list[float]]:
    """Batch-embed texts via fastembed ONNX on CPU while recording a trace span."""
    if not texts:
        return []
    loop = asyncio.get_running_loop()
    async with tracer.span(
        "EMBEDDING",
        f"Embed {len(texts)} items (BGE-base ONNX)",
        hardware_tier="CPU",
    ):
        vectors, _cold_ms = await loop.run_in_executor(
            None,
            lambda: embed_texts_onnx(texts, model_name=settings.bge_model_name),
        )
    return vectors


async def default_local_analyze_frames(
    keyframes: Sequence[ExtractedKeyframe],
    tracer: JobTracer,
    _settings: Settings,
) -> list[VLMFrameAnalysis]:
    """Local dev fallback returning basic metadata when L4 GPU workers are unavailable."""
    if not keyframes:
        return []
    async with tracer.span(
        "FANOUT_EXTRACT",
        f"Analyze {len(keyframes)} keyframes (local metadata fallback)",
        hardware_tier="CPU",
    ):
        return [
            VLMFrameAnalysis(
                frame_type="slide",
                caption=f"Keyframe captured at {kf.timestamp_sec:.1f}s.",
                ocr_text="",
                detected_symbols=[],
                detected_files=[],
                visual_embedding=None,
            )
            for kf in keyframes
        ]


def _build_segment_rows(
    segments: Sequence[TranscriptSegmentDraft],
    embeddings: Sequence[Sequence[float]],
    chapter_map: dict[int, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seg, emb in zip(segments, embeddings, strict=True):
        rows.append(
            {
                "segment_index": seg.segment_index,
                "chapter_index": chapter_map.get(seg.segment_index),
                "start_sec": seg.start_sec,
                "end_sec": seg.end_sec,
                "text": seg.text,
                "embedding_literal": format_pgvector(emb),
            }
        )
    return rows


def _build_visual_frame_rows(
    keyframes: Sequence[ExtractedKeyframe],
    analyses: Sequence[VLMFrameAnalysis],
    text_embeddings: Sequence[Sequence[float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for kf, analysis, text_emb in zip(keyframes, analyses, text_embeddings, strict=True):
        vis_literal: str | None = None
        if analysis.frame_type != "speaker" and analysis.visual_embedding is not None:
            vis_literal = format_pgvector(analysis.visual_embedding, SIGLIP_EMBEDDING_DIM)
        rows.append(
            {
                "timestamp_sec": kf.timestamp_sec,
                "frame_url": kf.frame_url,
                "frame_type": analysis.frame_type,
                "caption": analysis.caption,
                "ocr_text": analysis.ocr_text,
                "detected_symbols": list(analysis.detected_symbols),
                "detected_files": list(analysis.detected_files),
                "text_embedding_literal": format_pgvector(text_emb),
                "visual_embedding_literal": vis_literal,
            }
        )
    return rows


async def run_workspace_ingestion(
    *,
    repository: Any,
    settings: Settings,
    storage: R2Presigner,
    workspace_id: UUID,
    job_id: UUID,
    transcribe_chunks_fn: TranscribeChunksFn | None = None,
    embed_texts_fn: EmbedTextsFn | None = None,
    analyze_frames_fn: AnalyzeFramesFn | None = None,
) -> dict[str, Any]:
    """Execute Phase 2 & 3 ingestion with concurrent Branch A (audio) and Branch B (vision)."""
    started_at = datetime.now(UTC)
    tracer = JobTracer(repository, job_id, workspace_id, job_started_at=started_at)
    transcriber = transcribe_chunks_fn or default_local_transcribe
    embedder = embed_texts_fn or default_local_embed
    frame_analyzer = analyze_frames_fn or default_local_analyze_frames

    work_dir = Path(tempfile.mkdtemp(prefix=f"crossref_{job_id.hex[:8]}_"))
    staging_prefix = f"staging/{workspace_id}/{job_id}/"
    r2_staged = False

    try:
        workspace = await repository.get_workspace_by_id(workspace_id)
        if workspace is None:
            raise RuntimeError(f"Workspace {workspace_id} does not exist.")

        # 1. ACQUIRING
        await repository.update_job_stage(
            job_id,
            status="ACQUIRING",
            progress_pct=5,
            detail="Acquiring media source",
            started_at=started_at,
            workspace_status="PROCESSING",
        )
        async with tracer.span("ACQUIRING", "Acquire media & prepare streams", hardware_tier="CPU"):
            acquired = await asyncio.to_thread(
                acquire_media,
                video_source_type=str(workspace["video_source_type"]),
                video_url=str(workspace["video_url"]),
                work_dir=work_dir,
                settings=settings,
                storage=storage,
            )

        await repository.update_job_stage(
            job_id,
            status="FANOUT_EXTRACT",
            progress_pct=20,
            detail="Running parallel audio and visual frame branches",
        )

        # 2. BRANCH A (Audio -> Whisper fan-out -> BGE -> Auto-Chapters)
        async def _run_branch_a() -> tuple[int, int]:
            nonlocal r2_staged
            if acquired.tier == "youtube_captions":
                async with tracer.span(
                    "FANOUT_EXTRACT",
                    "Normalize caption fallback words",
                    hardware_tier="CPU",
                ):
                    segments = build_sentence_snapped_segments(acquired.fallback_words)
            else:
                dispatch_items: list[ChunkDispatchItem] = []
                if acquired.audio_path is not None:
                    specs = plan_audio_chunks(
                        acquired.duration_sec,
                        chunk_sec=settings.audio_chunk_sec,
                        overlap_sec=settings.audio_overlap_sec,
                    )
                    chunk_dir = work_dir / "chunks"
                    chunk_paths = await asyncio.to_thread(
                        slice_audio_chunks,
                        acquired.audio_path,
                        specs,
                        chunk_dir,
                    )
                    for spec, path in zip(specs, chunk_paths, strict=True):
                        r2_key: str | None = None
                        if settings.r2_configured:
                            r2_key = f"{staging_prefix}chunk_{spec.chunk_index:03d}.mp3"
                            await asyncio.to_thread(storage.upload_file, path, r2_key, "audio/mpeg")
                            r2_staged = True
                        dispatch_items.append(
                            ChunkDispatchItem(spec=spec, local_path=path, r2_key=r2_key)
                        )

                chunk_results = await transcriber(dispatch_items, tracer, settings)
                all_words = deduplicate_chunk_overlaps(
                    chunk_results,
                    overlap_sec=settings.audio_overlap_sec,
                )
                segments = build_sentence_snapped_segments(all_words)

            if not segments:
                raise MediaAcquisitionError("Transcription produced zero text segments.")

            await repository.update_job_stage(
                job_id,
                status="EMBEDDING",
                progress_pct=62,
                detail=f"Embedding {len(segments)} transcript segments",
            )
            embeddings = await embedder([seg.text for seg in segments], tracer, settings)

            async with tracer.span(
                "EMBEDDING",
                "Detect semantic chapters & persist segments",
                hardware_tier="CPU",
            ):
                chapters = detect_semantic_chapters(segments, embeddings)
                chapter_map: dict[int, int] = {}
                chapter_rows: list[dict[str, Any]] = []
                heatmap_color_map: dict[str, str] = {}

                for ch in chapters:
                    heatmap_color_map[f"chapter:{ch.chapter_index}"] = ch.color_hex
                    chapter_rows.append(
                        {
                            "chapter_index": ch.chapter_index,
                            "title": ch.title,
                            "summary": ch.summary,
                            "start_sec": ch.start_sec,
                            "end_sec": ch.end_sec,
                            "key_concepts": ch.key_concepts,
                        }
                    )
                    for seg_idx in ch.segment_indices:
                        chapter_map[seg_idx] = ch.chapter_index

                segment_rows = _build_segment_rows(segments, embeddings, chapter_map)
                await repository.save_chapters_and_segments(
                    workspace_id,
                    duration_sec=int(round(acquired.duration_sec)),
                    heatmap_color_map=heatmap_color_map,
                    chapters=chapter_rows,
                    segments=segment_rows,
                )
            return len(chapter_rows), len(segment_rows)

        # 3. BRANCH B (Scene keyframes -> pHash dedup -> WebP R2 -> Qwen2.5-VL + SigLIP -> BGE)
        async def _run_branch_b() -> int:
            if acquired.video_path is None:
                async with tracer.span(
                    "FANOUT_EXTRACT",
                    "Visual extraction skipped (no video stream)",
                    hardware_tier="CPU",
                ):
                    return 0

            async with tracer.span(
                "FANOUT_EXTRACT",
                "Detect scenes, pHash dedup & upload WebP keyframes",
                hardware_tier="CPU",
            ):
                keyframes = await asyncio.to_thread(
                    extract_and_upload_keyframes,
                    video_path=acquired.video_path,
                    duration_sec=acquired.duration_sec,
                    workspace_id=workspace_id,
                    work_dir=work_dir,
                    settings=settings,
                    storage=storage,
                )

            if not keyframes:
                return 0

            analyses = await frame_analyzer(keyframes, tracer, settings)
            embed_inputs = [compose_frame_embedding_text(a) for a in analyses]
            text_embeddings = await embedder(embed_inputs, tracer, settings)

            async with tracer.span(
                "EMBEDDING",
                f"Persist {len(keyframes)} visual frames",
                hardware_tier="CPU",
            ):
                frame_rows = _build_visual_frame_rows(keyframes, analyses, text_embeddings)
                return int(await repository.save_visual_frames(workspace_id, frame_rows))

        (chapters_count, segments_count), frames_count = await asyncio.gather(
            _run_branch_a(),
            _run_branch_b(),
        )

        # 4. FINALIZE READY
        completed_at = datetime.now(UTC)
        wall_ms = max(1, int((completed_at - started_at).total_seconds() * 1000.0))
        spans = await repository.list_trace_spans(job_id)
        summary = compute_trace_summary(spans, wall_clock_ms=wall_ms)

        await repository.finalize_job_ready(
            job_id,
            workspace_id,
            video_segments_count=segments_count,
            visual_frames_count=frames_count,
            peak_worker_count=int(summary["peak_worker_count"]),
            wall_clock_ms=int(summary["wall_clock_ms"]),
            cumulative_compute_ms=int(summary["cumulative_compute_ms"]),
            estimated_cost_usd=float(summary["estimated_cost_usd"]),
            completed_at=completed_at,
        )
        return {
            "status": "READY",
            "tier": acquired.tier,
            "chapters_count": chapters_count,
            "segments_count": segments_count,
            "visual_frames_count": frames_count,
            **summary,
        }
    except Exception as exc:
        failed_at = datetime.now(UTC)
        wall_ms = max(0, int((failed_at - started_at).total_seconds() * 1000.0))
        await repository.finalize_job_failed(
            job_id,
            workspace_id,
            error_message=str(exc),
            wall_clock_ms=wall_ms,
            completed_at=failed_at,
        )
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if r2_staged:
            try:
                await asyncio.to_thread(storage.delete_prefix, staging_prefix)
            except Exception:
                pass


_BACKGROUND_TASKS: set[asyncio.Task[object]] = set()


def build_default_dispatcher(
    repository: Any,
    settings: Settings,
    storage: R2Presigner,
) -> Callable[[UUID, UUID], Awaitable[None]]:
    """Build job dispatcher honoring PIPELINE_DISPATCH_MODE (auto/modal/local/disabled)."""

    async def _dispatch(workspace_id: UUID, job_id: UUID) -> None:
        mode = settings.pipeline_dispatch_mode
        if mode == "disabled":
            return

        if mode in {"auto", "modal"}:
            try:
                import modal

                fn = modal.Function.from_name("crossref", "ingest_workspace_job")
                await fn.spawn.aio(str(workspace_id), str(job_id))
                return
            except Exception:
                if mode == "modal":
                    raise

        async def _run_local() -> None:
            try:
                await run_workspace_ingestion(
                    repository=repository,
                    settings=settings,
                    storage=storage,
                    workspace_id=workspace_id,
                    job_id=job_id,
                )
            except Exception:
                # Failure state is already recorded on the job/workspace rows.
                pass

        task: asyncio.Task[object] = asyncio.create_task(_run_local())
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)

    return _dispatch
