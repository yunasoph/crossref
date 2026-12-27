"""Phase 2 pipeline unit and integration tests (audio, chapters, tracer, SSE, trace API)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from httpx import AsyncClient

from backend.config import Settings
from backend.pipeline import audio, chapters, embedder, orchestrator, tracer
from backend.pipeline.audio import (
    AcquiredMedia,
    ChunkTranscriptResult,
    TimedWord,
    TranscriptSegmentDraft,
    build_sentence_snapped_segments,
    deduplicate_chunk_overlaps,
    extract_youtube_video_id,
    plan_audio_chunks,
)
from backend.pipeline.chapters import detect_semantic_chapters
from backend.pipeline.embedder import BGE_EMBEDDING_DIM, format_pgvector
from backend.pipeline.orchestrator import ChunkDispatchItem, run_workspace_ingestion
from backend.pipeline.tracer import JobTracer, compute_peak_workers, compute_trace_summary
from backend.storage.r2 import R2Presigner
from backend.tests.conftest import FakeWorkspaceRepository


def _unit_vec(seed: int, dim: int = BGE_EMBEDDING_DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def test_plan_audio_chunks_5min_overlap_and_sliver() -> None:
    specs = plan_audio_chunks(602.0, chunk_sec=300.0, overlap_sec=5.0)
    assert len(specs) == 2
    assert specs[0].start_sec == 0.0
    assert specs[0].core_end_sec == 300.0
    assert specs[0].end_sec == 305.0
    # 2s trailing sliver should be absorbed into chunk 1.
    assert specs[1].start_sec == 300.0
    assert specs[1].end_sec == 602.0

    three = plan_audio_chunks(900.0, chunk_sec=300.0, overlap_sec=5.0)
    assert len(three) == 3
    assert three[2].start_sec == 600.0
    assert three[2].end_sec == 900.0


def test_deduplicate_chunk_overlaps_removes_seam_duplicates() -> None:
    chunk0 = ChunkTranscriptResult(
        chunk_index=0,
        start_sec=0.0,
        end_sec=305.0,
        core_end_sec=300.0,
        words=[
            TimedWord("We", 299.0, 299.3),
            TimedWord("now", 299.4, 299.7),
            TimedWord("add", 299.8, 300.1),
            TimedWord("a", 300.2, 300.4),
            TimedWord("token", 301.0, 301.5),
            TimedWord("bucket", 301.6, 302.1),
            TimedWord("limiter.", 302.2, 302.8),
        ],
    )
    chunk1 = ChunkTranscriptResult(
        chunk_index=1,
        start_sec=300.0,
        end_sec=600.0,
        core_end_sec=600.0,
        words=[
            TimedWord("token", 301.05, 301.55),
            TimedWord("bucket", 301.65, 302.15),
            TimedWord("limiter.", 302.25, 302.85),
            TimedWord("Each", 303.0, 303.4),
            TimedWord("request", 303.5, 304.0),
            TimedWord("spends", 304.1, 304.5),
        ],
    )

    stitched = deduplicate_chunk_overlaps([chunk1, chunk0], overlap_sec=5.0)
    tokens = [w.word for w in stitched]
    assert tokens == [
        "We",
        "now",
        "add",
        "a",
        "token",
        "bucket",
        "limiter.",
        "Each",
        "request",
        "spends",
    ]


def test_build_sentence_snapped_segments_25_to_45s() -> None:
    words: list[TimedWord] = []
    t = 0.0
    for sentence_idx in range(12):
        for w_idx in range(18):
            token = f"word{w_idx}" if w_idx < 17 else f"end{sentence_idx}."
            words.append(TimedWord(token, t, t + 0.45))
            t += 0.55

    segments = build_sentence_snapped_segments(words, min_sec=25.0, target_sec=35.0, max_sec=45.0)
    assert len(segments) >= 2
    for seg in segments[:-1]:
        dur = seg.end_sec - seg.start_sec
        assert 25.0 <= dur <= 45.0
        assert seg.text.endswith(".")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://example.com/not-youtube", None),
    ],
)
def test_extract_youtube_video_id(url: str, expected: str | None) -> None:
    assert extract_youtube_video_id(url) == expected


def test_detect_semantic_chapters_splits_distinct_topics() -> None:
    base_a = np.asarray(_unit_vec(101), dtype=np.float32)
    base_b = np.asarray(_unit_vec(202), dtype=np.float32)

    segments: list[TranscriptSegmentDraft] = []
    embeddings: list[list[float]] = []

    for i in range(6):
        is_first = i < 3
        topic_text = (
            "Token bucket rate limiting protects API servers from traffic bursts and 429 retries."
            if is_first
            else "Circuit breakers fail fast after repeated timeouts to isolate unhealthy services."
        )
        segments.append(
            TranscriptSegmentDraft(
                segment_index=i,
                start_sec=i * 35.0,
                end_sec=(i + 1) * 35.0,
                text=topic_text,
            )
        )
        base = base_a if is_first else base_b
        noise = np.asarray(_unit_vec(1000 + i), dtype=np.float32) * 0.05
        vec = base + noise
        vec /= np.linalg.norm(vec)
        embeddings.append([float(x) for x in vec])

    detected = detect_semantic_chapters(segments, embeddings, window_size=2, min_chapter_sec=75.0)
    assert len(detected) == 2
    assert detected[0].start_sec == 0.0
    assert detected[1].segment_indices[0] == 3
    assert detected[0].title and detected[1].title
    assert detected[0].summary and detected[1].summary
    assert detected[0].key_concepts and detected[1].key_concepts
    assert detected[0].color_hex != detected[1].color_hex


def test_compute_peak_workers_and_summary() -> None:
    spans = [
        {
            "stage": "FANOUT_EXTRACT",
            "hardware_tier": "GPU_T4",
            "start_offset_ms": 1000,
            "end_offset_ms": 6000,
        },
        {
            "stage": "FANOUT_EXTRACT",
            "hardware_tier": "GPU_T4",
            "start_offset_ms": 1200,
            "end_offset_ms": 6200,
        },
        {
            "stage": "FANOUT_EXTRACT",
            "hardware_tier": "GPU_T4",
            "start_offset_ms": 1100,
            "end_offset_ms": 6100,
        },
        {
            "stage": "FANOUT_EXTRACT",
            "hardware_tier": "GPU_T4",
            "start_offset_ms": 1300,
            "end_offset_ms": 6300,
        },
        {
            "stage": "EMBEDDING",
            "hardware_tier": "GPU_T4",
            "start_offset_ms": 6300,
            "end_offset_ms": 7300,
        },
    ]
    assert compute_peak_workers(spans) == 4
    summary = compute_trace_summary(spans, wall_clock_ms=7300)
    assert summary["cumulative_compute_ms"] == 21000
    assert summary["parallel_speedup_ratio"] > 2.5
    assert summary["estimated_cost_usd"] > 0.0


def test_format_pgvector_validates_dim_and_finiteness() -> None:
    vec = _unit_vec(7)
    literal = format_pgvector(vec)
    assert literal.startswith("[") and literal.endswith("]")
    assert len(literal[1:-1].split(",")) == BGE_EMBEDDING_DIM

    with pytest.raises(ValueError, match="Expected 768-dim"):
        format_pgvector([0.1, 0.2])

    bad = list(vec)
    bad[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        format_pgvector(bad)


async def test_orchestrator_trace_api_and_sse_stream(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
    configured_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Create workspace via API and confirm dispatcher hook ran.
    create_res = await client.post(
        "/api/v1/workspaces",
        json={
            "title": "Rate Limiter Deep Dive",
            "video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        },
    )
    assert create_res.status_code == 202
    created = create_res.json()
    ws_id = fake_repo._workspaces["rate-limiter-deep-dive"]["id"]
    job_id = fake_repo._workspaces["rate-limiter-deep-dive"]["latest_job"]["id"]
    assert fake_repo.dispatched_jobs == [(ws_id, job_id)]
    assert created["job_id"] == str(job_id)

    # Stub media acquisition, ffmpeg slicing, and R2 upload for fast deterministic execution.
    fake_audio = tmp_path / "audio.mp3"
    fake_audio.write_bytes(b"fake-audio")

    def _fake_acquire(**_kwargs: Any) -> AcquiredMedia:
        return AcquiredMedia(tier="ytdlp", duration_sec=600.0, audio_path=fake_audio)

    def _fake_slice(_path: Path, specs: Sequence[Any], out_dir: Path) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        out: list[Path] = []
        for s in specs:
            p = out_dir / f"chunk_{s.chunk_index:03d}.mp3"
            p.write_bytes(b"chunk")
            out.append(p)
        return out

    storage = R2Presigner(configured_settings)
    monkeypatch.setattr(orchestrator, "acquire_media", _fake_acquire)
    monkeypatch.setattr(orchestrator, "slice_audio_chunks", _fake_slice)
    monkeypatch.setattr(storage, "upload_file", lambda _p, key, _ct="audio/mpeg": key)
    monkeypatch.setattr(storage, "delete_prefix", lambda _prefix: 2)

    async def _fake_transcribe(
        items: Sequence[ChunkDispatchItem],
        job_tracer: JobTracer,
        _cfg: Settings,
    ) -> list[ChunkTranscriptResult]:
        async def _one(item: ChunkDispatchItem) -> ChunkTranscriptResult:
            async with job_tracer.span(
                "FANOUT_EXTRACT",
                f"GPU chunk {item.spec.chunk_index}",
                hardware_tier="GPU_T4",
                worker_id=f"t4-{item.spec.chunk_index}",
            ):
                await asyncio.sleep(0.02)
                words: list[TimedWord] = []
                t = item.spec.start_sec
                for i in range(180):
                    token = (
                        f"limiter{i}." if item.spec.chunk_index == 0 else f"breaker{i}."
                    ) if i % 15 == 14 else f"word{i}"
                    words.append(TimedWord(token, t, t + 0.5))
                    t += 0.65
                return ChunkTranscriptResult(
                    chunk_index=item.spec.chunk_index,
                    start_sec=item.spec.start_sec,
                    end_sec=item.spec.end_sec,
                    core_end_sec=item.spec.core_end_sec,
                    words=words,
                    worker_id=f"t4-{item.spec.chunk_index}",
                )

        return list(await asyncio.gather(*(_one(it) for it in items)))

    async def _fake_embed(
        texts: Sequence[str],
        job_tracer: JobTracer,
        _cfg: Settings,
    ) -> list[list[float]]:
        async with job_tracer.span(
            "EMBEDDING",
            f"Embed {len(texts)} segments",
            hardware_tier="GPU_T4",
            worker_id="bge-t4-0",
        ):
            out: list[list[float]] = []
            for idx in range(len(texts)):
                base = _unit_vec(10 if idx < len(texts) // 2 else 99)
                out.append(base)
            return out

    result = await run_workspace_ingestion(
        repository=fake_repo,
        settings=configured_settings,
        storage=storage,
        workspace_id=ws_id,
        job_id=job_id,
        transcribe_chunks_fn=_fake_transcribe,
        embed_texts_fn=_fake_embed,
    )
    assert result["status"] == "READY"
    assert result["segments_count"] > 0
    assert result["chapters_count"] >= 1
    assert result["peak_worker_count"] >= 2

    # Inspect /api/v1/workspaces/{slug}/trace
    trace_res = await client.get("/api/v1/workspaces/rate-limiter-deep-dive/trace")
    assert trace_res.status_code == 200
    trace = trace_res.json()
    assert trace["job_status"] == "READY"
    assert trace["workspace_status"] == "READY"
    assert trace["counts"]["video_segments"] == result["segments_count"]
    assert trace["peak_worker_count"] >= 2
    assert len(trace["spans"]) >= 4
    assert any(s["hardware_tier"] == "GPU_T4" for s in trace["spans"])

    # Stream /api/v1/jobs/{job_id}/events SSE and confirm progress + span + complete events.
    sse_res = await client.get(f"/api/v1/jobs/{job_id}/events?poll_interval_sec=0.05")
    assert sse_res.status_code == 200
    assert "text/event-stream" in sse_res.headers["content-type"]
    body = sse_res.text
    assert "event: progress" in body
    assert "event: span" in body
    assert "event: complete" in body

    # Unknown job returns 404.
    missing = await client.get(f"/api/v1/jobs/{uuid4()}/events")
    assert missing.status_code == 404


async def test_orchestrator_failure_marks_job_failed(
    fake_repo: FakeWorkspaceRepository,
    configured_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, job_id = await fake_repo.create_workspace_with_job(
        title="Broken Talk",
        description=None,
        requested_slug="broken-talk",
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        companions=[],
    )

    def _fail_acquire(**_kwargs: Any) -> AcquiredMedia:
        raise audio.MediaAcquisitionError("All tiers failed")

    monkeypatch.setattr(orchestrator, "acquire_media", _fail_acquire)
    storage = R2Presigner(configured_settings)

    with pytest.raises(audio.MediaAcquisitionError):
        await run_workspace_ingestion(
            repository=fake_repo,
            settings=configured_settings,
            storage=storage,
            workspace_id=ws["id"],
            job_id=job_id,
        )

    job = await fake_repo.get_job(job_id)
    assert job is not None
    assert job["status"] == "FAILED"
    assert "All tiers failed" in str(job["error_message"])
    assert ws["status"] == "FAILED"


def test_unused_imports_guard() -> None:
    assert hasattr(chapters, "detect_semantic_chapters")
    assert hasattr(embedder, "embed_texts_onnx")
    assert hasattr(tracer, "sync_worker_span")
