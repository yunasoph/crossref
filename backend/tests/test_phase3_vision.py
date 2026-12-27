"""Phase 3 tests: pHash dedup, WebP compression, VLM JSON parser, and concurrent Branch A/B."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from httpx import AsyncClient
from PIL import Image, ImageDraw

from backend.config import Settings
from backend.pipeline import orchestrator
from backend.pipeline.audio import (
    AcquiredMedia,
    ChunkTranscriptResult,
    TimedWord,
)
from backend.pipeline.embedder import BGE_EMBEDDING_DIM
from backend.pipeline.orchestrator import ChunkDispatchItem, run_workspace_ingestion
from backend.pipeline.tracer import JobTracer
from backend.pipeline.vision import (
    SIGLIP_EMBEDDING_DIM,
    CandidateFrame,
    ExtractedKeyframe,
    VLMFrameAnalysis,
    compose_frame_embedding_text,
    compress_keyframe_webp,
    deduplicate_and_cap_keyframes,
    parse_vlm_structured_json,
)
from backend.storage.r2 import R2Presigner
from backend.tests.conftest import FakeWorkspaceRepository


def _unit_vec(seed: int, dim: int = BGE_EMBEDDING_DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def _make_pattern_image(path: Path, pattern_idx: int, size: tuple[int, int] = (320, 180)) -> Path:
    img = Image.new("RGB", size, color=(20, 24, 42))
    draw = ImageDraw.Draw(img)
    w, h = size
    # Distinct geometric patterns yield large perceptual hash distances.
    mode = pattern_idx % 5
    if mode == 0:
        draw.rectangle([10, 10, w // 2, h - 10], fill=(240, 240, 240))
    elif mode == 1:
        draw.rectangle([w // 2, 10, w - 10, h - 10], fill=(250, 120, 40))
        draw.ellipse([20, 20, w // 3, h // 2], fill=(80, 160, 255))
    elif mode == 2:
        for y in range(0, h, 24):
            draw.rectangle([0, y, w, y + 10], fill=(230, 230, 230))
    elif mode == 3:
        draw.polygon([(w // 2, 10), (w - 15, h - 15), (15, h - 15)], fill=(70, 220, 150))
    else:
        for x in range(0, w, 32):
            draw.rectangle([x, 0, x + 14, h], fill=(180, 120, 255))
    if pattern_idx >= 5:
        # Add extra quadrant bar so >5 distinct images stay perceptually distinct.
        bx = (pattern_idx * 37) % (w - 60)
        by = (pattern_idx * 29) % (h - 50)
        draw.rectangle([bx, by, bx + 55, by + 45], fill=(255, 255, 80))
    img.save(path, format="PNG")
    return path


def test_parse_vlm_structured_json_variants_and_fallback() -> None:
    fenced = """```json
    {
      "frame_type": "diagram",
      "caption": "Distributed rate limiter architecture with Redis token bucket.",
      "ocr_text": "API Gateway -> Redis -> Postgres",
      "detected_symbols": ["RateLimiter", "tryAcquire", "ratelimiter"],
      "detected_files": ["src/limiter.py", "src/limiter.py", "api/routes.py"]
    }
    ```"""
    parsed = parse_vlm_structured_json(fenced)
    assert parsed.frame_type == "architecture_diagram"
    assert "Redis" in parsed.caption
    assert parsed.detected_symbols == ["RateLimiter", "tryAcquire"]
    assert parsed.detected_files == ["src/limiter.py", "api/routes.py"]

    assert parse_vlm_structured_json('{"frame_type":"ide","caption":"Code"}').frame_type == (
        "code_editor"
    )
    assert parse_vlm_structured_json('{"frame_type":"cli","caption":"Shell"}').frame_type == (
        "terminal"
    )
    assert parse_vlm_structured_json('{"frame_type":"math","caption":"Loss"}').frame_type == (
        "equation"
    )
    assert parse_vlm_structured_json('{"frame_type":"webcam","caption":"Host"}').frame_type == (
        "speaker"
    )
    assert parse_vlm_structured_json('{"frame_type":"unknown","caption":"Hi"}').frame_type == (
        "slide"
    )

    # Malformed output should never raise.
    fallback = parse_vlm_structured_json("Not valid JSON output from model")
    assert fallback.frame_type == "slide"
    assert "Not valid JSON" in fallback.caption


def test_compose_frame_embedding_text_appends_missing_metadata() -> None:
    analysis = VLMFrameAnalysis(
        frame_type="code_editor",
        caption="Token bucket implementation in Python.",
        ocr_text="class RateLimiter:\n  def try_acquire(self): ...",
        detected_symbols=["RateLimiter", "refill_tokens"],
        detected_files=["limiter.py"],
    )
    text = compose_frame_embedding_text(analysis)
    assert "Token bucket implementation" in text
    assert "class RateLimiter" in text
    assert "Files: limiter.py" in text
    assert "Symbols: refill_tokens" in text
    # Already present in ocr_text, shouldn't be duplicated in extra Symbols line.
    assert "Symbols: RateLimiter" not in text


def test_deduplicate_and_cap_keyframes(tmp_path: Path) -> None:
    a1 = _make_pattern_image(tmp_path / "a1.png", 0)
    # Near-duplicate of a1 (tiny single pixel tweak).
    a2 = tmp_path / "a2.png"
    with Image.open(a1) as img:
        copy = img.copy()
        copy.putpixel((0, 0), (255, 0, 0))
        copy.save(a2, format="PNG")
    b1 = _make_pattern_image(tmp_path / "b1.png", 1)
    c1 = _make_pattern_image(tmp_path / "c1.png", 2)

    kept = deduplicate_and_cap_keyframes(
        [
            CandidateFrame(0.0, a1),
            CandidateFrame(5.0, a2),
            CandidateFrame(12.0, b1),
            CandidateFrame(20.0, c1),
        ],
        duration_sec=120.0,
    )
    assert len(kept) == 3
    assert [c.timestamp_sec for c, _ in kept] == [0.0, 12.0, 20.0]

    # Uniform downsampling when exceeding cap.
    many_candidates = [
        CandidateFrame(float(i * 10), _make_pattern_image(tmp_path / f"p_{i}.png", i))
        for i in range(10)
    ]
    capped = deduplicate_and_cap_keyframes(
        many_candidates,
        duration_sec=600.0,
        max_keyframes_per_hour=60,
        max_keyframes_per_video=4,
    )
    assert len(capped) == 4
    assert capped[0][0].timestamp_sec == 0.0
    assert capped[-1][0].timestamp_sec == many_candidates[-1].timestamp_sec


def test_compress_keyframe_webp_downscales(tmp_path: Path) -> None:
    src = _make_pattern_image(tmp_path / "wide.png", 3, size=(1920, 1080))
    dest = tmp_path / "out.webp"
    compress_keyframe_webp(src, dest, max_width=1280, quality=80)
    assert dest.exists()
    with Image.open(dest) as img:
        assert img.format == "WEBP"
        assert img.width == 1280
        assert img.height == 720


async def test_concurrent_branch_a_and_b_and_frames_api(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
    configured_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    create_res = await client.post(
        "/api/v1/workspaces",
        json={
            "title": "System Design Walkthrough",
            "video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        },
    )
    assert create_res.status_code == 202
    ws_id = fake_repo._workspaces["system-design-walkthrough"]["id"]
    job_id = fake_repo._workspaces["system-design-walkthrough"]["latest_job"]["id"]

    fake_video = tmp_path / "video.mp4"
    fake_video.write_bytes(b"fake-video")

    monkeypatch.setattr(
        orchestrator,
        "acquire_media",
        lambda **_kw: AcquiredMedia(
            tier="ytdlp",
            duration_sec=180.0,
            audio_path=fake_video,
            video_path=fake_video,
        ),
    )
    monkeypatch.setattr(
        orchestrator,
        "slice_audio_chunks",
        lambda _p, specs, out_dir: [
            (out_dir.mkdir(parents=True, exist_ok=True) or out_dir / f"chunk_{s.chunk_index}.mp3")
            for s in specs
        ],
    )

    def _fake_extract_keyframes(**kwargs: Any) -> list[ExtractedKeyframe]:
        w_id = kwargs["workspace_id"]
        return [
            ExtractedKeyframe(
                frame_index=0,
                timestamp_sec=12.5,
                webp_path=tmp_path / "f0.webp",
                r2_key=f"workspaces/{w_id}/frames/frame_000.webp",
                frame_url=f"https://pub-test.r2.dev/workspaces/{w_id}/frames/frame_000.webp",
                phash_hex="aaaa",
            ),
            ExtractedKeyframe(
                frame_index=1,
                timestamp_sec=48.0,
                webp_path=tmp_path / "f1.webp",
                r2_key=f"workspaces/{w_id}/frames/frame_001.webp",
                frame_url=f"https://pub-test.r2.dev/workspaces/{w_id}/frames/frame_001.webp",
                phash_hex="bbbb",
            ),
            ExtractedKeyframe(
                frame_index=2,
                timestamp_sec=95.0,
                webp_path=tmp_path / "f2.webp",
                r2_key=f"workspaces/{w_id}/frames/frame_002.webp",
                frame_url=f"https://pub-test.r2.dev/workspaces/{w_id}/frames/frame_002.webp",
                phash_hex="cccc",
            ),
        ]

    storage = R2Presigner(configured_settings)
    monkeypatch.setattr(orchestrator, "extract_and_upload_keyframes", _fake_extract_keyframes)
    monkeypatch.setattr(storage, "upload_file", lambda _p, key, _ct="audio/mpeg": key)
    monkeypatch.setattr(storage, "delete_prefix", lambda _prefix: 1)

    # Confirm Branch A and Branch B genuinely overlap concurrently.
    branch_started = set()

    async def _fake_transcribe(
        items: Sequence[ChunkDispatchItem],
        job_tracer: JobTracer,
        _cfg: Settings,
    ) -> list[ChunkTranscriptResult]:
        branch_started.add("A")
        async with job_tracer.span("FANOUT_EXTRACT", "Whisper T4 chunk 0", hardware_tier="GPU_T4"):
            await asyncio.sleep(0.02)
        words = [TimedWord(f"word{i}." if i % 10 == 9 else f"word{i}", i * 0.7, i * 0.7 + 0.5)
                 for i in range(60)]
        return [
            ChunkTranscriptResult(
                chunk_index=items[0].spec.chunk_index,
                start_sec=0.0,
                end_sec=180.0,
                core_end_sec=180.0,
                words=words,
            )
        ]

    async def _fake_analyze_frames(
        keyframes: Sequence[ExtractedKeyframe],
        job_tracer: JobTracer,
        _cfg: Settings,
    ) -> list[VLMFrameAnalysis]:
        branch_started.add("B")
        async with job_tracer.span(
            "FANOUT_EXTRACT",
            f"Qwen2.5-VL + SigLIP ({len(keyframes)} frames)",
            hardware_tier="GPU_L4",
        ):
            await asyncio.sleep(0.02)
        return [
            VLMFrameAnalysis(
                frame_type="code_editor",
                caption="RateLimiter token bucket implementation.",
                ocr_text="class RateLimiter: pass",
                detected_symbols=["RateLimiter"],
                detected_files=["limiter.py"],
                visual_embedding=_unit_vec(11, SIGLIP_EMBEDDING_DIM),
            ),
            VLMFrameAnalysis(
                frame_type="architecture_diagram",
                caption="Load balancer fanning into stateless API pods.",
                ocr_text="LB -> API -> Redis",
                detected_symbols=[],
                detected_files=[],
                visual_embedding=_unit_vec(22, SIGLIP_EMBEDDING_DIM),
            ),
            VLMFrameAnalysis(
                frame_type="speaker",
                caption="Presenter speaking to camera.",
                ocr_text="",
                detected_symbols=[],
                detected_files=[],
                visual_embedding=_unit_vec(33, SIGLIP_EMBEDDING_DIM),  # Must be nulled out!
            ),
        ]

    async def _fake_embed(
        texts: Sequence[str],
        job_tracer: JobTracer,
        _cfg: Settings,
    ) -> list[list[float]]:
        async with job_tracer.span("EMBEDDING", "BGE-base T4 batch", hardware_tier="GPU_T4"):
            return [_unit_vec(50 + i) for i in range(len(texts))]

    result = await run_workspace_ingestion(
        repository=fake_repo,
        settings=configured_settings,
        storage=storage,
        workspace_id=ws_id,
        job_id=job_id,
        transcribe_chunks_fn=_fake_transcribe,
        embed_texts_fn=_fake_embed,
        analyze_frames_fn=_fake_analyze_frames,
    )
    assert branch_started == {"A", "B"}
    assert result["status"] == "READY"
    assert result["visual_frames_count"] == 3

    frames_res = await client.get("/api/v1/workspaces/system-design-walkthrough/frames")
    assert frames_res.status_code == 200
    fbody = frames_res.json()
    assert fbody["total"] == 3
    by_type = {f["frame_type"]: f for f in fbody["frames"]}
    assert by_type["code_editor"]["text_embedding_dim"] == 768
    assert by_type["code_editor"]["visual_embedding_dim"] == 768
    assert by_type["code_editor"]["detected_symbols"] == ["RateLimiter"]
    assert by_type["architecture_diagram"]["visual_embedding_dim"] == 768
    # Speaker frames must never retain a SigLIP visual_embedding.
    assert by_type["speaker"]["text_embedding_dim"] == 768
    assert by_type["speaker"]["visual_embedding_dim"] is None

    filtered = await client.get(
        "/api/v1/workspaces/system-design-walkthrough/frames?frame_type=code_editor"
    )
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert filtered.json()["frames"][0]["detected_files"] == ["limiter.py"]

    trace_res = await client.get("/api/v1/workspaces/system-design-walkthrough/trace")
    assert trace_res.status_code == 200
    trace = trace_res.json()
    assert trace["counts"]["visual_frames"] == 3
    tiers = {s["hardware_tier"] for s in trace["spans"]}
    assert "GPU_T4" in tiers
    assert "GPU_L4" in tiers


async def test_audio_only_caption_fallback_skips_branch_b(
    fake_repo: FakeWorkspaceRepository,
    configured_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, job_id = await fake_repo.create_workspace_with_job(
        title="Caption Only Talk",
        description=None,
        requested_slug="caption-only-talk",
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        companions=[],
    )
    monkeypatch.setattr(
        orchestrator,
        "acquire_media",
        lambda **_kw: AcquiredMedia(
            tier="youtube_captions",
            duration_sec=60.0,
            audio_path=None,
            video_path=None,
            fallback_words=[TimedWord(f"hello{i}", i * 1.0, i * 1.0 + 0.5) for i in range(25)],
        ),
    )

    async def _fake_embed(
        texts: Sequence[str],
        _tracer: JobTracer,
        _cfg: Settings,
    ) -> list[list[float]]:
        return [_unit_vec(i) for i in range(len(texts))]

    res = await run_workspace_ingestion(
        repository=fake_repo,
        settings=configured_settings,
        storage=R2Presigner(configured_settings),
        workspace_id=ws["id"],
        job_id=job_id,
        embed_texts_fn=_fake_embed,
    )
    assert res["status"] == "READY"
    assert res["visual_frames_count"] == 0
