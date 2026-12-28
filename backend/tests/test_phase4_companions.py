"""Phase 4 tests: PyMuPDF PDF adapter, Tree-sitter GitHub adapter, linker smoothing, and drift."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import numpy as np
import pymupdf
import pytest
from httpx import AsyncClient

from backend.config import Settings
from backend.pipeline.adapters import (
    CompanionLimitExceededError,
    GitHubASTAdapter,
    PDFLayoutAdapter,
    safe_rmtree,
)
from backend.pipeline.drift import detect_code_drift
from backend.pipeline.embedder import BGE_EMBEDDING_DIM, format_pgvector
from backend.pipeline.linker import align_modality, build_companion_heatmap_colors
from backend.pipeline.orchestrator import run_attach_companion_ingestion
from backend.pipeline.tracer import JobTracer
from backend.storage.s3 import S3ObjectStorage
from backend.tests.conftest import FakeWorkspaceRepository


def _unit_vec(seed: int, dim: int = BGE_EMBEDDING_DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def _make_sample_pdf(path: Path, page_titles: Sequence[str]) -> Path:
    doc = pymupdf.open()
    for idx, title in enumerate(page_titles, start=1):
        page = doc.new_page(width=612, height=396)
        page.insert_text((48, 72), title, fontsize=24, fontname="helv")
        page.insert_text(
            (48, 128),
            f"Detailed notes for slide {idx} explaining rate limiters and retries.",
            fontsize=11,
            fontname="helv",
        )
    doc.save(str(path))
    doc.close()
    return path


def _git_cmd(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _create_evolved_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git_cmd(repo_dir, "init")

    (repo_dir / "limiter.py").write_text(
        "class RateLimiter:\n"
        "    def __init__(self, rate: int):\n"
        "        self.rate = rate\n\n"
        "    def try_acquire(self, cost: int = 1) -> bool:\n"
        "        return self.rate >= cost\n\n"
        "def legacy_helper(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    (repo_dir / "retry.ts").write_text(
        "export function retryWithBackoff(fn: () => void, maxRetries: number): void {\n"
        "  for (let i = 0; i < maxRetries; i++) { fn(); }\n"
        "}\n",
        encoding="utf-8",
    )
    (repo_dir / "schema.sql").write_text(
        "CREATE TABLE rate_limits (\n"
        "    id UUID PRIMARY KEY\n"
        ");\n",
        encoding="utf-8",
    )
    (repo_dir / "README.md").write_text(
        "# Resilient Client\n\n## Token Bucket\nExplains token refills.\n",
        encoding="utf-8",
    )
    _git_cmd(repo_dir, "add", ".")
    _git_cmd(
        repo_dir,
        "-c", "user.name=Test User",
        "-c", "user.email=test@example.com",
        "commit", "-m", "initial version",
    )

    # Evolve repo: rename try_acquire -> acquire_token, delete legacy_helper, change retry signature
    (repo_dir / "limiter.py").write_text(
        "class RateLimiter:\n"
        "    def __init__(self, rate: int):\n"
        "        self.rate = rate\n\n"
        "    def acquire_token(self, cost: int = 1) -> bool:\n"
        "        return self.rate >= cost\n",
        encoding="utf-8",
    )
    (repo_dir / "retry.ts").write_text(
        "export function retryWithBackoff(\n"
        "  fn: () => void,\n"
        "  maxRetries: number,\n"
        "  jitterMs: number,\n"
        "): void {\n"
        "  for (let i = 0; i < maxRetries; i++) { fn(); }\n"
        "}\n",
        encoding="utf-8",
    )
    _git_cmd(repo_dir, "add", ".")
    _git_cmd(
        repo_dir,
        "-c", "user.name=Test User",
        "-c", "user.email=test@example.com",
        "commit", "-m", "rename try_acquire, add jitterMs, remove legacy_helper",
    )
    return repo_dir


def test_pdf_adapter_headings_thumbnails_and_page_cap(
    unconfigured_settings: Settings,
    tmp_path: Path,
) -> None:
    pdf_path = _make_sample_pdf(
        tmp_path / "slides.pdf",
        ["Token Bucket Overview", "Circuit Breaker Pattern"],
    )
    adapter = PDFLayoutAdapter(unconfigured_settings, S3ObjectStorage(unconfigured_settings))
    result = adapter.extract(
        workspace_id=uuid4(),
        source_id=uuid4(),
        source_url=str(pdf_path),
        work_dir=tmp_path / "pdf_work",
    )
    assert result.source_type == "pdf"
    assert result.source_metadata["page_count"] == 2
    assert len(result.chunks) == 2
    assert result.chunks[0].locator == "page:1"
    assert "Token Bucket" in str(result.chunks[0].title_or_symbol)
    assert result.chunks[0].preview_image_url is not None
    assert result.chunks[0].preview_image_url.endswith("page_001.webp")
    assert result.chunks[1].locator == "page:2"

    # Enforce page cap guardrail.
    tight_cfg = unconfigured_settings.model_copy(update={"max_pdf_pages": 1})
    with pytest.raises(CompanionLimitExceededError, match="page limit"):
        PDFLayoutAdapter(tight_cfg, S3ObjectStorage(tight_cfg)).extract(
            workspace_id=uuid4(),
            source_id=uuid4(),
            source_url=str(pdf_path),
            work_dir=tmp_path / "pdf_fail",
        )


def test_github_adapter_ast_and_all_four_drift_statuses(
    unconfigured_settings: Settings,
    tmp_path: Path,
) -> None:
    repo_dir = _create_evolved_git_repo(tmp_path / "sample_repo")
    adapter = GitHubASTAdapter(unconfigured_settings, S3ObjectStorage(unconfigured_settings))
    work_dir = tmp_path / "gh_work"
    try:
        result = adapter.extract(
            workspace_id=uuid4(),
            source_id=uuid4(),
            source_url=str(repo_dir),
            work_dir=work_dir,
        )
        assert result.source_type == "github"
        assert result.source_metadata["commit_sha"]
        assert result.source_metadata["files_indexed"] == 4

        symbols = {c.title_or_symbol for c in result.chunks}
        assert "RateLimiter" in symbols
        assert "RateLimiter.acquire_token" in symbols
        assert "retryWithBackoff" in symbols
        assert "rate_limits" in symbols
        assert "Token Bucket" in symbols

        # Simulate persisted DB rows for drift detection.
        fake_chunks = [
            {
                "id": uuid4(),
                "locator": c.locator,
                "title_or_symbol": c.title_or_symbol,
                "start_pos": c.start_pos,
                "end_pos": c.end_pos,
                "metadata": c.metadata,
            }
            for c in result.chunks
        ]
        video_frames = [
            {
                "timestamp_sec": 12.0,
                "ocr_text": "class RateLimiter:\n    def try_acquire(self, cost: int):",
                "detected_symbols": ["RateLimiter", "try_acquire", "legacy_helper"],
                "detected_files": ["limiter.py"],
            },
            {
                "timestamp_sec": 45.0,
                "ocr_text": "export function retryWithBackoff(fn, maxRetries) {",
                "detected_symbols": ["retryWithBackoff"],
                "detected_files": ["retry.ts"],
            },
        ]

        drift = detect_code_drift(
            repo_dir=result.repo_dir,
            companion_chunks=fake_chunks,
            video_segments=[],
            visual_frames=video_frames,
        )
        by_sym = {d["video_symbol"]: d for d in drift}
        assert by_sym["RateLimiter"]["drift_status"] == "EXACT_MATCH"
        assert by_sym["try_acquire"]["drift_status"] == "RENAMED_OR_MOVED"
        assert "acquire_token" in by_sym["try_acquire"]["explanation"]
        assert by_sym["try_acquire"]["commit_sha"]
        assert by_sym["retryWithBackoff"]["drift_status"] == "SIGNATURE_CHANGED"
        assert by_sym["legacy_helper"]["drift_status"] == "REMOVED"
        assert by_sym["legacy_helper"]["commit_sha"]
    finally:
        safe_rmtree(work_dir)


def test_linker_applies_1_neighbor_majority_smoothing() -> None:
    vec_a = np.asarray(_unit_vec(11), dtype=np.float32)
    vec_b = np.asarray(_unit_vec(22), dtype=np.float32)
    # Slightly favor B on middle segment (within override margin) to trigger smoothing.
    vec_mid = 0.65 * vec_a + 0.76 * vec_b
    vec_mid /= np.linalg.norm(vec_mid)

    chunk_a_id = uuid4()
    chunk_b_id = uuid4()
    comp_chunks = [
        {
            "id": chunk_a_id,
            "source_id": uuid4(),
            "source_type": "pdf",
            "locator": "page:1",
            "title_or_symbol": "Architecture Slide",
            "content": "Overview diagram.",
            "embedding": format_pgvector(vec_a.tolist()),
        },
        {
            "id": chunk_b_id,
            "source_id": uuid4(),
            "source_type": "pdf",
            "locator": "page:2",
            "title_or_symbol": "Details Slide",
            "content": "Deep dive metrics.",
            "embedding": format_pgvector(vec_b.tolist()),
        },
    ]
    video_segs = [
        {
            "id": uuid4(),
            "start_sec": 0.0,
            "end_sec": 30.0,
            "text": "Architecture overview.",
            "embedding": format_pgvector(vec_a.tolist()),
        },
        {
            "id": uuid4(),
            "start_sec": 30.0,
            "end_sec": 60.0,
            "text": "Brief tangent before returning.",
            "embedding": format_pgvector(vec_mid.tolist()),
        },
        {
            "id": uuid4(),
            "start_sec": 60.0,
            "end_sec": 90.0,
            "text": "Continuing architecture overview.",
            "embedding": format_pgvector(vec_a.tolist()),
        },
    ]
    links = align_modality(
        source_type="pdf",
        video_segments=video_segs,
        visual_frames=[],
        companion_chunks=comp_chunks,
    )
    primaries = [lnk for lnk in links if lnk["is_primary_follow_along"]]
    assert len(primaries) == 3
    # Middle segment should be smoothed back to chunk_a_id.
    assert [p["companion_chunk_id"] for p in primaries] == [chunk_a_id, chunk_a_id, chunk_a_id]

    colors = build_companion_heatmap_colors(
        "pdf",
        primaries,
        {chunk_a_id: comp_chunks[0], chunk_b_id: comp_chunks[1]},
    )
    assert "pdf:page:1" in colors


async def test_attach_later_api_timeline_drift_and_item_endpoints(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
    unconfigured_settings: Settings,
    tmp_path: Path,
) -> None:
    # Seed a READY video-only workspace (no Whisper needed).
    ws, full_job_id = await fake_repo.create_workspace_with_job(
        title="Resilient Systems Talk",
        description=None,
        requested_slug="resilient-systems",
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        companions=[],
    )
    ws_id = ws["id"]
    vec = _unit_vec(7)
    await fake_repo.save_chapters_and_segments(
        ws_id,
        duration_sec=120,
        heatmap_color_map={"chapter:0": "#c2480f"},
        chapters=[
            {
                "chapter_index": 0,
                "title": "Token Buckets",
                "summary": "How token buckets smooth API bursts.",
                "start_sec": 0.0,
                "end_sec": 120.0,
                "key_concepts": ["token", "bucket"],
            }
        ],
        segments=[
            {
                "segment_index": 0,
                "chapter_index": 0,
                "start_sec": 0.0,
                "end_sec": 40.0,
                "text": "Here RateLimiter calls try_acquire on incoming requests.",
                "embedding_literal": format_pgvector(vec),
            }
        ],
    )
    await fake_repo.save_visual_frames(
        ws_id,
        [
            {
                "timestamp_sec": 10.0,
                "frame_url": "https://example.com/frame0.webp",
                "frame_type": "code_editor",
                "caption": "RateLimiter class in limiter.py",
                "ocr_text": "class RateLimiter:\n    def try_acquire(self, cost: int):",
                "detected_symbols": ["RateLimiter", "try_acquire"],
                "detected_files": ["limiter.py"],
                "text_embedding_literal": format_pgvector(vec),
                "visual_embedding_literal": format_pgvector(vec),
            }
        ],
    )
    from datetime import UTC, datetime

    await fake_repo.finalize_job_ready(
        full_job_id,
        ws_id,
        video_segments_count=1,
        visual_frames_count=1,
        peak_worker_count=2,
        wall_clock_ms=1000,
        cumulative_compute_ms=1500,
        estimated_cost_usd=0.001,
        completed_at=datetime.now(UTC),
    )

    pdf_path = _make_sample_pdf(tmp_path / "talk.pdf", ["Token Bucket Slide"])
    repo_dir = _create_evolved_git_repo(tmp_path / "talk_repo")

    # Attach PDF & GitHub via API.
    pdf_res = await client.post(
        "/api/v1/workspaces/resilient-systems/companions",
        json={"source_type": "pdf", "title": "Talk Slides", "source_url": str(pdf_path)},
    )
    assert pdf_res.status_code == 202
    pdf_job_id = fake_repo.dispatched_companions[-1][1]
    pdf_source_id = fake_repo.dispatched_companions[-1][2]

    gh_res = await client.post(
        "/api/v1/workspaces/resilient-systems/companions",
        json={"source_type": "github", "title": "Demo Repo", "source_url": str(repo_dir)},
    )
    assert gh_res.status_code == 202
    gh_job_id = fake_repo.dispatched_companions[-1][1]
    gh_source_id = fake_repo.dispatched_companions[-1][2]

    async def _det_embed(
        texts: Sequence[str],
        _tracer: JobTracer,
        _cfg: Settings,
    ) -> list[list[float]]:
        return [vec for _ in texts]

    storage = S3ObjectStorage(unconfigured_settings)
    pdf_out = await run_attach_companion_ingestion(
        repository=fake_repo,
        settings=unconfigured_settings,
        storage=storage,
        workspace_id=ws_id,
        job_id=pdf_job_id,
        source_id=pdf_source_id,
        embed_texts_fn=_det_embed,
    )
    assert pdf_out["status"] == "READY"
    assert pdf_out["companion_chunks_count"] == 1
    assert pdf_out["cross_links_count"] >= 1

    gh_out = await run_attach_companion_ingestion(
        repository=fake_repo,
        settings=unconfigured_settings,
        storage=storage,
        workspace_id=ws_id,
        job_id=gh_job_id,
        source_id=gh_source_id,
        embed_texts_fn=_det_embed,
    )
    assert gh_out["status"] == "READY"
    assert gh_out["drift_events_count"] >= 2

    # Verify GET /timeline
    tl_res = await client.get("/api/v1/workspaces/resilient-systems/timeline")
    assert tl_res.status_code == 200
    tl = tl_res.json()
    assert tl["operating_mode"] == "video_both"
    assert len(tl["follow_along"]) >= 2
    assert len(tl["drift_events"]) >= 2
    assert "chapter:0" in tl["heatmap_color_map"]
    assert "pdf:page:1" in tl["heatmap_color_map"]

    # Verify GET /drift
    drift_res = await client.get("/api/v1/workspaces/resilient-systems/drift")
    assert drift_res.status_code == 200
    drift = drift_res.json()
    assert drift["counts_by_status"].get("RENAMED_OR_MOVED", 0) >= 1

    # Verify GET /companions/{source_id}/item for both PDF page and GitHub file.
    pdf_item = await client.get(
        f"/api/v1/workspaces/resilient-systems/companions/{pdf_source_id}/item?locator=page:1"
    )
    assert pdf_item.status_code == 200
    assert pdf_item.json()["page_number"] == 1
    assert pdf_item.json()["preview_image_url"].endswith("page_001.webp")

    gh_item = await client.get(
        f"/api/v1/workspaces/resilient-systems/companions/{gh_source_id}/item?locator=limiter.py"
    )
    assert gh_item.status_code == 200
    assert gh_item.json()["language"] == "python"
    assert "acquire_token" in gh_item.json()["content"]
