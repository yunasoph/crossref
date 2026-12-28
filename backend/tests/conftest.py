"""Shared pytest fixtures for CrossRef backend tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from backend.config import Settings
from backend.db.repository import slugify
from backend.main import create_app


class FakeWorkspaceRepository:
    """In-memory repository double implementing WorkspaceRepository methods."""

    def __init__(self, *, db_healthy: bool = True, pgvector_installed: bool = True) -> None:
        self.db_healthy = db_healthy
        self.pgvector_installed = pgvector_installed
        self._workspaces: dict[str, dict[str, Any]] = {}
        self._jobs: dict[UUID, dict[str, Any]] = {}
        self._spans: dict[UUID, dict[str, Any]] = {}
        self._segments: dict[UUID, list[dict[str, Any]]] = {}
        self._chapters: dict[UUID, list[dict[str, Any]]] = {}
        self._frames: dict[UUID, list[dict[str, Any]]] = {}
        self.dispatched_jobs: list[tuple[UUID, UUID]] = []

    async def ping_db(self) -> tuple[bool, bool, float | None]:
        if not self.db_healthy:
            raise ConnectionError("Simulated Neon timeout")
        return True, self.pgvector_installed, 12.4

    async def list_workspaces(self, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._workspaces.values())
        items.sort(key=lambda w: (w["is_public_demo"], w["created_at"]), reverse=True)
        summaries: list[dict[str, Any]] = []
        for ws in items[:limit]:
            companion_types = sorted({c["source_type"] for c in ws["companions"]})
            summaries.append(
                {
                    "id": ws["id"],
                    "slug": ws["slug"],
                    "title": ws["title"],
                    "description": ws["description"],
                    "is_public_demo": ws["is_public_demo"],
                    "video_source_type": ws["video_source_type"],
                    "video_url": ws["video_url"],
                    "video_duration_sec": ws["video_duration_sec"],
                    "status": ws["status"],
                    "companion_types": companion_types,
                    "latest_job": ws["latest_job"],
                    "created_at": ws["created_at"],
                    "updated_at": ws["updated_at"],
                }
            )
        return summaries

    async def get_workspace_by_slug(self, slug: str) -> dict[str, Any] | None:
        return self._workspaces.get(slug)

    async def get_workspace_by_id(self, workspace_id: UUID) -> dict[str, Any] | None:
        for ws in self._workspaces.values():
            if ws["id"] == workspace_id:
                return ws
        return None

    async def get_job(self, job_id: UUID) -> dict[str, Any] | None:
        return self._jobs.get(job_id)

    async def create_workspace_with_job(
        self,
        *,
        title: str,
        description: str | None,
        requested_slug: str | None,
        video_source_type: str,
        video_url: str,
        companions: list[dict[str, str]],
    ) -> tuple[dict[str, Any], UUID]:
        now = datetime.now(UTC)
        base_slug = slugify(requested_slug or title)
        slug = base_slug
        suffix = 2
        while slug in self._workspaces:
            slug = f"{base_slug}-{suffix}"
            suffix += 1

        ws_id = uuid4()
        job_id = uuid4()
        comp_rows = [
            {
                "id": uuid4(),
                "source_type": item["source_type"],
                "title": item["title"],
                "source_url": item["source_url"],
                "metadata": {},
                "status": "QUEUED",
                "created_at": now,
            }
            for item in companions
        ]
        job_row: dict[str, Any] = {
            "id": job_id,
            "workspace_id": ws_id,
            "job_kind": "FULL_WORKSPACE",
            "status": "QUEUED",
            "progress_pct": 0,
            "current_stage_detail": "Queued for ingestion",
            "peak_worker_count": 1,
            "video_segments_count": 0,
            "visual_frames_count": 0,
            "companion_chunks_count": 0,
            "cross_links_count": 0,
            "drift_events_count": 0,
            "wall_clock_ms": None,
            "cumulative_compute_ms": None,
            "estimated_cost_usd": None,
            "error_message": None,
            "started_at": None,
            "completed_at": None,
            "created_at": now,
        }
        detail: dict[str, Any] = {
            "id": ws_id,
            "slug": slug,
            "title": title,
            "description": description,
            "is_public_demo": False,
            "video_source_type": video_source_type,
            "video_url": video_url,
            "video_duration_sec": None,
            "heatmap_color_map": {},
            "status": "QUEUED",
            "companions": comp_rows,
            "chapters": [],
            "latest_job": job_row,
            "created_at": now,
            "updated_at": now,
        }
        self._workspaces[slug] = detail
        self._jobs[job_id] = job_row
        return detail, job_id

    async def update_job_stage(
        self,
        job_id: UUID,
        *,
        status: str,
        progress_pct: int,
        detail: str,
        started_at: datetime | None = None,
        workspace_status: str | None = None,
        peak_worker_count: int | None = None,
    ) -> None:
        job = self._jobs[job_id]
        job["status"] = status
        job["progress_pct"] = max(0, min(100, int(progress_pct)))
        job["current_stage_detail"] = detail
        if started_at is not None and job["started_at"] is None:
            job["started_at"] = started_at
        if peak_worker_count is not None:
            job["peak_worker_count"] = peak_worker_count
        if workspace_status is not None:
            ws = await self.get_workspace_by_id(job["workspace_id"])
            if ws is not None:
                ws["status"] = workspace_status
                ws["updated_at"] = datetime.now(UTC)

    async def insert_trace_span(
        self,
        *,
        job_id: UUID,
        workspace_id: UUID,
        stage: str,
        label: str,
        worker_id: str,
        hardware_tier: str,
        start_offset_ms: int,
        end_offset_ms: int,
        cold_start_ms: int = 0,
        status: str = "RUNNING",
        estimated_cost_usd: float = 0.0,
    ) -> UUID:
        span_id = uuid4()
        self._spans[span_id] = {
            "id": span_id,
            "job_id": job_id,
            "workspace_id": workspace_id,
            "stage": stage,
            "label": label,
            "worker_id": worker_id,
            "hardware_tier": hardware_tier,
            "start_offset_ms": int(start_offset_ms),
            "end_offset_ms": int(end_offset_ms),
            "cold_start_ms": int(cold_start_ms),
            "status": status,
            "estimated_cost_usd": float(estimated_cost_usd),
        }
        return span_id

    async def complete_trace_span(
        self,
        span_id: UUID,
        *,
        end_offset_ms: int,
        status: str,
        estimated_cost_usd: float,
    ) -> None:
        span = self._spans[span_id]
        span["end_offset_ms"] = max(span["start_offset_ms"], int(end_offset_ms))
        span["status"] = status
        span["estimated_cost_usd"] = round(float(estimated_cost_usd), 6)

    async def list_trace_spans(self, job_id: UUID) -> list[dict[str, Any]]:
        matched = [s for s in self._spans.values() if s["job_id"] == job_id]
        matched.sort(key=lambda s: (s["start_offset_ms"], s["end_offset_ms"], str(s["id"])))
        return [
            {
                "id": s["id"],
                "stage": s["stage"],
                "label": s["label"],
                "worker_id": s["worker_id"],
                "hardware_tier": s["hardware_tier"],
                "start_offset_ms": s["start_offset_ms"],
                "end_offset_ms": s["end_offset_ms"],
                "duration_ms": s["end_offset_ms"] - s["start_offset_ms"],
                "cold_start_ms": s["cold_start_ms"],
                "status": s["status"],
                "estimated_cost_usd": s["estimated_cost_usd"],
            }
            for s in matched
        ]

    async def save_chapters_and_segments(
        self,
        workspace_id: UUID,
        *,
        duration_sec: int,
        heatmap_color_map: dict[str, str],
        chapters: list[dict[str, Any]],
        segments: list[dict[str, Any]],
    ) -> tuple[int, int]:
        stored_chapters: list[dict[str, Any]] = []
        for ch in chapters:
            stored_chapters.append({"id": uuid4(), **ch})
        self._chapters[workspace_id] = stored_chapters
        self._segments[workspace_id] = [dict(s) for s in segments]
        ws = await self.get_workspace_by_id(workspace_id)
        if ws is not None:
            ws["video_duration_sec"] = int(duration_sec)
            ws["heatmap_color_map"] = dict(heatmap_color_map)
            ws["chapters"] = stored_chapters
            ws["updated_at"] = datetime.now(UTC)
        return len(stored_chapters), len(segments)

    async def save_visual_frames(
        self,
        workspace_id: UUID,
        frames: list[dict[str, Any]],
    ) -> int:
        stored: list[dict[str, Any]] = []
        for frame in frames:
            vis_lit = frame.get("visual_embedding_literal")
            if frame["frame_type"] == "speaker":
                vis_lit = None
            text_dim = len(str(frame["text_embedding_literal"]).strip("[]").split(","))
            vis_dim = (
                len(str(vis_lit).strip("[]").split(","))
                if vis_lit is not None
                else None
            )
            stored.append(
                {
                    "id": uuid4(),
                    "timestamp_sec": float(frame["timestamp_sec"]),
                    "frame_url": str(frame["frame_url"]),
                    "frame_type": str(frame["frame_type"]),
                    "caption": str(frame["caption"]),
                    "ocr_text": str(frame.get("ocr_text") or ""),
                    "detected_symbols": list(frame.get("detected_symbols") or []),
                    "detected_files": list(frame.get("detected_files") or []),
                    "text_embedding_dim": text_dim,
                    "visual_embedding_dim": vis_dim,
                    "text_embedding_literal": frame["text_embedding_literal"],
                    "visual_embedding_literal": vis_lit,
                }
            )
        self._frames[workspace_id] = stored
        return len(stored)

    async def list_visual_frames(
        self,
        slug: str,
        *,
        frame_type: str | None = None,
    ) -> list[dict[str, Any]] | None:
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        rows = list(self._frames.get(ws["id"], []))
        if frame_type is not None:
            rows = [r for r in rows if r["frame_type"] == frame_type]
        rows.sort(key=lambda r: r["timestamp_sec"])
        return [
            {
                "id": r["id"],
                "timestamp_sec": r["timestamp_sec"],
                "frame_url": r["frame_url"],
                "frame_type": r["frame_type"],
                "caption": r["caption"],
                "ocr_text": r["ocr_text"],
                "detected_symbols": r["detected_symbols"],
                "detected_files": r["detected_files"],
                "text_embedding_dim": r["text_embedding_dim"],
                "visual_embedding_dim": r["visual_embedding_dim"],
            }
            for r in rows
        ]

    async def finalize_job_ready(
        self,
        job_id: UUID,
        workspace_id: UUID,
        *,
        video_segments_count: int,
        visual_frames_count: int = 0,
        peak_worker_count: int,
        wall_clock_ms: int,
        cumulative_compute_ms: int,
        estimated_cost_usd: float,
        completed_at: datetime,
    ) -> None:
        job = self._jobs[job_id]
        job["status"] = "READY"
        job["progress_pct"] = 100
        job["current_stage_detail"] = "Ready"
        job["video_segments_count"] = int(video_segments_count)
        job["visual_frames_count"] = int(visual_frames_count)
        job["peak_worker_count"] = max(1, int(peak_worker_count))
        job["wall_clock_ms"] = int(wall_clock_ms)
        job["cumulative_compute_ms"] = int(cumulative_compute_ms)
        job["estimated_cost_usd"] = round(float(estimated_cost_usd), 6)
        job["error_message"] = None
        job["completed_at"] = completed_at
        ws = await self.get_workspace_by_id(workspace_id)
        if ws is not None:
            ws["status"] = "READY"
            ws["updated_at"] = completed_at

    async def finalize_job_failed(
        self,
        job_id: UUID,
        workspace_id: UUID,
        *,
        error_message: str,
        wall_clock_ms: int | None,
        completed_at: datetime,
    ) -> None:
        job = self._jobs[job_id]
        job["status"] = "FAILED"
        job["current_stage_detail"] = "Failed"
        job["error_message"] = error_message[:1000]
        if wall_clock_ms is not None:
            job["wall_clock_ms"] = int(wall_clock_ms)
        job["completed_at"] = completed_at
        ws = await self.get_workspace_by_id(workspace_id)
        if ws is not None:
            ws["status"] = "FAILED"
            ws["updated_at"] = completed_at

    async def get_workspace_trace(
        self,
        slug: str,
        job_id: UUID | None = None,
    ) -> dict[str, Any] | None:
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        ws_id = ws["id"]
        if job_id is not None:
            job = self._jobs.get(job_id)
            if job is None or job["workspace_id"] != ws_id:
                return None
        else:
            job = ws["latest_job"]
            if job is None:
                return None
        spans = await self.list_trace_spans(job["id"])
        cum_ms = (
            job["cumulative_compute_ms"]
            if job["cumulative_compute_ms"] is not None
            else sum(s["duration_ms"] for s in spans)
        )
        wall_ms = job["wall_clock_ms"]
        if wall_ms is None and spans:
            wall_ms = max(s["end_offset_ms"] for s in spans)
        speedup = (
            round(float(cum_ms) / max(float(wall_ms), 1.0), 2)
            if wall_ms is not None and wall_ms > 0
            else 1.0
        )
        total_cost = (
            job["estimated_cost_usd"]
            if job["estimated_cost_usd"] is not None
            else round(sum(s["estimated_cost_usd"] for s in spans), 6)
        )
        return {
            "workspace_id": ws_id,
            "workspace_slug": ws["slug"],
            "workspace_status": ws["status"],
            "job_id": job["id"],
            "job_kind": job["job_kind"],
            "job_status": job["status"],
            "progress_pct": job["progress_pct"],
            "current_stage_detail": job["current_stage_detail"],
            "wall_clock_ms": wall_ms,
            "cumulative_compute_ms": cum_ms,
            "parallel_speedup_ratio": speedup,
            "peak_worker_count": int(job["peak_worker_count"] or 1),
            "estimated_cost_usd": float(total_cost),
            "error_message": job["error_message"],
            "started_at": job["started_at"],
            "completed_at": job["completed_at"],
            "counts": {
                "video_segments": int(job["video_segments_count"] or 0),
                "visual_frames": int(job["visual_frames_count"] or 0),
                "companion_chunks": int(job["companion_chunks_count"] or 0),
                "cross_links": int(job["cross_links_count"] or 0),
                "drift_events": int(job["drift_events_count"] or 0),
            },
            "spans": spans,
        }


@pytest.fixture
def configured_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        cors_origins="http://localhost:3000,http://127.0.0.1:3000",
        database_url="postgresql://tester:secret@ep-real-987654-pooler.us-east-2.aws.neon.tech/crossref",
        aws_endpoint_url_s3="https://br-test.storage.c-1.us-east-1.aws.neon.tech",
        aws_access_key_id="nak_test123456",
        aws_secret_access_key="secret_test_key_123456",
        aws_region="us-east-1",
        s3_bucket_name="crossref-test",
        s3_public_base_url="https://br-test.storage.c-1.us-east-1.aws.neon.tech/crossref-test",
        s3_presign_expires_sec=900,
        pipeline_dispatch_mode="disabled",
    )


@pytest.fixture
def unconfigured_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        cors_origins="http://localhost:3000",
        database_url="",
        aws_endpoint_url_s3="",
        aws_access_key_id="",
        aws_secret_access_key="",
        s3_bucket_name="crossref-test",
        s3_public_base_url="",
        r2_account_id="",
        r2_access_key_id="",
        r2_secret_access_key="",
        r2_bucket_name="crossref-test",
        r2_public_base_url="",
        pipeline_dispatch_mode="disabled",
    )


@pytest.fixture
def fake_repo() -> FakeWorkspaceRepository:
    return FakeWorkspaceRepository()


@pytest.fixture
async def client(
    configured_settings: Settings,
    fake_repo: FakeWorkspaceRepository,
) -> AsyncIterator[AsyncClient]:
    async def _record_dispatch(ws_id: UUID, job_id: UUID) -> None:
        fake_repo.dispatched_jobs.append((ws_id, job_id))

    app = create_app(
        configured_settings,
        repository=fake_repo,  # type: ignore[arg-type]
        job_dispatcher=_record_dispatch,
    )
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
