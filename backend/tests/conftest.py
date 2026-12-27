"""Shared pytest fixtures for CrossRef Phase 1 tests."""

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
        job_row = {
            "id": job_id,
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
        return detail, job_id


@pytest.fixture
def configured_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        cors_origins="http://localhost:3000,http://127.0.0.1:3000",
        database_url="postgresql://tester:secret@ep-real-987654.us-east-2.aws.neon.tech/crossref",
        r2_account_id="testacct123456",
        r2_access_key_id="AKIAIOSFODNN7TEST",
        r2_secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYTESTKEY",
        r2_bucket_name="crossref-test",
        r2_public_base_url="https://pub-test.r2.dev",
        r2_presign_expires_sec=900,
    )


@pytest.fixture
def unconfigured_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        cors_origins="http://localhost:3000",
        database_url="",
        r2_account_id="",
        r2_access_key_id="",
        r2_secret_access_key="",
        r2_bucket_name="crossref-test",
        r2_public_base_url="",
    )


@pytest.fixture
def fake_repo() -> FakeWorkspaceRepository:
    return FakeWorkspaceRepository()


@pytest.fixture
async def client(
    configured_settings: Settings,
    fake_repo: FakeWorkspaceRepository,
) -> AsyncIterator[AsyncClient]:
    app = create_app(configured_settings, repository=fake_repo)  # type: ignore[arg-type]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
