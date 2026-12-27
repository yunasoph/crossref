"""Async PostgreSQL repository for CrossRef Phase 1 workspace and health queries."""

from __future__ import annotations

import re
import time
from typing import Any
from uuid import UUID

from backend.db.pool import DatabasePoolManager

_SLUG_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def slugify(value: str, fallback: str = "workspace") -> str:
    """Convert an arbitrary title/slug into a URL-safe slug."""
    cleaned = _SLUG_NON_ALNUM.sub("-", value.lower()).strip("-")
    if not cleaned:
        cleaned = fallback
    return cleaned[:72].rstrip("-") or fallback


def _job_row_to_dict(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    cost = row.get("estimated_cost_usd")
    return {
        "id": row["id"],
        "job_kind": row["job_kind"],
        "status": row["status"],
        "progress_pct": row["progress_pct"],
        "current_stage_detail": row.get("current_stage_detail"),
        "peak_worker_count": row.get("peak_worker_count"),
        "video_segments_count": row.get("video_segments_count"),
        "visual_frames_count": row.get("visual_frames_count"),
        "companion_chunks_count": row.get("companion_chunks_count"),
        "cross_links_count": row.get("cross_links_count"),
        "drift_events_count": row.get("drift_events_count"),
        "wall_clock_ms": row.get("wall_clock_ms"),
        "cumulative_compute_ms": row.get("cumulative_compute_ms"),
        "estimated_cost_usd": float(cost) if cost is not None else None,
        "error_message": row.get("error_message"),
        "started_at": row.get("started_at"),
        "completed_at": row.get("completed_at"),
        "created_at": row["created_at"],
    }


class WorkspaceRepository:
    """Data access layer for health probes, workspaces, companions, and jobs."""

    def __init__(self, pool_manager: DatabasePoolManager) -> None:
        self._pool = pool_manager

    async def ping_db(self) -> tuple[bool, bool, float | None]:
        """Execute a lightweight ping and pgvector extension check."""
        started = time.perf_counter()
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM pg_extension WHERE extname = 'vector'
                    ) AS has_vector;
                    """
                )
                row = await cur.fetchone()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        has_vector = bool(row["has_vector"]) if row is not None else False
        return True, has_vector, elapsed_ms

    async def list_workspaces(self, limit: int = 50) -> list[dict[str, Any]]:
        """List public demos and user workspaces with companion types and latest job."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        w.id,
                        w.slug,
                        w.title,
                        w.description,
                        w.is_public_demo,
                        w.video_source_type,
                        w.video_url,
                        w.video_duration_sec,
                        w.status,
                        w.created_at,
                        w.updated_at,
                        COALESCE(cs.companion_types, ARRAY[]::TEXT[]) AS companion_types,
                        j.id AS job_id,
                        j.job_kind AS job_kind,
                        j.status AS job_status,
                        j.progress_pct AS job_progress_pct,
                        j.current_stage_detail AS job_stage_detail,
                        j.peak_worker_count AS job_peak_worker_count,
                        j.video_segments_count AS job_video_segments_count,
                        j.visual_frames_count AS job_visual_frames_count,
                        j.companion_chunks_count AS job_companion_chunks_count,
                        j.cross_links_count AS job_cross_links_count,
                        j.drift_events_count AS job_drift_events_count,
                        j.wall_clock_ms AS job_wall_clock_ms,
                        j.cumulative_compute_ms AS job_cumulative_compute_ms,
                        j.estimated_cost_usd AS job_estimated_cost_usd,
                        j.error_message AS job_error_message,
                        j.started_at AS job_started_at,
                        j.completed_at AS job_completed_at,
                        j.created_at AS job_created_at
                    FROM workspaces w
                    LEFT JOIN LATERAL (
                        SELECT ARRAY_AGG(DISTINCT source_type ORDER BY source_type)
                            AS companion_types
                        FROM companion_sources
                        WHERE workspace_id = w.id
                    ) cs ON TRUE
                    LEFT JOIN LATERAL (
                        SELECT *
                        FROM ingestion_jobs
                        WHERE workspace_id = w.id
                        ORDER BY created_at DESC
                        LIMIT 1
                    ) j ON TRUE
                    ORDER BY w.is_public_demo DESC, w.created_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = await cur.fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            latest_job = None
            if row["job_id"] is not None:
                latest_job = _job_row_to_dict(
                    {
                        "id": row["job_id"],
                        "job_kind": row["job_kind"],
                        "status": row["job_status"],
                        "progress_pct": row["job_progress_pct"],
                        "current_stage_detail": row["job_stage_detail"],
                        "peak_worker_count": row["job_peak_worker_count"],
                        "video_segments_count": row["job_video_segments_count"],
                        "visual_frames_count": row["job_visual_frames_count"],
                        "companion_chunks_count": row["job_companion_chunks_count"],
                        "cross_links_count": row["job_cross_links_count"],
                        "drift_events_count": row["job_drift_events_count"],
                        "wall_clock_ms": row["job_wall_clock_ms"],
                        "cumulative_compute_ms": row["job_cumulative_compute_ms"],
                        "estimated_cost_usd": row["job_estimated_cost_usd"],
                        "error_message": row["job_error_message"],
                        "started_at": row["job_started_at"],
                        "completed_at": row["job_completed_at"],
                        "created_at": row["job_created_at"],
                    }
                )
            results.append(
                {
                    "id": row["id"],
                    "slug": row["slug"],
                    "title": row["title"],
                    "description": row["description"],
                    "is_public_demo": row["is_public_demo"],
                    "video_source_type": row["video_source_type"],
                    "video_url": row["video_url"],
                    "video_duration_sec": row["video_duration_sec"],
                    "status": row["status"],
                    "companion_types": list(row["companion_types"] or []),
                    "latest_job": latest_job,
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        return results

    async def get_workspace_by_slug(self, slug: str) -> dict[str, Any] | None:
        """Fetch full workspace detail including companions, chapters, and latest job."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        id, slug, title, description, is_public_demo,
                        video_source_type, video_url, video_duration_sec,
                        heatmap_color_map, status, created_at, updated_at
                    FROM workspaces
                    WHERE slug = %s;
                    """,
                    (slug,),
                )
                workspace = await cur.fetchone()
                if workspace is None:
                    return None

                ws_id = workspace["id"]
                await cur.execute(
                    """
                    SELECT id, source_type, title, source_url, metadata, status, created_at
                    FROM companion_sources
                    WHERE workspace_id = %s
                    ORDER BY created_at ASC;
                    """,
                    (ws_id,),
                )
                companions = await cur.fetchall()

                await cur.execute(
                    """
                    SELECT
                        id, chapter_index, title, summary,
                        start_sec, end_sec, key_concepts
                    FROM video_chapters
                    WHERE workspace_id = %s
                    ORDER BY chapter_index ASC;
                    """,
                    (ws_id,),
                )
                chapters = await cur.fetchall()

                await cur.execute(
                    """
                    SELECT *
                    FROM ingestion_jobs
                    WHERE workspace_id = %s
                    ORDER BY created_at DESC
                    LIMIT 1;
                    """,
                    (ws_id,),
                )
                latest_job_row = await cur.fetchone()

        return {
            "id": workspace["id"],
            "slug": workspace["slug"],
            "title": workspace["title"],
            "description": workspace["description"],
            "is_public_demo": workspace["is_public_demo"],
            "video_source_type": workspace["video_source_type"],
            "video_url": workspace["video_url"],
            "video_duration_sec": workspace["video_duration_sec"],
            "heatmap_color_map": dict(workspace["heatmap_color_map"] or {}),
            "status": workspace["status"],
            "companions": list(companions),
            "chapters": list(chapters),
            "latest_job": _job_row_to_dict(latest_job_row),
            "created_at": workspace["created_at"],
            "updated_at": workspace["updated_at"],
        }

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
        """Atomically create a QUEUED workspace, optional companions, and ingestion job."""
        base_slug = slugify(requested_slug or title)

        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    slug = base_slug
                    suffix = 2
                    while True:
                        await cur.execute(
                            "SELECT 1 FROM workspaces WHERE slug = %s;",
                            (slug,),
                        )
                        if await cur.fetchone() is None:
                            break
                        slug = f"{base_slug}-{suffix}"
                        suffix += 1

                    await cur.execute(
                        """
                        INSERT INTO workspaces (
                            slug, title, description, is_public_demo,
                            video_source_type, video_url, status
                        )
                        VALUES (%s, %s, %s, FALSE, %s, %s, 'QUEUED')
                        RETURNING
                            id, slug, title, description, is_public_demo,
                            video_source_type, video_url, video_duration_sec,
                            heatmap_color_map, status, created_at, updated_at;
                        """,
                        (slug, title, description, video_source_type, video_url),
                    )
                    workspace = await cur.fetchone()
                    if workspace is None:
                        raise RuntimeError("Failed to insert workspace row.")

                    ws_id: UUID = workspace["id"]
                    companion_rows: list[dict[str, Any]] = []
                    for item in companions:
                        await cur.execute(
                            """
                            INSERT INTO companion_sources (
                                workspace_id, source_type, title, source_url, status
                            )
                            VALUES (%s, %s, %s, %s, 'QUEUED')
                            RETURNING
                                id, source_type, title, source_url,
                                metadata, status, created_at;
                            """,
                            (ws_id, item["source_type"], item["title"], item["source_url"]),
                        )
                        inserted_comp = await cur.fetchone()
                        if inserted_comp is not None:
                            companion_rows.append(dict(inserted_comp))

                    await cur.execute(
                        """
                        INSERT INTO ingestion_jobs (
                            workspace_id, job_kind, status,
                            progress_pct, current_stage_detail
                        )
                        VALUES (%s, 'FULL_WORKSPACE', 'QUEUED', 0, 'Queued for ingestion')
                        RETURNING *;
                        """,
                        (ws_id,),
                    )
                    job_row = await cur.fetchone()
                    if job_row is None:
                        raise RuntimeError("Failed to insert ingestion job row.")

        detail: dict[str, Any] = {
            "id": workspace["id"],
            "slug": workspace["slug"],
            "title": workspace["title"],
            "description": workspace["description"],
            "is_public_demo": workspace["is_public_demo"],
            "video_source_type": workspace["video_source_type"],
            "video_url": workspace["video_url"],
            "video_duration_sec": workspace["video_duration_sec"],
            "heatmap_color_map": dict(workspace["heatmap_color_map"] or {}),
            "status": workspace["status"],
            "companions": companion_rows,
            "chapters": [],
            "latest_job": _job_row_to_dict(job_row),
            "created_at": workspace["created_at"],
            "updated_at": workspace["updated_at"],
        }
        job_id: UUID = job_row["id"]
        return detail, job_id
