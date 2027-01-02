"""Async PostgreSQL repository for CrossRef Phase 1 workspace and health queries."""

from __future__ import annotations

import asyncio
import re
import time
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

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

    async def list_workspaces(
        self,
        limit: int = 50,
        viewer_user_id: UUID | None = None,
    ) -> list[dict[str, Any]]:
        """List public demos, community workspaces, and the signed-in viewer's private workspaces."""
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
                        w.owner_user_id,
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
                    WHERE (
                        w.is_public_demo = TRUE
                        OR w.owner_user_id IS NULL
                        OR (%s::UUID IS NOT NULL AND w.owner_user_id = %s::UUID)
                    )
                    ORDER BY
                        CASE WHEN %s::UUID IS NOT NULL AND w.owner_user_id = %s::UUID THEN 0 ELSE 1 END ASC,
                        w.is_public_demo DESC,
                        w.created_at DESC
                    LIMIT %s;
                    """,
                    (viewer_user_id, viewer_user_id, viewer_user_id, viewer_user_id, limit),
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
                    "owner_user_id": row.get("owner_user_id"),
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

    async def get_workspace_access(self, slug: str) -> dict[str, Any] | None:
        """Lightweight single-query lookup returning id, title, demo flag, and owner_user_id."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT id, title, is_public_demo, owner_user_id FROM workspaces WHERE slug = %s;",
                    (slug,),
                )
                row = await cur.fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "title": row["title"],
            "is_public_demo": bool(row["is_public_demo"]),
            "owner_user_id": row.get("owner_user_id"),
        }

    async def get_workspace_id_by_slug(self, slug: str) -> UUID | None:
        """Lightweight single-query lookup returning only the workspace UUID."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT id FROM workspaces WHERE slug = %s;",
                    (slug,),
                )
                row = await cur.fetchone()
        if row is None:
            return None
        ws_id: UUID = row["id"]
        return ws_id

    async def get_workspace_by_slug(self, slug: str) -> dict[str, Any] | None:
        """Fetch full workspace detail including companions, chapters, and latest job."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        id, slug, title, description, is_public_demo, owner_user_id,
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
            "owner_user_id": workspace.get("owner_user_id"),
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
        owner_user_id: UUID | None = None,
        is_public_demo: bool = False,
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
                            slug, title, description, is_public_demo, owner_user_id,
                            video_source_type, video_url, status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, 'QUEUED')
                        RETURNING
                            id, slug, title, description, is_public_demo, owner_user_id,
                            video_source_type, video_url, video_duration_sec,
                            heatmap_color_map, status, created_at, updated_at;
                        """,
                        (
                            slug,
                            title,
                            description,
                            bool(is_public_demo),
                            owner_user_id,
                            video_source_type,
                            video_url,
                        ),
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
            "owner_user_id": workspace.get("owner_user_id"),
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

    async def get_workspace_by_id(self, workspace_id: UUID) -> dict[str, Any] | None:
        """Fetch basic workspace record by UUID."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        id, slug, title, description, is_public_demo,
                        video_source_type, video_url, video_duration_sec,
                        heatmap_color_map, status, created_at, updated_at
                    FROM workspaces
                    WHERE id = %s;
                    """,
                    (workspace_id,),
                )
                row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def get_job(self, job_id: UUID) -> dict[str, Any] | None:
        """Fetch an ingestion_jobs row by UUID."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT * FROM ingestion_jobs WHERE id = %s;",
                    (job_id,),
                )
                row = await cur.fetchone()
        if row is None:
            return None
        result = _job_row_to_dict(row)
        if result is not None:
            result["workspace_id"] = row["workspace_id"]
        return result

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
        """Update job stage, progress percentage, detail message, and optional workspace status."""
        clamped_pct = max(0, min(100, int(progress_pct)))
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE ingestion_jobs
                        SET status = %s,
                            progress_pct = %s,
                            current_stage_detail = %s,
                            started_at = COALESCE(started_at, %s),
                            peak_worker_count = COALESCE(%s, peak_worker_count)
                        WHERE id = %s
                        RETURNING workspace_id;
                        """,
                        (status, clamped_pct, detail, started_at, peak_worker_count, job_id),
                    )
                    updated = await cur.fetchone()
                    if updated is not None and workspace_status is not None:
                        await cur.execute(
                            """
                            UPDATE workspaces
                            SET status = %s, updated_at = NOW()
                            WHERE id = %s;
                            """,
                            (workspace_status, updated["workspace_id"]),
                        )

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
        """Insert a job_trace_spans record and return its UUID."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO job_trace_spans (
                        job_id, workspace_id, stage, label, worker_id,
                        hardware_tier, start_offset_ms, end_offset_ms,
                        cold_start_ms, status, estimated_cost_usd
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        job_id,
                        workspace_id,
                        stage,
                        label,
                        worker_id,
                        hardware_tier,
                        int(start_offset_ms),
                        int(end_offset_ms),
                        int(cold_start_ms),
                        status,
                        round(float(estimated_cost_usd), 6),
                    ),
                )
                row = await cur.fetchone()
            await conn.commit()
        if row is None:
            raise RuntimeError("Failed to insert job_trace_spans row.")
        span_id: UUID = row["id"]
        return span_id

    async def complete_trace_span(
        self,
        span_id: UUID,
        *,
        end_offset_ms: int,
        status: str,
        estimated_cost_usd: float,
    ) -> None:
        """Finalize an existing job_trace_spans record."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE job_trace_spans
                    SET end_offset_ms = %s,
                        status = %s,
                        estimated_cost_usd = %s
                    WHERE id = %s;
                    """,
                    (int(end_offset_ms), status, round(float(estimated_cost_usd), 6), span_id),
                )
            await conn.commit()

    async def list_trace_spans(self, job_id: UUID) -> list[dict[str, Any]]:
        """List all trace spans for a job ordered by start/end offset."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        id, job_id, workspace_id, stage, label, worker_id,
                        hardware_tier, start_offset_ms, end_offset_ms,
                        cold_start_ms, status, estimated_cost_usd
                    FROM job_trace_spans
                    WHERE job_id = %s
                    ORDER BY start_offset_ms ASC, end_offset_ms ASC, id ASC;
                    """,
                    (job_id,),
                )
                rows = await cur.fetchall()

        spans: list[dict[str, Any]] = []
        for row in rows:
            start_ms = int(row["start_offset_ms"])
            end_ms = max(start_ms, int(row["end_offset_ms"]))
            cost = row["estimated_cost_usd"]
            spans.append(
                {
                    "id": row["id"],
                    "stage": row["stage"],
                    "label": row["label"],
                    "worker_id": row["worker_id"],
                    "hardware_tier": row["hardware_tier"],
                    "start_offset_ms": start_ms,
                    "end_offset_ms": end_ms,
                    "duration_ms": end_ms - start_ms,
                    "cold_start_ms": int(row["cold_start_ms"]),
                    "status": row["status"],
                    "estimated_cost_usd": float(cost) if cost is not None else 0.0,
                }
            )
        return spans

    async def save_chapters_and_segments(
        self,
        workspace_id: UUID,
        *,
        duration_sec: int,
        heatmap_color_map: dict[str, str],
        chapters: list[dict[str, Any]],
        segments: list[dict[str, Any]],
    ) -> tuple[int, int]:
        """Atomically replace chapters and bulk-COPY embedded video_segments."""
        chapter_ids: dict[int, UUID] = {}
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM video_segments WHERE workspace_id = %s;",
                        (workspace_id,),
                    )
                    await cur.execute(
                        "DELETE FROM video_chapters WHERE workspace_id = %s;",
                        (workspace_id,),
                    )

                    for ch in chapters:
                        await cur.execute(
                            """
                            INSERT INTO video_chapters (
                                workspace_id, chapter_index, title, summary,
                                start_sec, end_sec, key_concepts
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            RETURNING id;
                            """,
                            (
                                workspace_id,
                                int(ch["chapter_index"]),
                                str(ch["title"]),
                                str(ch["summary"]),
                                float(ch["start_sec"]),
                                float(ch["end_sec"]),
                                list(ch.get("key_concepts") or []),
                            ),
                        )
                        ch_row = await cur.fetchone()
                        if ch_row is not None:
                            chapter_ids[int(ch["chapter_index"])] = ch_row["id"]

                    if segments:
                        async with cur.copy(
                            """
                            COPY video_segments (
                                id, workspace_id, chapter_id, segment_index,
                                start_sec, end_sec, text, embedding
                            ) FROM STDIN
                            """
                        ) as copy:
                            for seg in segments:
                                ch_idx = seg.get("chapter_index")
                                ch_uuid = (
                                    chapter_ids.get(int(ch_idx)) if ch_idx is not None else None
                                )
                                await copy.write_row(
                                    (
                                        seg.get("id") or uuid4(),
                                        workspace_id,
                                        ch_uuid,
                                        int(seg["segment_index"]),
                                        float(seg["start_sec"]),
                                        float(seg["end_sec"]),
                                        str(seg["text"]),
                                        str(seg["embedding_literal"]),
                                    )
                                )

                    await cur.execute(
                        """
                        UPDATE workspaces
                        SET video_duration_sec = %s,
                            heatmap_color_map = %s,
                            updated_at = NOW()
                        WHERE id = %s;
                        """,
                        (max(0, int(duration_sec)), Jsonb(heatmap_color_map), workspace_id),
                    )
        return len(chapters), len(segments)

    async def save_visual_frames(
        self,
        workspace_id: UUID,
        frames: list[dict[str, Any]],
    ) -> int:
        """Atomically replace visual_frames rows via bulk Postgres COPY."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM visual_frames WHERE workspace_id = %s;",
                        (workspace_id,),
                    )
                    if frames:
                        async with cur.copy(
                            """
                            COPY visual_frames (
                                id, workspace_id, timestamp_sec, frame_url, frame_type,
                                caption, ocr_text, detected_symbols, detected_files,
                                text_embedding, visual_embedding
                            ) FROM STDIN
                            """
                        ) as copy:
                            for frame in frames:
                                vis_literal = frame.get("visual_embedding_literal")
                                if frame["frame_type"] == "speaker":
                                    vis_literal = None
                                await copy.write_row(
                                    (
                                        frame.get("id") or uuid4(),
                                        workspace_id,
                                        float(frame["timestamp_sec"]),
                                        str(frame["frame_url"]),
                                        str(frame["frame_type"]),
                                        str(frame["caption"]),
                                        str(frame.get("ocr_text") or ""),
                                        list(frame.get("detected_symbols") or []),
                                        list(frame.get("detected_files") or []),
                                        str(frame["text_embedding_literal"]),
                                        str(vis_literal) if vis_literal is not None else None,
                                    )
                                )
        return len(frames)

    async def list_visual_frames(
        self,
        slug: str,
        *,
        frame_type: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """List extracted visual_frames for a workspace slug, optionally filtered by frame_type."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT id FROM workspaces WHERE slug = %s;",
                    (slug,),
                )
                ws = await cur.fetchone()
                if ws is None:
                    return None
                ws_id: UUID = ws["id"]

                if frame_type is not None:
                    await cur.execute(
                        """
                        SELECT
                            id, timestamp_sec, frame_url, frame_type, caption,
                            ocr_text, detected_symbols, detected_files,
                            vector_dims(text_embedding) AS text_embedding_dim,
                            CASE
                                WHEN visual_embedding IS NULL THEN NULL
                                ELSE vector_dims(visual_embedding)
                            END AS visual_embedding_dim
                        FROM visual_frames
                        WHERE workspace_id = %s AND frame_type = %s
                        ORDER BY timestamp_sec ASC;
                        """,
                        (ws_id, frame_type),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT
                            id, timestamp_sec, frame_url, frame_type, caption,
                            ocr_text, detected_symbols, detected_files,
                            vector_dims(text_embedding) AS text_embedding_dim,
                            CASE
                                WHEN visual_embedding IS NULL THEN NULL
                                ELSE vector_dims(visual_embedding)
                            END AS visual_embedding_dim
                        FROM visual_frames
                        WHERE workspace_id = %s
                        ORDER BY timestamp_sec ASC;
                        """,
                        (ws_id,),
                    )
                rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def finalize_job_ready(
        self,
        job_id: UUID,
        workspace_id: UUID,
        *,
        video_segments_count: int = 0,
        visual_frames_count: int = 0,
        companion_chunks_count: int = 0,
        cross_links_count: int = 0,
        drift_events_count: int = 0,
        peak_worker_count: int,
        wall_clock_ms: int,
        cumulative_compute_ms: int,
        estimated_cost_usd: float,
        completed_at: datetime,
        preserve_workspace_ready: bool = False,
    ) -> None:
        """Mark job (and workspace unless preserve_workspace_ready) READY with final metrics."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE ingestion_jobs
                        SET status = 'READY',
                            progress_pct = 100,
                            current_stage_detail = 'Ready',
                            video_segments_count = CASE
                                WHEN %s THEN video_segments_count ELSE %s
                            END,
                            visual_frames_count = CASE
                                WHEN %s THEN visual_frames_count ELSE %s
                            END,
                            companion_chunks_count = %s,
                            cross_links_count = %s,
                            drift_events_count = %s,
                            peak_worker_count = %s,
                            wall_clock_ms = %s,
                            cumulative_compute_ms = %s,
                            estimated_cost_usd = %s,
                            error_message = NULL,
                            completed_at = %s
                        WHERE id = %s;
                        """,
                        (
                            preserve_workspace_ready,
                            int(video_segments_count),
                            preserve_workspace_ready,
                            int(visual_frames_count),
                            int(companion_chunks_count),
                            int(cross_links_count),
                            int(drift_events_count),
                            max(1, int(peak_worker_count)),
                            max(0, int(wall_clock_ms)),
                            max(0, int(cumulative_compute_ms)),
                            round(float(estimated_cost_usd), 6),
                            completed_at,
                            job_id,
                        ),
                    )
                    if not preserve_workspace_ready:
                        await cur.execute(
                            """
                            UPDATE workspaces
                            SET status = 'READY', updated_at = NOW()
                            WHERE id = %s;
                            """,
                            (workspace_id,),
                        )

    async def create_attach_companion_job(
        self,
        slug: str,
        *,
        source_type: str,
        title: str,
        source_url: str,
    ) -> tuple[dict[str, Any], dict[str, Any], UUID] | None:
        """Create a QUEUED companion_sources row + ATTACH_COMPANION ingestion job."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT id, slug, status FROM workspaces WHERE slug = %s;",
                        (slug,),
                    )
                    ws = await cur.fetchone()
                    if ws is None:
                        return None
                    ws_id: UUID = ws["id"]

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
                        (ws_id, source_type, title, source_url),
                    )
                    comp = await cur.fetchone()
                    if comp is None:
                        raise RuntimeError("Failed to insert companion_sources row.")

                    await cur.execute(
                        """
                        INSERT INTO ingestion_jobs (
                            workspace_id, job_kind, status,
                            progress_pct, current_stage_detail
                        )
                        VALUES (
                            %s, 'ATTACH_COMPANION', 'QUEUED', 0,
                            'Queued companion ingestion'
                        )
                        RETURNING id;
                        """,
                        (ws_id,),
                    )
                    job = await cur.fetchone()
                    if job is None:
                        raise RuntimeError("Failed to insert ATTACH_COMPANION job row.")

        return dict(ws), dict(comp), job["id"]

    async def create_ready_companion_source(
        self,
        workspace_id: UUID,
        *,
        source_type: str,
        title: str,
        source_url: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert a READY companion_sources row with optional metadata JSON."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO companion_sources (
                        workspace_id, source_type, title, source_url, metadata, status
                    )
                    VALUES (%s, %s, %s, %s, %s, 'READY')
                    RETURNING
                        id, workspace_id, source_type, title, source_url,
                        metadata, status, created_at;
                    """,
                    (workspace_id, source_type, title, source_url, Jsonb(metadata or {})),
                )
                row = await cur.fetchone()
            await conn.commit()
        if row is None:
            raise RuntimeError("Failed to insert READY companion_sources row.")
        return dict(row)

    async def delete_companion_source(
        self,
        workspace_id: UUID,
        source_id: UUID,
    ) -> bool:
        """Delete a companion_sources row (cascading chunks and links)."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    DELETE FROM companion_sources
                    WHERE workspace_id = %s AND id = %s
                    RETURNING id;
                    """,
                    (workspace_id, source_id),
                )
                deleted = await cur.fetchone()
            await conn.commit()
        return deleted is not None

    async def list_companion_sources(self, workspace_id: UUID) -> list[dict[str, Any]]:
        """List all companion sources attached to a workspace."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, workspace_id, source_type, title, source_url,
                           metadata, status, created_at
                    FROM companion_sources
                    WHERE workspace_id = %s
                    ORDER BY created_at ASC;
                    """,
                    (workspace_id,),
                )
                rows = await cur.fetchall()
        return [dict(row) for row in rows]

    async def get_companion_source(
        self,
        workspace_id: UUID,
        source_id: UUID,
    ) -> dict[str, Any] | None:
        """Fetch a single companion_sources row scoped to workspace_id."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, workspace_id, source_type, title, source_url,
                           metadata, status, created_at
                    FROM companion_sources
                    WHERE workspace_id = %s AND id = %s;
                    """,
                    (workspace_id, source_id),
                )
                row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def update_companion_source_status(
        self,
        source_id: UUID,
        *,
        status: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update status and optionally merge metadata JSON on companion_sources."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if metadata is not None:
                    await cur.execute(
                        """
                        UPDATE companion_sources
                        SET status = %s,
                            metadata = COALESCE(metadata, '{}'::jsonb) || %s::jsonb
                        WHERE id = %s;
                        """,
                        (status, Jsonb(metadata), source_id),
                    )
                else:
                    await cur.execute(
                        "UPDATE companion_sources SET status = %s WHERE id = %s;",
                        (status, source_id),
                    )
            await conn.commit()

    async def load_video_features_for_linking(
        self,
        workspace_id: UUID,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Load video_segments and visual_frames (with text embeddings) for linking and drift."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, segment_index, start_sec, end_sec, text,
                           embedding::text AS embedding
                    FROM video_segments
                    WHERE workspace_id = %s
                    ORDER BY start_sec ASC;
                    """,
                    (workspace_id,),
                )
                segs = [dict(r) for r in await cur.fetchall()]

                await cur.execute(
                    """
                    SELECT id, timestamp_sec, frame_url, frame_type, caption, ocr_text,
                           detected_symbols, detected_files,
                           text_embedding::text AS text_embedding
                    FROM visual_frames
                    WHERE workspace_id = %s
                    ORDER BY timestamp_sec ASC;
                    """,
                    (workspace_id,),
                )
                frames = [dict(r) for r in await cur.fetchall()]
        return segs, frames

    async def save_companion_chunks(
        self,
        workspace_id: UUID,
        source_id: UUID,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Atomically replace companion_chunks for a source via bulk Postgres COPY."""
        inserted: list[dict[str, Any]] = []
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM companion_chunks WHERE source_id = %s;",
                        (source_id,),
                    )
                    if chunks:
                        async with cur.copy(
                            """
                            COPY companion_chunks (
                                id, workspace_id, source_id, source_type, locator,
                                title_or_symbol, chunk_type, start_pos, end_pos,
                                content, preview_image_url, metadata, embedding
                            ) FROM STDIN
                            """
                        ) as copy:
                            for ch in chunks:
                                cid = ch.get("id") or uuid4()
                                meta = dict(ch.get("metadata") or {})
                                row = {
                                    "id": cid,
                                    "workspace_id": workspace_id,
                                    "source_id": source_id,
                                    "source_type": str(ch["source_type"]),
                                    "locator": str(ch["locator"]),
                                    "title_or_symbol": ch.get("title_or_symbol"),
                                    "chunk_type": str(ch["chunk_type"]),
                                    "start_pos": int(ch["start_pos"]),
                                    "end_pos": int(ch["end_pos"]),
                                    "content": str(ch["content"]),
                                    "preview_image_url": ch.get("preview_image_url"),
                                    "metadata": meta,
                                    "embedding": str(ch["embedding_literal"]),
                                }
                                inserted.append(row)
                                await copy.write_row(
                                    (
                                        cid,
                                        workspace_id,
                                        source_id,
                                        row["source_type"],
                                        row["locator"],
                                        row["title_or_symbol"],
                                        row["chunk_type"],
                                        row["start_pos"],
                                        row["end_pos"],
                                        row["content"],
                                        row["preview_image_url"],
                                        Jsonb(meta),
                                        row["embedding"],
                                    )
                                )
        return inserted

    async def load_companion_chunks_for_linking(
        self,
        workspace_id: UUID,
        *,
        source_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Load companion_chunks (with embedding text) for cross-modal linking."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if source_type is not None:
                    await cur.execute(
                        """
                        SELECT id, workspace_id, source_id, source_type, locator,
                               title_or_symbol, chunk_type, start_pos, end_pos,
                               content, preview_image_url, metadata,
                               embedding::text AS embedding
                        FROM companion_chunks
                        WHERE workspace_id = %s AND source_type = %s
                        ORDER BY locator ASC, start_pos ASC;
                        """,
                        (workspace_id, source_type),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT id, workspace_id, source_id, source_type, locator,
                               title_or_symbol, chunk_type, start_pos, end_pos,
                               content, preview_image_url, metadata,
                               embedding::text AS embedding
                        FROM companion_chunks
                        WHERE workspace_id = %s
                        ORDER BY source_type ASC, locator ASC, start_pos ASC;
                        """,
                        (workspace_id,),
                    )
                rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def save_cross_modal_links(
        self,
        workspace_id: UUID,
        source_type: str,
        links: list[dict[str, Any]],
        heatmap_updates: dict[str, str],
    ) -> int:
        """Replace cross_modal_links for (workspace_id, source_type) and update heatmap colors."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        DELETE FROM cross_modal_links
                        WHERE workspace_id = %s AND source_type = %s;
                        """,
                        (workspace_id, source_type),
                    )
                    if links:
                        async with cur.copy(
                            """
                            COPY cross_modal_links (
                                id, workspace_id, video_segment_id, visual_frame_id,
                                companion_chunk_id, source_type, start_sec, end_sec,
                                score, match_type, matched_terms, is_primary_follow_along
                            ) FROM STDIN
                            """
                        ) as copy:
                            for link in links:
                                await copy.write_row(
                                    (
                                        uuid4(),
                                        workspace_id,
                                        link.get("video_segment_id"),
                                        link.get("visual_frame_id"),
                                        link["companion_chunk_id"],
                                        str(link["source_type"]),
                                        float(link["start_sec"]),
                                        float(link["end_sec"]),
                                        float(link["score"]),
                                        str(link["match_type"]),
                                        list(link.get("matched_terms") or []),
                                        bool(link.get("is_primary_follow_along", False)),
                                    )
                                )
                    if heatmap_updates:
                        await cur.execute(
                            """
                            UPDATE workspaces
                            SET heatmap_color_map =
                                COALESCE(heatmap_color_map, '{}'::jsonb) || %s::jsonb,
                                updated_at = NOW()
                            WHERE id = %s;
                            """,
                            (Jsonb(heatmap_updates), workspace_id),
                        )
        return len(links)

    async def save_code_drift_events(
        self,
        workspace_id: UUID,
        source_id: UUID,
        events: list[dict[str, Any]],
    ) -> int:
        """Replace code_drift_events for a GitHub companion source."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM code_drift_events WHERE source_id = %s;",
                        (source_id,),
                    )
                    for ev in events:
                        await cur.execute(
                            """
                            INSERT INTO code_drift_events (
                                workspace_id, source_id, timestamp_sec, source_channel,
                                video_symbol, video_file_hint, drift_status,
                                current_chunk_id, commit_sha, commit_date, explanation
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                            """,
                            (
                                workspace_id,
                                source_id,
                                float(ev["timestamp_sec"]),
                                str(ev["source_channel"]),
                                str(ev["video_symbol"]),
                                ev.get("video_file_hint"),
                                str(ev["drift_status"]),
                                ev.get("current_chunk_id"),
                                ev.get("commit_sha"),
                                ev.get("commit_date"),
                                str(ev["explanation"]),
                            ),
                        )
        return len(events)

    async def list_workspace_drift(
        self,
        slug: str,
        *,
        drift_status: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """List code_drift_events enriched with current AST chunk metadata."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT id FROM workspaces WHERE slug = %s;", (slug,))
                ws = await cur.fetchone()
                if ws is None:
                    return None
                ws_id: UUID = ws["id"]

                if drift_status is not None:
                    await cur.execute(
                        """
                        SELECT
                            e.id, e.source_id, e.timestamp_sec, e.source_channel,
                            e.video_symbol, e.video_file_hint, e.drift_status,
                            e.current_chunk_id, e.commit_sha, e.commit_date, e.explanation,
                            c.locator AS current_locator,
                            c.title_or_symbol AS current_symbol,
                            c.start_pos AS current_start_pos,
                            c.end_pos AS current_end_pos
                        FROM code_drift_events e
                        LEFT JOIN companion_chunks c ON c.id = e.current_chunk_id
                        WHERE e.workspace_id = %s AND e.drift_status = %s
                        ORDER BY e.timestamp_sec ASC;
                        """,
                        (ws_id, drift_status),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT
                            e.id, e.source_id, e.timestamp_sec, e.source_channel,
                            e.video_symbol, e.video_file_hint, e.drift_status,
                            e.current_chunk_id, e.commit_sha, e.commit_date, e.explanation,
                            c.locator AS current_locator,
                            c.title_or_symbol AS current_symbol,
                            c.start_pos AS current_start_pos,
                            c.end_pos AS current_end_pos
                        FROM code_drift_events e
                        LEFT JOIN companion_chunks c ON c.id = e.current_chunk_id
                        WHERE e.workspace_id = %s
                        ORDER BY e.timestamp_sec ASC;
                        """,
                        (ws_id,),
                    )
                rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def get_workspace_timeline(self, slug: str) -> dict[str, Any] | None:
        """Fetch unified timeline payload: chapters, keyframes, follow-along, heatmap, drift."""
        ws = await self.get_workspace_by_slug(slug)
        if ws is None:
            return None
        ws_id: UUID = ws["id"]
        keyframes = await self.list_visual_frames(slug) or []
        drift_events = await self.list_workspace_drift(slug) or []

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        l.id AS link_id,
                        c.source_id,
                        l.source_type,
                        l.companion_chunk_id,
                        c.locator,
                        c.title_or_symbol,
                        c.chunk_type,
                        c.start_pos,
                        c.end_pos,
                        c.preview_image_url,
                        l.start_sec,
                        l.end_sec,
                        l.score,
                        l.match_type,
                        l.matched_terms
                    FROM cross_modal_links l
                    JOIN companion_chunks c ON c.id = l.companion_chunk_id
                    WHERE l.workspace_id = %s AND l.is_primary_follow_along = TRUE
                    ORDER BY l.source_type ASC, l.start_sec ASC;
                    """,
                    (ws_id,),
                )
                follow_along = [dict(r) for r in await cur.fetchall()]

        comp_types = {str(c["source_type"]) for c in ws["companions"]}
        if "pdf" in comp_types and "github" in comp_types:
            mode = "video_both"
        elif "pdf" in comp_types:
            mode = "video_pdf"
        elif "github" in comp_types:
            mode = "video_github"
        else:
            mode = "video_only"

        return {
            "workspace_slug": ws["slug"],
            "title": ws["title"],
            "status": ws["status"],
            "operating_mode": mode,
            "video_source_type": ws["video_source_type"],
            "video_url": ws["video_url"],
            "video_duration_sec": ws["video_duration_sec"],
            "heatmap_color_map": ws["heatmap_color_map"],
            "companions": ws["companions"],
            "chapters": ws["chapters"],
            "keyframes": keyframes,
            "follow_along": follow_along,
            "drift_events": drift_events,
        }

    async def get_companion_item(
        self,
        slug: str,
        source_id: UUID,
        locator: str,
    ) -> dict[str, Any] | None:
        """Fetch all chunk metadata for a companion file path or PDF page locator."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT cs.id, cs.workspace_id, cs.source_type, cs.title,
                           cs.source_url, cs.metadata
                    FROM companion_sources cs
                    JOIN workspaces w ON w.id = cs.workspace_id
                    WHERE w.slug = %s AND cs.id = %s;
                    """,
                    (slug, source_id),
                )
                source = await cur.fetchone()
                if source is None:
                    return None

                await cur.execute(
                    """
                    SELECT id, locator, title_or_symbol, chunk_type, start_pos, end_pos,
                           content, preview_image_url, metadata
                    FROM companion_chunks
                    WHERE source_id = %s AND locator = %s
                    ORDER BY start_pos ASC;
                    """,
                    (source_id, locator),
                )
                chunks = [dict(r) for r in await cur.fetchall()]
        if not chunks:
            return None
        return {
            "workspace_slug": slug,
            "workspace_id": source["workspace_id"],
            "source_id": source["id"],
            "source_type": source["source_type"],
            "title": source["title"],
            "source_metadata": dict(source["metadata"] or {}),
            "locator": locator,
            "chunks": chunks,
        }

    # --- Phase 5: Parallel Multi-Modal Search Queries ---

    @staticmethod
    def _lexical_terms(query_text: str) -> list[str]:
        tokens = re.findall(r"[A-Za-z0-9_]{2,}", query_text.lower())
        return list(dict.fromkeys(tokens))[:12]

    async def search_video_segments_dense(
        self,
        workspace_id: UUID,
        vector_literal: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """HNSW cosine similarity search over spoken video_segments."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        s.id,
                        s.segment_index,
                        s.start_sec,
                        s.end_sec,
                        s.text,
                        ch.title AS chapter_title,
                        GREATEST(0.0, 1.0 - (s.embedding <=> %s::vector))::float AS score
                    FROM video_segments s
                    LEFT JOIN video_chapters ch ON ch.id = s.chapter_id
                    WHERE s.workspace_id = %s
                    ORDER BY s.embedding <=> %s::vector ASC
                    LIMIT %s;
                    """,
                    (vector_literal, workspace_id, vector_literal, int(limit)),
                )
                return [dict(r) for r in await cur.fetchall()]

    async def search_video_segments_lexical(
        self,
        workspace_id: UUID,
        query_text: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """GIN full-text (with ILIKE fallback for numeric/code tokens) over video_segments."""
        terms = self._lexical_terms(query_text)
        if not terms:
            return []
        patterns = [f"%{t}%" for t in terms]
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    WITH q AS (
                        SELECT CASE
                            WHEN cardinality(tsvector_to_array(to_tsvector('english', %s))) > 0
                            THEN to_tsquery(
                                'english',
                                array_to_string(
                                    tsvector_to_array(to_tsvector('english', %s)),
                                    ' | '
                                )
                            )
                            ELSE NULL::tsquery
                        END AS tsq
                    )
                    SELECT
                        s.id,
                        s.segment_index,
                        s.start_sec,
                        s.end_sec,
                        s.text,
                        ch.title AS chapter_title,
                        (
                            CASE WHEN q.tsq IS NOT NULL AND s.fts @@ q.tsq
                                THEN ts_rank_cd(s.fts, q.tsq, 32)
                                ELSE 0.05
                            END
                        )::float AS score
                    FROM video_segments s
                    CROSS JOIN q
                    LEFT JOIN video_chapters ch ON ch.id = s.chapter_id
                    WHERE s.workspace_id = %s
                      AND (
                          (q.tsq IS NOT NULL AND s.fts @@ q.tsq)
                          OR s.text ILIKE ANY(%s)
                      )
                    ORDER BY score DESC, s.start_sec ASC
                    LIMIT %s;
                    """,
                    (query_text, query_text, workspace_id, patterns, int(limit)),
                )
                return [dict(r) for r in await cur.fetchall()]

    async def search_visual_frames_dense(
        self,
        workspace_id: UUID,
        vector_literal: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """HNSW cosine similarity search over visual_frames text_embedding (caption + OCR)."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        id, timestamp_sec, frame_url, frame_type, caption,
                        ocr_text, detected_symbols, detected_files,
                        GREATEST(0.0, 1.0 - (text_embedding <=> %s::vector))::float AS score
                    FROM visual_frames
                    WHERE workspace_id = %s
                    ORDER BY text_embedding <=> %s::vector ASC
                    LIMIT %s;
                    """,
                    (vector_literal, workspace_id, vector_literal, int(limit)),
                )
                return [dict(r) for r in await cur.fetchall()]

    async def search_visual_frames_siglip(
        self,
        workspace_id: UUID,
        vector_literal: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """HNSW cosine similarity search over raw SigLIP visual_embedding (non-speaker frames)."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        id, timestamp_sec, frame_url, frame_type, caption,
                        ocr_text, detected_symbols, detected_files,
                        GREATEST(0.0, 1.0 - (visual_embedding <=> %s::vector))::float AS score
                    FROM visual_frames
                    WHERE workspace_id = %s AND visual_embedding IS NOT NULL
                    ORDER BY visual_embedding <=> %s::vector ASC
                    LIMIT %s;
                    """,
                    (vector_literal, workspace_id, vector_literal, int(limit)),
                )
                return [dict(r) for r in await cur.fetchall()]

    async def search_visual_frames_lexical(
        self,
        workspace_id: UUID,
        query_text: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """GIN full-text + symbol/file ILIKE search over visual_frames."""
        terms = self._lexical_terms(query_text)
        if not terms:
            return []
        patterns = [f"%{t}%" for t in terms]
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    WITH q AS (
                        SELECT CASE
                            WHEN cardinality(tsvector_to_array(to_tsvector('english', %s))) > 0
                            THEN to_tsquery(
                                'english',
                                array_to_string(
                                    tsvector_to_array(to_tsvector('english', %s)),
                                    ' | '
                                )
                            )
                            ELSE NULL::tsquery
                        END AS tsq
                    )
                    SELECT
                        f.id, f.timestamp_sec, f.frame_url, f.frame_type, f.caption,
                        f.ocr_text, f.detected_symbols, f.detected_files,
                        (
                            CASE WHEN q.tsq IS NOT NULL AND f.fts @@ q.tsq
                                THEN ts_rank_cd(f.fts, q.tsq, 32)
                                ELSE 0.05
                            END
                        )::float AS score
                    FROM visual_frames f
                    CROSS JOIN q
                    WHERE f.workspace_id = %s
                      AND (
                          (q.tsq IS NOT NULL AND f.fts @@ q.tsq)
                          OR f.ocr_text ILIKE ANY(%s)
                          OR f.caption ILIKE ANY(%s)
                          OR array_to_string(f.detected_symbols, ' ') ILIKE ANY(%s)
                      )
                    ORDER BY score DESC, f.timestamp_sec ASC
                    LIMIT %s;
                    """,
                    (
                        query_text,
                        query_text,
                        workspace_id,
                        patterns,
                        patterns,
                        patterns,
                        int(limit),
                    ),
                )
                return [dict(r) for r in await cur.fetchall()]

    async def search_companion_chunks_dense(
        self,
        workspace_id: UUID,
        vector_literal: str,
        *,
        source_type: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """HNSW cosine similarity search over companion_chunks (PDF and/or GitHub)."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                if source_type is not None:
                    await cur.execute(
                        """
                        SELECT
                            id, source_id, source_type, locator, title_or_symbol,
                            chunk_type, start_pos, end_pos, content, preview_image_url,
                            metadata,
                            GREATEST(0.0, 1.0 - (embedding <=> %s::vector))::float AS score
                        FROM companion_chunks
                        WHERE workspace_id = %s AND source_type = %s
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s;
                        """,
                        (vector_literal, workspace_id, source_type, vector_literal, int(limit)),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT
                            id, source_id, source_type, locator, title_or_symbol,
                            chunk_type, start_pos, end_pos, content, preview_image_url,
                            metadata,
                            GREATEST(0.0, 1.0 - (embedding <=> %s::vector))::float AS score
                        FROM companion_chunks
                        WHERE workspace_id = %s
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT %s;
                        """,
                        (vector_literal, workspace_id, vector_literal, int(limit)),
                    )
                return [dict(r) for r in await cur.fetchall()]

    async def search_companion_chunks_lexical(
        self,
        workspace_id: UUID,
        query_text: str,
        *,
        source_type: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """GIN full-text + exact symbol boost search over companion_chunks."""
        terms = self._lexical_terms(query_text)
        if not terms:
            return []
        patterns = [f"%{t}%" for t in terms]
        query_clean = query_text.strip().lower()
        source_clause = "AND c.source_type = %s" if source_type is not None else ""
        params: list[Any] = [query_text, query_text, query_clean, workspace_id]
        if source_type is not None:
            params.append(source_type)
        params.extend([patterns, patterns, patterns, int(limit)])

        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    f"""
                    WITH q AS (
                        SELECT CASE
                            WHEN cardinality(tsvector_to_array(to_tsvector('english', %s))) > 0
                            THEN to_tsquery(
                                'english',
                                array_to_string(
                                    tsvector_to_array(to_tsvector('english', %s)),
                                    ' | '
                                )
                            )
                            ELSE NULL::tsquery
                        END AS tsq
                    )
                    SELECT
                        c.id, c.source_id, c.source_type, c.locator, c.title_or_symbol,
                        c.chunk_type, c.start_pos, c.end_pos, c.content, c.preview_image_url,
                        c.metadata,
                        (
                            CASE WHEN q.tsq IS NOT NULL AND c.fts @@ q.tsq
                                THEN ts_rank_cd(c.fts, q.tsq, 32)
                                ELSE 0.05
                            END
                            + CASE
                                WHEN LOWER(COALESCE(c.title_or_symbol, '')) = %s THEN 1.5
                                WHEN LOWER(COALESCE(c.metadata->>'symbol_short', ''))
                                     = LOWER(%s) THEN 1.25
                                ELSE 0.0
                            END
                        )::float AS score
                    FROM companion_chunks c
                    CROSS JOIN q
                    WHERE c.workspace_id = %s
                      {source_clause}
                      AND (
                          (q.tsq IS NOT NULL AND c.fts @@ q.tsq)
                          OR c.title_or_symbol ILIKE ANY(%s)
                          OR c.locator ILIKE ANY(%s)
                          OR c.content ILIKE ANY(%s)
                      )
                    ORDER BY score DESC, c.locator ASC, c.start_pos ASC
                    LIMIT %s;
                    """,
                    (
                        params[0],
                        params[1],
                        params[2],
                        query_clean,
                        *params[3:],
                    ),
                )
                return [dict(r) for r in await cur.fetchall()]

    async def fetch_links_for_search_hits(
        self,
        workspace_id: UUID,
        *,
        segment_ids: list[UUID],
        chunk_ids: list[UUID],
    ) -> tuple[dict[UUID, list[dict[str, Any]]], dict[UUID, float]]:
        """Batch-fetch linked companions for video hits and earliest video timestamp for chunks."""
        seg_links: dict[UUID, list[dict[str, Any]]] = {}
        chunk_video_sec: dict[UUID, float] = {}
        if not segment_ids and not chunk_ids:
            return seg_links, chunk_video_sec

        async def _fetch_seg_links() -> dict[UUID, list[dict[str, Any]]]:
            out: dict[UUID, list[dict[str, Any]]] = {}
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        SELECT
                            l.video_segment_id,
                            l.companion_chunk_id,
                            c.source_id,
                            l.source_type,
                            c.locator,
                            c.title_or_symbol,
                            c.start_pos,
                            c.end_pos,
                            l.score,
                            l.matched_terms
                        FROM cross_modal_links l
                        JOIN companion_chunks c ON c.id = l.companion_chunk_id
                        WHERE l.workspace_id = %s
                          AND l.video_segment_id = ANY(%s)
                        ORDER BY l.is_primary_follow_along DESC, l.score DESC;
                        """,
                        (workspace_id, segment_ids),
                    )
                    for row in await cur.fetchall():
                        sid = row["video_segment_id"]
                        if sid is not None:
                            out.setdefault(sid, []).append(dict(row))
            return out

        async def _fetch_chunk_secs() -> dict[UUID, float]:
            out: dict[UUID, float] = {}
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        SELECT
                            companion_chunk_id,
                            MIN(start_sec) AS earliest_sec
                        FROM cross_modal_links
                        WHERE workspace_id = %s
                          AND companion_chunk_id = ANY(%s)
                        GROUP BY companion_chunk_id;
                        """,
                        (workspace_id, chunk_ids),
                    )
                    for row in await cur.fetchall():
                        out[row["companion_chunk_id"]] = float(row["earliest_sec"])
            return out

        if segment_ids and chunk_ids:
            seg_links, chunk_video_sec = await asyncio.gather(
                _fetch_seg_links(),
                _fetch_chunk_secs(),
            )
        elif segment_ids:
            seg_links = await _fetch_seg_links()
        else:
            chunk_video_sec = await _fetch_chunk_secs()

        return seg_links, chunk_video_sec

    async def finalize_job_failed(
        self,
        job_id: UUID,
        workspace_id: UUID,
        *,
        error_message: str,
        wall_clock_ms: int | None,
        completed_at: datetime,
    ) -> None:
        """Mark job and workspace FAILED with a clear error message."""
        truncated = error_message[:1000]
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE ingestion_jobs
                        SET status = 'FAILED',
                            current_stage_detail = 'Failed',
                            error_message = %s,
                            wall_clock_ms = COALESCE(%s, wall_clock_ms),
                            completed_at = %s
                        WHERE id = %s;
                        """,
                        (truncated, wall_clock_ms, completed_at, job_id),
                    )
                    await cur.execute(
                        """
                        UPDATE workspaces
                        SET status = 'FAILED', updated_at = NOW()
                        WHERE id = %s;
                        """,
                        (workspace_id,),
                    )

    async def get_workspace_trace(
        self,
        slug: str,
        job_id: UUID | None = None,
    ) -> dict[str, Any] | None:
        """Fetch full job waterfall trace spans and metrics for a workspace."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT id, slug, status FROM workspaces WHERE slug = %s;",
                    (slug,),
                )
                workspace = await cur.fetchone()
                if workspace is None:
                    return None

                ws_id: UUID = workspace["id"]
                if job_id is not None:
                    await cur.execute(
                        "SELECT * FROM ingestion_jobs WHERE id = %s AND workspace_id = %s;",
                        (job_id, ws_id),
                    )
                else:
                    await cur.execute(
                        """
                        SELECT * FROM ingestion_jobs
                        WHERE workspace_id = %s
                        ORDER BY created_at DESC
                        LIMIT 1;
                        """,
                        (ws_id,),
                    )
                job_row = await cur.fetchone()
                if job_row is None:
                    return None

        spans = await self.list_trace_spans(job_row["id"])
        job_dict = _job_row_to_dict(job_row)
        assert job_dict is not None

        cumulative_ms = job_dict["cumulative_compute_ms"]
        if cumulative_ms is None:
            cumulative_ms = sum(int(s["duration_ms"]) for s in spans)
        wall_ms = job_dict["wall_clock_ms"]
        if wall_ms is None and spans:
            wall_ms = max(int(s["end_offset_ms"]) for s in spans)
        speedup = (
            round(float(cumulative_ms) / max(float(wall_ms), 1.0), 2)
            if wall_ms is not None and wall_ms > 0
            else 1.0
        )
        total_cost = job_dict["estimated_cost_usd"]
        if total_cost is None:
            total_cost = round(sum(float(s["estimated_cost_usd"]) for s in spans), 6)

        return {
            "workspace_id": ws_id,
            "workspace_slug": workspace["slug"],
            "workspace_status": workspace["status"],
            "job_id": job_dict["id"],
            "job_kind": job_dict["job_kind"],
            "job_status": job_dict["status"],
            "progress_pct": job_dict["progress_pct"],
            "current_stage_detail": job_dict["current_stage_detail"],
            "wall_clock_ms": wall_ms,
            "cumulative_compute_ms": cumulative_ms,
            "parallel_speedup_ratio": speedup,
            "peak_worker_count": int(job_dict["peak_worker_count"] or 1),
            "estimated_cost_usd": float(total_cost),
            "error_message": job_dict["error_message"],
            "started_at": job_dict["started_at"],
            "completed_at": job_dict["completed_at"],
            "counts": {
                "video_segments": int(job_dict["video_segments_count"] or 0),
                "visual_frames": int(job_dict["visual_frames_count"] or 0),
                "companion_chunks": int(job_dict["companion_chunks_count"] or 0),
                "cross_links": int(job_dict["cross_links_count"] or 0),
                "drift_events": int(job_dict["drift_events_count"] or 0),
            },
            "spans": spans,
        }

    # --- Phase 8: Optional Accounts, Workspace Delete & Eval Runs ---

    async def delete_workspace(self, workspace_id: UUID) -> None:
        """Delete a workspace and cascade all dependent records."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM workspaces WHERE id = %s;", (workspace_id,))

    async def create_user(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
    ) -> dict[str, Any]:
        """Insert a new user account, raising ValueError if the email already exists."""
        from psycopg.errors import UniqueViolation

        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO users (email, display_name, password_hash)
                        VALUES (%s, %s, %s)
                        RETURNING id, email, display_name, password_hash, created_at;
                        """,
                        (email, display_name, password_hash),
                    )
                    row = await cur.fetchone()
        except UniqueViolation as exc:
            raise ValueError("An account with this email already exists.") from exc
        if row is None:
            raise RuntimeError("Failed to create user record.")
        return dict(row)

    async def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        """Fetch a user row including password hash by normalized email."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT id, email, display_name, password_hash, created_at
                    FROM users
                    WHERE email = %s;
                    """,
                    (email,),
                )
                row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def create_user_session(
        self,
        *,
        user_id: UUID,
        token_hash: str,
        expires_at: datetime,
    ) -> None:
        """Persist a hashed opaque session token."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO user_sessions (user_id, token_hash, expires_at)
                    VALUES (%s, %s, %s);
                    """,
                    (user_id, token_hash, expires_at),
                )

    async def get_user_by_session_token_hash(self, token_hash: str) -> dict[str, Any] | None:
        """Return the active user owning an unexpired session token hash."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT u.id, u.email, u.display_name, u.created_at
                    FROM user_sessions s
                    JOIN users u ON u.id = s.user_id
                    WHERE s.token_hash = %s AND s.expires_at > NOW();
                    """,
                    (token_hash,),
                )
                row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def delete_user_session(self, token_hash: str) -> None:
        """Revoke a session token by its hash."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM user_sessions WHERE token_hash = %s;",
                    (token_hash,),
                )

    async def insert_eval_run(
        self,
        *,
        run_label: str,
        retrieval_mode: str,
        dataset_size: int,
        recall_at_5: float,
        visual_recall_at_5: float | None,
        mrr_at_10: float,
        p95_latency_ms: float,
        copilot_block1_faithfulness: float | None = None,
        avg_cost_per_hour_usd: float | None = None,
    ) -> dict[str, Any]:
        """Persist one retrieval ablation row in eval_runs."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO eval_runs (
                        run_label, retrieval_mode, dataset_size,
                        recall_at_5, visual_recall_at_5, mrr_at_10,
                        p95_latency_ms, copilot_block1_faithfulness, avg_cost_per_hour_usd
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING
                        id, run_label, retrieval_mode, dataset_size,
                        recall_at_5, visual_recall_at_5, mrr_at_10,
                        p95_latency_ms, copilot_block1_faithfulness,
                        avg_cost_per_hour_usd, created_at;
                    """,
                    (
                        run_label,
                        retrieval_mode,
                        dataset_size,
                        recall_at_5,
                        visual_recall_at_5,
                        mrr_at_10,
                        p95_latency_ms,
                        copilot_block1_faithfulness,
                        avg_cost_per_hour_usd,
                    ),
                )
                row = await cur.fetchone()
        if row is None:
            raise RuntimeError("Failed to insert eval_runs row.")
        cost = row.get("avg_cost_per_hour_usd")
        return {**dict(row), "avg_cost_per_hour_usd": float(cost) if cost is not None else None}

    async def update_eval_run_copilot_faithfulness(
        self,
        run_label: str,
        faithfulness: float,
    ) -> None:
        """Attach Copilot Part-1 faithfulness to the hybrid_rrf_rerank row of a run."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE eval_runs
                    SET copilot_block1_faithfulness = %s
                    WHERE run_label = %s AND retrieval_mode = 'hybrid_rrf_rerank';
                    """,
                    (faithfulness, run_label),
                )

    async def list_latest_eval_runs(self, run_label: str | None = None) -> list[dict[str, Any]]:
        """Return all retrieval mode rows for the specified or most recent eval run_label."""
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                target_label = run_label
                if not target_label:
                    await cur.execute(
                        """
                        SELECT run_label
                        FROM eval_runs
                        GROUP BY run_label
                        ORDER BY MAX(created_at) DESC
                        LIMIT 1;
                        """
                    )
                    latest = await cur.fetchone()
                    if latest is None:
                        return []
                    target_label = str(latest["run_label"])

                await cur.execute(
                    """
                    SELECT
                        id, run_label, retrieval_mode, dataset_size,
                        recall_at_5, visual_recall_at_5, mrr_at_10,
                        p95_latency_ms, copilot_block1_faithfulness,
                        avg_cost_per_hour_usd, created_at
                    FROM eval_runs
                    WHERE run_label = %s
                    ORDER BY CASE retrieval_mode
                        WHEN 'vector_only' THEN 1
                        WHEN 'lexical_only' THEN 2
                        WHEN 'visual_only' THEN 3
                        WHEN 'hybrid_rrf' THEN 4
                        WHEN 'hybrid_rrf_rerank' THEN 5
                        ELSE 6
                    END ASC;
                    """,
                    (target_label,),
                )
                rows = await cur.fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            cost = row.get("avg_cost_per_hour_usd")
            out.append(
                {**dict(row), "avg_cost_per_hour_usd": float(cost) if cost is not None else None}
            )
        return out
