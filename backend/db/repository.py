"""Async PostgreSQL repository for CrossRef Phase 1 workspace and health queries."""

from __future__ import annotations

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
        video_segments_count: int,
        visual_frames_count: int = 0,
        peak_worker_count: int,
        wall_clock_ms: int,
        cumulative_compute_ms: int,
        estimated_cost_usd: float,
        completed_at: datetime,
    ) -> None:
        """Mark job and workspace READY with final timing, speedup, and cost metrics."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE ingestion_jobs
                        SET status = 'READY',
                            progress_pct = 100,
                            current_stage_detail = 'Ready',
                            video_segments_count = %s,
                            visual_frames_count = %s,
                            peak_worker_count = %s,
                            wall_clock_ms = %s,
                            cumulative_compute_ms = %s,
                            estimated_cost_usd = %s,
                            error_message = NULL,
                            completed_at = %s
                        WHERE id = %s;
                        """,
                        (
                            int(video_segments_count),
                            int(visual_frames_count),
                            max(1, int(peak_worker_count)),
                            max(0, int(wall_clock_ms)),
                            max(0, int(cumulative_compute_ms)),
                            round(float(estimated_cost_usd), 6),
                            completed_at,
                            job_id,
                        ),
                    )
                    await cur.execute(
                        """
                        UPDATE workspaces
                        SET status = 'READY', updated_at = NOW()
                        WHERE id = %s;
                        """,
                        (workspace_id,),
                    )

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
