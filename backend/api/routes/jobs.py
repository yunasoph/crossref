"""SSE streaming endpoint for real-time job progress and trace spans."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from backend.api.deps import get_repository, require_db_configured
from backend.db.repository import WorkspaceRepository

router = APIRouter(
    prefix="/jobs",
    tags=["jobs"],
    dependencies=[Depends(require_db_configured)],
)

_TERMINAL_STATUSES = frozenset({"READY", "FAILED"})


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


@router.get("/{job_id}/events")
async def stream_job_events(
    job_id: UUID,
    request: Request,
    poll_interval_sec: float = 0.5,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
) -> StreamingResponse:
    """Stream live job progress percentage and job_trace_spans updates over SSE."""
    initial_job = await repo.get_job(job_id)
    if initial_job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' was not found.",
        )

    bounded_interval = max(0.05, min(poll_interval_sec, 5.0))

    async def _event_generator() -> AsyncIterator[str]:
        last_progress_sig: tuple[object, ...] | None = None
        seen_spans: dict[str, tuple[object, ...]] = {}

        while True:
            if await request.is_disconnected():
                break

            job = await repo.get_job(job_id)
            if job is None:
                yield _format_sse("failed", {"job_id": str(job_id), "error_message": "Job removed"})
                break

            progress_sig = (
                job["status"],
                job["progress_pct"],
                job.get("current_stage_detail"),
                job.get("peak_worker_count"),
            )
            if progress_sig != last_progress_sig:
                last_progress_sig = progress_sig
                yield _format_sse(
                    "progress",
                    {
                        "job_id": str(job["id"]),
                        "status": job["status"],
                        "progress_pct": job["progress_pct"],
                        "current_stage_detail": job.get("current_stage_detail"),
                        "peak_worker_count": job.get("peak_worker_count"),
                    },
                )

            spans = await repo.list_trace_spans(job_id)
            for span in spans:
                span_key = str(span["id"])
                span_sig = (
                    span["status"],
                    span["end_offset_ms"],
                    span["estimated_cost_usd"],
                )
                if seen_spans.get(span_key) != span_sig:
                    seen_spans[span_key] = span_sig
                    yield _format_sse(
                        "span",
                        {
                            "id": span_key,
                            "stage": span["stage"],
                            "label": span["label"],
                            "worker_id": span["worker_id"],
                            "hardware_tier": span["hardware_tier"],
                            "start_offset_ms": span["start_offset_ms"],
                            "end_offset_ms": span["end_offset_ms"],
                            "duration_ms": span["duration_ms"],
                            "cold_start_ms": span["cold_start_ms"],
                            "status": span["status"],
                            "estimated_cost_usd": span["estimated_cost_usd"],
                        },
                    )

            if job["status"] in _TERMINAL_STATUSES:
                event_name = "complete" if job["status"] == "READY" else "failed"
                yield _format_sse(
                    event_name,
                    {
                        "job_id": str(job["id"]),
                        "status": job["status"],
                        "progress_pct": job["progress_pct"],
                        "video_segments_count": job.get("video_segments_count") or 0,
                        "visual_frames_count": job.get("visual_frames_count") or 0,
                        "companion_chunks_count": job.get("companion_chunks_count") or 0,
                        "cross_links_count": job.get("cross_links_count") or 0,
                        "drift_events_count": job.get("drift_events_count") or 0,
                        "peak_worker_count": job.get("peak_worker_count") or 1,
                        "wall_clock_ms": job.get("wall_clock_ms"),
                        "cumulative_compute_ms": job.get("cumulative_compute_ms"),
                        "estimated_cost_usd": job.get("estimated_cost_usd"),
                        "error_message": job.get("error_message"),
                    },
                )
                break

            await asyncio.sleep(bounded_interval)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
