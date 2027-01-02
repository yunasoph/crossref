"""Shared pytest fixtures for CrossRef backend tests."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.config import Settings
from backend.db.repository import slugify
from backend.main import create_app
from backend.retrieval.encoders import EncodedQuery
from backend.retrieval.nli_verifier import (
    AnswerVerificationResult,
    NliVerdict,
    SentenceVerification,
    classify_entailment,
    extract_inline_citations,
    is_explicit_abstention,
    split_claim_sentences,
)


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
        self._companion_chunks: dict[UUID, list[dict[str, Any]]] = {}
        self._cross_links: dict[tuple[UUID, str], list[dict[str, Any]]] = {}
        self._drift_events: dict[UUID, list[dict[str, Any]]] = {}
        self._users: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._eval_runs: list[dict[str, Any]] = []
        self.dispatched_jobs: list[tuple[UUID, UUID]] = []
        self.dispatched_companions: list[tuple[UUID, UUID, UUID]] = []

    async def ping_db(self) -> tuple[bool, bool, float | None]:
        if not self.db_healthy:
            raise ConnectionError("Simulated Neon timeout")
        return True, self.pgvector_installed, 12.4

    async def list_workspaces(
        self,
        limit: int = 50,
        viewer_user_id: UUID | None = None,
    ) -> list[dict[str, Any]]:
        items = [
            w
            for w in self._workspaces.values()
            if w["is_public_demo"]
            or w.get("owner_user_id") is None
            or (viewer_user_id is not None and w.get("owner_user_id") == viewer_user_id)
        ]
        items.sort(
            key=lambda w: (
                1 if (viewer_user_id is not None and w.get("owner_user_id") == viewer_user_id) else 0,
                1 if w["is_public_demo"] else 0,
                w["created_at"],
            ),
            reverse=True,
        )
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
                    "owner_user_id": ws.get("owner_user_id"),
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

    async def get_workspace_access(self, slug: str) -> dict[str, Any] | None:
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        return {
            "id": ws["id"],
            "title": ws["title"],
            "is_public_demo": bool(ws["is_public_demo"]),
            "owner_user_id": ws.get("owner_user_id"),
        }

    async def get_workspace_id_by_slug(self, slug: str) -> UUID | None:
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        ws_id: UUID = ws["id"]
        return ws_id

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
        owner_user_id: UUID | None = None,
        is_public_demo: bool = False,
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
            "is_public_demo": bool(is_public_demo),
            "owner_user_id": owner_user_id,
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
        job = self._jobs[job_id]
        job["status"] = "READY"
        job["progress_pct"] = 100
        job["current_stage_detail"] = "Ready"
        if not preserve_workspace_ready:
            job["video_segments_count"] = int(video_segments_count)
            job["visual_frames_count"] = int(visual_frames_count)
        job["companion_chunks_count"] = int(companion_chunks_count)
        job["cross_links_count"] = int(cross_links_count)
        job["drift_events_count"] = int(drift_events_count)
        job["peak_worker_count"] = max(1, int(peak_worker_count))
        job["wall_clock_ms"] = int(wall_clock_ms)
        job["cumulative_compute_ms"] = int(cumulative_compute_ms)
        job["estimated_cost_usd"] = round(float(estimated_cost_usd), 6)
        job["error_message"] = None
        job["completed_at"] = completed_at
        if not preserve_workspace_ready:
            ws = await self.get_workspace_by_id(workspace_id)
            if ws is not None:
                ws["status"] = "READY"
                ws["updated_at"] = completed_at

    async def create_attach_companion_job(
        self,
        slug: str,
        *,
        source_type: str,
        title: str,
        source_url: str,
    ) -> tuple[dict[str, Any], dict[str, Any], UUID] | None:
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        now = datetime.now(UTC)
        comp = {
            "id": uuid4(),
            "workspace_id": ws["id"],
            "source_type": source_type,
            "title": title,
            "source_url": source_url,
            "metadata": {},
            "status": "QUEUED",
            "created_at": now,
        }
        ws["companions"].append(comp)
        job_id = uuid4()
        job = {
            "id": job_id,
            "workspace_id": ws["id"],
            "job_kind": "ATTACH_COMPANION",
            "status": "QUEUED",
            "progress_pct": 0,
            "current_stage_detail": "Queued companion ingestion",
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
        self._jobs[job_id] = job
        ws["latest_job"] = job
        return ws, comp, job_id

    async def create_ready_companion_source(
        self,
        workspace_id: UUID,
        *,
        source_type: str,
        title: str,
        source_url: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ws = await self.get_workspace_by_id(workspace_id)
        if ws is None:
            raise RuntimeError(f"Workspace '{workspace_id}' was not found.")
        comp = {
            "id": uuid4(),
            "workspace_id": workspace_id,
            "source_type": source_type,
            "title": title,
            "source_url": source_url,
            "metadata": dict(metadata or {}),
            "status": "READY",
            "created_at": datetime.now(UTC),
        }
        ws["companions"].append(comp)
        return dict(comp)

    async def delete_companion_source(
        self,
        workspace_id: UUID,
        source_id: UUID,
    ) -> bool:
        ws = await self.get_workspace_by_id(workspace_id)
        if ws is None:
            return False
        before = len(ws["companions"])
        ws["companions"] = [c for c in ws["companions"] if c["id"] != source_id]
        if len(ws["companions"]) == before:
            return False
        removed_chunks = self._companion_chunks.pop(source_id, [])
        removed_chunk_ids = {ch["id"] for ch in removed_chunks}
        self._drift_events.pop(source_id, None)
        if removed_chunk_ids:
            for key in list(self._cross_links.keys()):
                if key[0] == workspace_id:
                    self._cross_links[key] = [
                        lnk
                        for lnk in self._cross_links[key]
                        if lnk.get("companion_chunk_id") not in removed_chunk_ids
                    ]
        return True

    async def list_companion_sources(self, workspace_id: UUID) -> list[dict[str, Any]]:
        ws = await self.get_workspace_by_id(workspace_id)
        return list(ws["companions"]) if ws is not None else []

    async def get_companion_source(
        self,
        workspace_id: UUID,
        source_id: UUID,
    ) -> dict[str, Any] | None:
        for comp in await self.list_companion_sources(workspace_id):
            if comp["id"] == source_id:
                return comp
        return None

    async def update_companion_source_status(
        self,
        source_id: UUID,
        *,
        status: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        for ws in self._workspaces.values():
            for comp in ws["companions"]:
                if comp["id"] == source_id:
                    comp["status"] = status
                    if metadata is not None:
                        comp["metadata"] = {**(comp.get("metadata") or {}), **metadata}
                    return

    async def load_video_features_for_linking(
        self,
        workspace_id: UUID,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        segs = [
            {
                "id": s.get("id") or uuid4(),
                "segment_index": s["segment_index"],
                "start_sec": s["start_sec"],
                "end_sec": s["end_sec"],
                "text": s["text"],
                "embedding": s["embedding_literal"],
            }
            for s in self._segments.get(workspace_id, [])
        ]
        frames = [
            {
                "id": f["id"],
                "timestamp_sec": f["timestamp_sec"],
                "frame_url": f["frame_url"],
                "frame_type": f["frame_type"],
                "caption": f["caption"],
                "ocr_text": f["ocr_text"],
                "detected_symbols": f["detected_symbols"],
                "detected_files": f["detected_files"],
                "text_embedding": f["text_embedding_literal"],
            }
            for f in self._frames.get(workspace_id, [])
        ]
        return segs, frames

    async def save_companion_chunks(
        self,
        workspace_id: UUID,
        source_id: UUID,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        stored: list[dict[str, Any]] = []
        for ch in chunks:
            stored.append(
                {
                    "id": ch.get("id") or uuid4(),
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
                    "metadata": dict(ch.get("metadata") or {}),
                    "embedding": str(ch["embedding_literal"]),
                }
            )
        self._companion_chunks[source_id] = stored
        return stored

    async def load_companion_chunks_for_linking(
        self,
        workspace_id: UUID,
        *,
        source_type: str | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for chunks in self._companion_chunks.values():
            for ch in chunks:
                if ch["workspace_id"] != workspace_id:
                    continue
                if source_type is not None and ch["source_type"] != source_type:
                    continue
                rows.append(dict(ch))
        return rows

    async def save_cross_modal_links(
        self,
        workspace_id: UUID,
        source_type: str,
        links: list[dict[str, Any]],
        heatmap_updates: dict[str, str],
    ) -> int:
        stored = [{"id": uuid4(), **lnk} for lnk in links]
        self._cross_links[(workspace_id, source_type)] = stored
        ws = await self.get_workspace_by_id(workspace_id)
        if ws is not None and heatmap_updates:
            ws["heatmap_color_map"] = {**(ws.get("heatmap_color_map") or {}), **heatmap_updates}
        return len(stored)

    async def save_code_drift_events(
        self,
        workspace_id: UUID,
        source_id: UUID,
        events: list[dict[str, Any]],
    ) -> int:
        stored = [
            {
                "id": uuid4(),
                "workspace_id": workspace_id,
                "source_id": source_id,
                **ev,
            }
            for ev in events
        ]
        self._drift_events[source_id] = stored
        return len(stored)

    async def list_workspace_drift(
        self,
        slug: str,
        *,
        drift_status: str | None = None,
    ) -> list[dict[str, Any]] | None:
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        ws_id = ws["id"]
        chunk_by_id: dict[UUID, dict[str, Any]] = {}
        for chunks in self._companion_chunks.values():
            for ch in chunks:
                chunk_by_id[ch["id"]] = ch

        out: list[dict[str, Any]] = []
        for events in self._drift_events.values():
            for ev in events:
                if ev["workspace_id"] != ws_id:
                    continue
                if drift_status is not None and ev["drift_status"] != drift_status:
                    continue
                cur_id = ev.get("current_chunk_id")
                ch_obj = chunk_by_id.get(cur_id) if cur_id is not None else None
                out.append(
                    {
                        "id": ev["id"],
                        "source_id": ev["source_id"],
                        "timestamp_sec": ev["timestamp_sec"],
                        "source_channel": ev["source_channel"],
                        "video_symbol": ev["video_symbol"],
                        "video_file_hint": ev.get("video_file_hint"),
                        "drift_status": ev["drift_status"],
                        "current_chunk_id": cur_id,
                        "current_locator": ch_obj["locator"] if ch_obj else None,
                        "current_symbol": ch_obj["title_or_symbol"] if ch_obj else None,
                        "current_start_pos": ch_obj["start_pos"] if ch_obj else None,
                        "current_end_pos": ch_obj["end_pos"] if ch_obj else None,
                        "commit_sha": ev.get("commit_sha"),
                        "commit_date": ev.get("commit_date"),
                        "explanation": ev["explanation"],
                    }
                )
        out.sort(key=lambda e: e["timestamp_sec"])
        return out

    async def get_workspace_timeline(self, slug: str) -> dict[str, Any] | None:
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        ws_id = ws["id"]
        keyframes = await self.list_visual_frames(slug) or []
        drift_events = await self.list_workspace_drift(slug) or []
        chunk_by_id: dict[UUID, dict[str, Any]] = {}
        for chunks in self._companion_chunks.values():
            for ch in chunks:
                chunk_by_id[ch["id"]] = ch

        follow_along: list[dict[str, Any]] = []
        for (w_id, _stype), links in self._cross_links.items():
            if w_id != ws_id:
                continue
            for lnk in links:
                if not lnk.get("is_primary_follow_along"):
                    continue
                ch_item = chunk_by_id.get(lnk["companion_chunk_id"])
                if ch_item is None:
                    continue
                follow_along.append(
                    {
                        "link_id": lnk["id"],
                        "source_id": ch_item["source_id"],
                        "source_type": lnk["source_type"],
                        "companion_chunk_id": ch_item["id"],
                        "locator": ch_item["locator"],
                        "title_or_symbol": ch_item["title_or_symbol"],
                        "chunk_type": ch_item["chunk_type"],
                        "start_pos": ch_item["start_pos"],
                        "end_pos": ch_item["end_pos"],
                        "preview_image_url": ch_item["preview_image_url"],
                        "start_sec": lnk["start_sec"],
                        "end_sec": lnk["end_sec"],
                        "score": lnk["score"],
                        "match_type": lnk["match_type"],
                        "matched_terms": lnk["matched_terms"],
                    }
                )
        follow_along.sort(key=lambda x: (x["source_type"], x["start_sec"]))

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
        ws = self._workspaces.get(slug)
        if ws is None:
            return None
        comp = await self.get_companion_source(ws["id"], source_id)
        if comp is None:
            return None
        chunks = [
            {
                "id": ch["id"],
                "locator": ch["locator"],
                "title_or_symbol": ch["title_or_symbol"],
                "chunk_type": ch["chunk_type"],
                "start_pos": ch["start_pos"],
                "end_pos": ch["end_pos"],
                "content": ch["content"],
                "preview_image_url": ch["preview_image_url"],
                "metadata": ch["metadata"],
            }
            for ch in self._companion_chunks.get(source_id, [])
            if ch["locator"] == locator
        ]
        if not chunks:
            return None
        return {
            "workspace_slug": slug,
            "workspace_id": ws["id"],
            "source_id": comp["id"],
            "source_type": comp["source_type"],
            "title": comp["title"],
            "source_metadata": dict(comp.get("metadata") or {}),
            "locator": locator,
            "chunks": chunks,
        }

    @staticmethod
    def _cos_sim(vec_raw: str, query_raw: str) -> float:
        a = np.asarray(json.loads(vec_raw), dtype=np.float32)
        b = np.asarray(json.loads(query_raw), dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return max(0.0, float(np.dot(a, b) / denom)) if denom > 0.0 else 0.0

    @staticmethod
    def _lex_score(query_text: str, haystack: str) -> float:
        terms = list(dict.fromkeys(re.findall(r"[A-Za-z0-9_]{2,}", query_text.lower())))
        if not terms:
            return 0.0
        low = haystack.lower()
        hits = sum(1 for t in terms if t in low)
        return float(hits) / float(len(terms)) if hits > 0 else 0.0

    async def search_video_segments_dense(
        self,
        workspace_id: UUID,
        vector_literal: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        ch_titles = {c["id"]: c["title"] for c in self._chapters.get(workspace_id, [])}
        rows: list[dict[str, Any]] = []
        for seg in self._segments.get(workspace_id, []):
            score = self._cos_sim(seg["embedding_literal"], vector_literal)
            rows.append(
                {
                    "id": seg.get("id") or uuid4(),
                    "segment_index": seg["segment_index"],
                    "start_sec": seg["start_sec"],
                    "end_sec": seg["end_sec"],
                    "text": seg["text"],
                    "chapter_title": ch_titles.get(seg.get("chapter_id")),
                    "score": score,
                }
            )
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:limit]

    async def search_video_segments_lexical(
        self,
        workspace_id: UUID,
        query_text: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for seg in self._segments.get(workspace_id, []):
            score = self._lex_score(query_text, str(seg["text"]))
            if score > 0.0:
                rows.append(
                    {
                        "id": seg.get("id") or uuid4(),
                        "segment_index": seg["segment_index"],
                        "start_sec": seg["start_sec"],
                        "end_sec": seg["end_sec"],
                        "text": seg["text"],
                        "chapter_title": None,
                        "score": score,
                    }
                )
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:limit]

    async def search_visual_frames_dense(
        self,
        workspace_id: UUID,
        vector_literal: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for f in self._frames.get(workspace_id, []):
            score = self._cos_sim(f["text_embedding_literal"], vector_literal)
            rows.append({**f, "score": score})
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:limit]

    async def search_visual_frames_siglip(
        self,
        workspace_id: UUID,
        vector_literal: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for f in self._frames.get(workspace_id, []):
            vis = f.get("visual_embedding_literal")
            if vis is None:
                continue
            score = self._cos_sim(vis, vector_literal)
            rows.append({**f, "score": score})
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:limit]

    async def search_visual_frames_lexical(
        self,
        workspace_id: UUID,
        query_text: str,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for f in self._frames.get(workspace_id, []):
            hay = " ".join(
                [
                    str(f.get("caption") or ""),
                    str(f.get("ocr_text") or ""),
                    " ".join(f.get("detected_symbols") or []),
                ]
            )
            score = self._lex_score(query_text, hay)
            if score > 0.0:
                rows.append({**f, "score": score})
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:limit]

    async def search_companion_chunks_dense(
        self,
        workspace_id: UUID,
        vector_literal: str,
        *,
        source_type: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for chunks in self._companion_chunks.values():
            for ch in chunks:
                if ch["workspace_id"] != workspace_id:
                    continue
                if source_type is not None and ch["source_type"] != source_type:
                    continue
                score = self._cos_sim(ch["embedding"], vector_literal)
                rows.append({**ch, "score": score})
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:limit]

    async def search_companion_chunks_lexical(
        self,
        workspace_id: UUID,
        query_text: str,
        *,
        source_type: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        q_low = query_text.strip().lower()
        rows: list[dict[str, Any]] = []
        for chunks in self._companion_chunks.values():
            for ch in chunks:
                if ch["workspace_id"] != workspace_id:
                    continue
                if source_type is not None and ch["source_type"] != source_type:
                    continue
                hay = " ".join(
                    [
                        str(ch.get("locator") or ""),
                        str(ch.get("title_or_symbol") or ""),
                        str(ch.get("content") or ""),
                    ]
                )
                score = self._lex_score(query_text, hay)
                sym = str(ch.get("title_or_symbol") or "").lower()
                short = str((ch.get("metadata") or {}).get("symbol_short") or "").lower()
                if q_low and (sym == q_low or short == q_low):
                    score += 1.5
                if score > 0.0:
                    rows.append({**ch, "score": score})
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows[:limit]

    async def fetch_links_for_search_hits(
        self,
        workspace_id: UUID,
        *,
        segment_ids: list[UUID],
        chunk_ids: list[UUID],
    ) -> tuple[dict[UUID, list[dict[str, Any]]], dict[UUID, float]]:
        seg_links: dict[UUID, list[dict[str, Any]]] = {}
        chunk_video_sec: dict[UUID, float] = {}
        chunk_by_id = {
            ch["id"]: ch
            for chunks in self._companion_chunks.values()
            for ch in chunks
        }
        seg_id_set = set(segment_ids)
        chunk_id_set = set(chunk_ids)
        for (w_id, _st), links in self._cross_links.items():
            if w_id != workspace_id:
                continue
            for lnk in links:
                sid = lnk.get("video_segment_id")
                cid = lnk["companion_chunk_id"]
                if sid in seg_id_set and cid in chunk_by_id:
                    ch = chunk_by_id[cid]
                    seg_links.setdefault(sid, []).append(
                        {
                            "video_segment_id": sid,
                            "companion_chunk_id": cid,
                            "source_id": ch["source_id"],
                            "source_type": lnk["source_type"],
                            "locator": ch["locator"],
                            "title_or_symbol": ch["title_or_symbol"],
                            "start_pos": ch["start_pos"],
                            "end_pos": ch["end_pos"],
                            "score": lnk["score"],
                            "matched_terms": lnk["matched_terms"],
                        }
                    )
                if cid in chunk_id_set:
                    prev = chunk_video_sec.get(cid)
                    sec = float(lnk["start_sec"])
                    if prev is None or sec < prev:
                        chunk_video_sec[cid] = sec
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

    async def delete_workspace(self, workspace_id: UUID) -> None:
        slug_to_del = None
        for slug, ws in self._workspaces.items():
            if ws["id"] == workspace_id:
                slug_to_del = slug
                break
        if slug_to_del is not None:
            self._workspaces.pop(slug_to_del, None)
        self._segments.pop(workspace_id, None)
        self._chapters.pop(workspace_id, None)
        self._frames.pop(workspace_id, None)
        self._companion_chunks.pop(workspace_id, None)
        self._drift_events.pop(workspace_id, None)
        for key in [k for k in self._cross_links if k[0] == workspace_id]:
            self._cross_links.pop(key, None)

    async def create_user(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
    ) -> dict[str, Any]:
        if email in self._users:
            raise ValueError("An account with this email already exists.")
        user = {
            "id": uuid4(),
            "email": email,
            "display_name": display_name,
            "password_hash": password_hash,
            "created_at": datetime.now(UTC),
        }
        self._users[email] = user
        return dict(user)

    async def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        user = self._users.get(email)
        return dict(user) if user is not None else None

    async def create_user_session(
        self,
        *,
        user_id: UUID,
        token_hash: str,
        expires_at: datetime,
    ) -> None:
        self._sessions[token_hash] = {"user_id": user_id, "expires_at": expires_at}

    async def get_user_by_session_token_hash(self, token_hash: str) -> dict[str, Any] | None:
        sess = self._sessions.get(token_hash)
        if sess is None or sess["expires_at"] <= datetime.now(UTC):
            return None
        for user in self._users.values():
            if user["id"] == sess["user_id"]:
                return {
                    "id": user["id"],
                    "email": user["email"],
                    "display_name": user["display_name"],
                    "created_at": user["created_at"],
                }
        return None

    async def delete_user_session(self, token_hash: str) -> None:
        self._sessions.pop(token_hash, None)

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
        row = {
            "id": uuid4(),
            "run_label": run_label,
            "retrieval_mode": retrieval_mode,
            "dataset_size": dataset_size,
            "recall_at_5": recall_at_5,
            "visual_recall_at_5": visual_recall_at_5,
            "mrr_at_10": mrr_at_10,
            "p95_latency_ms": p95_latency_ms,
            "copilot_block1_faithfulness": copilot_block1_faithfulness,
            "avg_cost_per_hour_usd": avg_cost_per_hour_usd,
            "created_at": datetime.now(UTC),
        }
        self._eval_runs.append(row)
        return dict(row)

    async def update_eval_run_copilot_faithfulness(
        self,
        run_label: str,
        faithfulness: float,
    ) -> None:
        for row in self._eval_runs:
            if row["run_label"] == run_label and row["retrieval_mode"] == "hybrid_rrf_rerank":
                row["copilot_block1_faithfulness"] = faithfulness

    async def list_latest_eval_runs(self, run_label: str | None = None) -> list[dict[str, Any]]:
        if not self._eval_runs:
            return []
        target = run_label
        if not target:
            latest = max(self._eval_runs, key=lambda r: r["created_at"])
            target = str(latest["run_label"])
        order = {
            "vector_only": 1,
            "lexical_only": 2,
            "visual_only": 3,
            "hybrid_rrf": 4,
            "hybrid_rrf_rerank": 5,
        }
        rows = [dict(r) for r in self._eval_runs if r["run_label"] == target]
        rows.sort(key=lambda r: order.get(str(r["retrieval_mode"]), 6))
        return rows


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
        groq_api_key="gsk_test_key_123456",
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


class DeterministicTestEncoder:
    """Fast deterministic query encoder double for unit/API tests."""

    def __init__(self, bge_vec: list[float] | None = None, siglip_vec: list[float] | None = None):
        rng = np.random.default_rng(7)
        default_v = rng.normal(size=768).astype(np.float32)
        default_v /= np.linalg.norm(default_v)
        self.bge_vec = bge_vec if bge_vec is not None else [float(x) for x in default_v]
        self.siglip_vec = siglip_vec if siglip_vec is not None else [float(x) for x in default_v]
        self.calls = 0

    @property
    def is_ready(self) -> bool:
        return True

    def encode(self, _query: str, *, need_bge: bool, need_siglip: bool) -> EncodedQuery:
        self.calls += 1
        return EncodedQuery(
            bge_vector=self.bge_vec if need_bge else None,
            siglip_vector=self.siglip_vec if need_siglip else None,
            encode_bge_ms=1.2 if need_bge else 0.0,
            encode_siglip_ms=1.5 if need_siglip else 0.0,
            cache_hit=False,
        )


class DeterministicTestReranker:
    """Fast lexical-overlap cross-encoder double for unit/API tests."""

    def score_pairs(self, query: str, passages: Sequence[str]) -> tuple[list[float], float]:
        q_terms = set(re.findall(r"[A-Za-z0-9_]{2,}", query.lower()))
        scores: list[float] = []
        for p in passages:
            low = p.lower()
            hits = sum(1 for t in q_terms if t in low)
            scores.append(float(hits) / max(len(q_terms), 1))
        return scores, 4.5


@pytest.fixture
def fake_encoder() -> DeterministicTestEncoder:
    return DeterministicTestEncoder()


@pytest.fixture
def fake_reranker() -> DeterministicTestReranker:
    return DeterministicTestReranker()


class DeterministicTestNliVerifier:
    """Fast deterministic token-overlap NLI double for API tests."""

    def verify_answer(
        self,
        answer_text: str,
        *,
        evidence_by_label: Mapping[str, str],
        valid_labels: set[str],
    ) -> AnswerVerificationResult:
        raw_sentences = split_claim_sentences(answer_text)
        parsed = [extract_inline_citations(s, valid_labels) for s in raw_sentences]
        any_cites = any(bool(v or inv) for v, inv, _ in parsed)
        if not any_cites and is_explicit_abstention(answer_text):
            items = [
                SentenceVerification(
                    sentence_index=i,
                    sentence=s,
                    cleaned_claim=c,
                    citations=[],
                    invalid_citations=[],
                    supporting_citation=None,
                    entailment_score=1.0,
                    contradiction_score=0.0,
                    neutral_score=0.0,
                    verdict="VERIFIED",
                )
                for i, (s, (_v, _inv, c)) in enumerate(zip(raw_sentences, parsed, strict=True))
            ]
            return AnswerVerificationResult(
                abstained=True,
                faithfulness_score=1.0,
                verified_count=len(items),
                partial_count=0,
                unsupported_count=0,
                nli_latency_ms=3.2,
                sentences=items,
            )

        items = []
        v_cnt = p_cnt = u_cnt = 0
        total = 0.0
        for i, (s, (valid_c, invalid_c, cleaned)) in enumerate(
            zip(raw_sentences, parsed, strict=True)
        ):
            verdict: NliVerdict
            if not valid_c:
                verdict = "UNSUPPORTED"
                score = 0.0
                sup = None
            else:
                claim_tokens = set(re.findall(r"[a-z0-9_]{3,}", cleaned.lower()))
                best_score = 0.0
                sup = valid_c[0]
                for lbl in valid_c:
                    ev_tokens = set(
                        re.findall(r"[a-z0-9_]{3,}", evidence_by_label.get(lbl, "").lower())
                    )
                    ov = len(claim_tokens & ev_tokens) / max(len(claim_tokens), 1)
                    if ov > best_score:
                        best_score = ov
                        sup = lbl
                score = round(min(1.0, best_score), 4)
                verdict = classify_entailment(score)
            if verdict == "VERIFIED":
                v_cnt += 1
            elif verdict == "PARTIAL":
                p_cnt += 1
            else:
                u_cnt += 1
            total += score
            items.append(
                SentenceVerification(
                    sentence_index=i,
                    sentence=s,
                    cleaned_claim=cleaned,
                    citations=valid_c,
                    invalid_citations=invalid_c,
                    supporting_citation=sup,
                    entailment_score=score,
                    contradiction_score=round(max(0.0, 1.0 - score) * 0.2, 4),
                    neutral_score=round(max(0.0, 1.0 - score) * 0.8, 4),
                    verdict=verdict,
                )
            )
        return AnswerVerificationResult(
            abstained=False,
            faithfulness_score=round(total / max(len(items), 1), 4),
            verified_count=v_cnt,
            partial_count=p_cnt,
            unsupported_count=u_cnt,
            nli_latency_ms=4.1,
            sentences=items,
        )


class DeterministicTestCopilotLLM:
    """Fast configurable streaming LLM double for Two-Part Copilot API tests."""

    def __init__(
        self,
        *,
        configured: bool = True,
        part1_tokens: list[str] | None = None,
        part2_tokens: list[str] | None = None,
    ) -> None:
        self._configured = configured
        self.part1_tokens = part1_tokens
        self.part2_tokens = part2_tokens
        self.calls: list[list[dict[str, str]]] = []

    @property
    def is_configured(self) -> bool:
        return self._configured

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        _ = (max_tokens, temperature)
        self.calls.append([dict(m) for m in messages])
        sys_msg = messages[0]["content"] if messages else ""
        is_part2 = "Part 2: Concept Deep-Dive" in sys_msg
        if is_part2:
            tokens = self.part2_tokens or [
                "A token bucket ",
                "replenishes capacity smoothly over time [video:999].",
            ]
        else:
            tokens = self.part1_tokens or [
                "Redis token bucket rate limiter absorbs burst traffic ",
                "[video:0].",
            ]
        for tok in tokens:
            yield tok


@pytest.fixture
def fake_nli_verifier() -> DeterministicTestNliVerifier:
    return DeterministicTestNliVerifier()


@pytest.fixture
def fake_copilot_llm() -> DeterministicTestCopilotLLM:
    return DeterministicTestCopilotLLM()


@pytest.fixture
async def client(
    configured_settings: Settings,
    fake_repo: FakeWorkspaceRepository,
    fake_encoder: DeterministicTestEncoder,
    fake_reranker: DeterministicTestReranker,
    fake_nli_verifier: DeterministicTestNliVerifier,
    fake_copilot_llm: DeterministicTestCopilotLLM,
) -> AsyncIterator[AsyncClient]:
    async def _record_dispatch(ws_id: UUID, job_id: UUID) -> None:
        fake_repo.dispatched_jobs.append((ws_id, job_id))

    async def _record_companion(ws_id: UUID, job_id: UUID, source_id: UUID) -> None:
        fake_repo.dispatched_companions.append((ws_id, job_id, source_id))

    app = create_app(
        configured_settings,
        repository=fake_repo,  # type: ignore[arg-type]
        job_dispatcher=_record_dispatch,
        companion_dispatcher=_record_companion,
        query_encoder=fake_encoder,
        reranker=fake_reranker,
        nli_verifier=fake_nli_verifier,
        copilot_llm=fake_copilot_llm,
    )
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
