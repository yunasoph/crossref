"""Pydantic v2 request and response schemas for Phase 1 API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    db_connected: bool
    db_status: Literal["connected", "unconfigured", "error"]
    pgvector_installed: bool
    db_latency_ms: float | None = None
    storage_configured: bool
    r2_configured: bool
    onnx_ready: bool
    cold_start: bool
    version: str
    timestamp: datetime


class PresignUploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    content_type: str = Field(..., min_length=3, max_length=128)
    upload_kind: Literal["video", "pdf"] | None = None
    file_size_bytes: int | None = Field(default=None, gt=0)


class PresignUploadResponse(BaseModel):
    upload_url: str
    object_key: str
    public_url: str
    upload_kind: Literal["video", "pdf"]
    content_type: str
    max_bytes: int
    expires_in_sec: int
    required_headers: dict[str, str]


class CompanionCreateInput(BaseModel):
    source_type: Literal["pdf", "github"]
    title: str | None = Field(default=None, max_length=200)
    source_url: str = Field(..., min_length=3, max_length=2048)


class CreateWorkspaceRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=1000)
    slug: str | None = Field(default=None, max_length=80)
    video_source_type: Literal["youtube", "r2_upload"] | None = None
    video_url: str = Field(..., min_length=3, max_length=2048)
    companions: list[CompanionCreateInput] = Field(default_factory=list)
    pdf_url: str | None = Field(default=None, max_length=2048)
    repo_url: str | None = Field(default=None, max_length=2048)


class CompanionSourceOut(BaseModel):
    id: UUID
    source_type: Literal["pdf", "github"]
    title: str
    source_url: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: Literal["QUEUED", "PROCESSING", "READY", "FAILED"]
    created_at: datetime


class VideoChapterOut(BaseModel):
    id: UUID
    chapter_index: int
    title: str
    summary: str
    start_sec: float
    end_sec: float
    key_concepts: list[str] = Field(default_factory=list)


class IngestionJobSummary(BaseModel):
    id: UUID
    job_kind: Literal["FULL_WORKSPACE", "ATTACH_COMPANION"]
    status: Literal[
        "QUEUED",
        "ACQUIRING",
        "FANOUT_EXTRACT",
        "EMBEDDING",
        "LINKING",
        "DRIFT_ANALYSIS",
        "READY",
        "FAILED",
    ]
    progress_pct: int
    current_stage_detail: str | None = None
    peak_worker_count: int | None = 1
    video_segments_count: int | None = 0
    visual_frames_count: int | None = 0
    companion_chunks_count: int | None = 0
    cross_links_count: int | None = 0
    drift_events_count: int | None = 0
    wall_clock_ms: int | None = None
    cumulative_compute_ms: int | None = None
    estimated_cost_usd: float | None = None
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime


class WorkspaceSummary(BaseModel):
    id: UUID
    slug: str
    title: str
    description: str | None = None
    is_public_demo: bool
    video_source_type: Literal["youtube", "r2_upload"]
    video_url: str
    video_duration_sec: int | None = None
    status: Literal["QUEUED", "PROCESSING", "READY", "FAILED"]
    companion_types: list[Literal["pdf", "github"]] = Field(default_factory=list)
    latest_job: IngestionJobSummary | None = None
    created_at: datetime
    updated_at: datetime


class WorkspaceListResponse(BaseModel):
    workspaces: list[WorkspaceSummary]
    total: int


class WorkspaceDetailResponse(BaseModel):
    id: UUID
    slug: str
    title: str
    description: str | None = None
    is_public_demo: bool
    video_source_type: Literal["youtube", "r2_upload"]
    video_url: str
    video_duration_sec: int | None = None
    heatmap_color_map: dict[str, Any] = Field(default_factory=dict)
    status: Literal["QUEUED", "PROCESSING", "READY", "FAILED"]
    companions: list[CompanionSourceOut] = Field(default_factory=list)
    chapters: list[VideoChapterOut] = Field(default_factory=list)
    latest_job: IngestionJobSummary | None = None
    created_at: datetime
    updated_at: datetime


class CreateWorkspaceResponse(BaseModel):
    job_id: UUID
    workspace: WorkspaceDetailResponse


class TraceSpanOut(BaseModel):
    id: UUID
    stage: str
    label: str
    worker_id: str
    hardware_tier: Literal["CPU", "GPU_T4", "GPU_L4"]
    start_offset_ms: int
    end_offset_ms: int
    duration_ms: int
    cold_start_ms: int
    status: Literal["RUNNING", "COMPLETED", "FAILED"]
    estimated_cost_usd: float


class TraceArtifactCounts(BaseModel):
    video_segments: int = 0
    visual_frames: int = 0
    companion_chunks: int = 0
    cross_links: int = 0
    drift_events: int = 0


class WorkspaceTraceResponse(BaseModel):
    workspace_id: UUID
    workspace_slug: str
    workspace_status: Literal["QUEUED", "PROCESSING", "READY", "FAILED"]
    job_id: UUID
    job_kind: Literal["FULL_WORKSPACE", "ATTACH_COMPANION"]
    job_status: Literal[
        "QUEUED",
        "ACQUIRING",
        "FANOUT_EXTRACT",
        "EMBEDDING",
        "LINKING",
        "DRIFT_ANALYSIS",
        "READY",
        "FAILED",
    ]
    progress_pct: int
    current_stage_detail: str | None = None
    wall_clock_ms: int | None = None
    cumulative_compute_ms: int | None = None
    parallel_speedup_ratio: float = 1.0
    peak_worker_count: int = 1
    estimated_cost_usd: float = 0.0
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    counts: TraceArtifactCounts
    spans: list[TraceSpanOut] = Field(default_factory=list)


class VisualFrameOut(BaseModel):
    id: UUID
    timestamp_sec: float
    frame_url: str
    frame_type: Literal[
        "code_editor",
        "terminal",
        "architecture_diagram",
        "equation",
        "slide",
        "speaker",
    ]
    caption: str
    ocr_text: str = ""
    detected_symbols: list[str] = Field(default_factory=list)
    detected_files: list[str] = Field(default_factory=list)
    text_embedding_dim: int
    visual_embedding_dim: int | None = None


class VisualFrameListResponse(BaseModel):
    workspace_slug: str
    total: int
    frames: list[VisualFrameOut]
