"""Pydantic v2 request and response schemas for Phase 1 API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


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


WorkspaceOwnerScope = Literal["showcase", "personal", "community"]


class WorkspaceSummary(BaseModel):
    id: UUID
    slug: str
    title: str
    description: str | None = None
    is_public_demo: bool
    owner_scope: WorkspaceOwnerScope = "community"
    can_delete: bool = False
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
    owner_scope: WorkspaceOwnerScope = "community"
    can_delete: bool = False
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


class AttachCompanionRequest(BaseModel):
    source_type: Literal["pdf", "github"]
    source_url: str = Field(..., min_length=3, max_length=2048)
    title: str | None = Field(default=None, max_length=200)


class AttachCompanionResponse(BaseModel):
    job_id: UUID
    companion: CompanionSourceOut


class FollowAlongIntervalOut(BaseModel):
    link_id: UUID
    source_id: UUID
    source_type: Literal["pdf", "github"]
    companion_chunk_id: UUID
    locator: str
    title_or_symbol: str | None = None
    chunk_type: str
    start_pos: int
    end_pos: int
    preview_image_url: str | None = None
    start_sec: float
    end_sec: float
    score: float
    match_type: str
    matched_terms: list[str] = Field(default_factory=list)


class CodeDriftEventOut(BaseModel):
    id: UUID
    source_id: UUID
    timestamp_sec: float
    source_channel: Literal["transcript", "visual_ocr"]
    video_symbol: str
    video_file_hint: str | None = None
    drift_status: Literal["EXACT_MATCH", "RENAMED_OR_MOVED", "SIGNATURE_CHANGED", "REMOVED"]
    current_chunk_id: UUID | None = None
    current_locator: str | None = None
    current_symbol: str | None = None
    current_start_pos: int | None = None
    current_end_pos: int | None = None
    commit_sha: str | None = None
    commit_date: datetime | None = None
    explanation: str


class WorkspaceTimelineResponse(BaseModel):
    workspace_slug: str
    title: str
    status: Literal["QUEUED", "PROCESSING", "READY", "FAILED"]
    operating_mode: Literal["video_only", "video_pdf", "video_github", "video_both"]
    video_source_type: Literal["youtube", "r2_upload"]
    video_url: str
    video_duration_sec: int | None = None
    heatmap_color_map: dict[str, Any] = Field(default_factory=dict)
    companions: list[CompanionSourceOut] = Field(default_factory=list)
    chapters: list[VideoChapterOut] = Field(default_factory=list)
    keyframes: list[VisualFrameOut] = Field(default_factory=list)
    follow_along: list[FollowAlongIntervalOut] = Field(default_factory=list)
    drift_events: list[CodeDriftEventOut] = Field(default_factory=list)


class WorkspaceDriftResponse(BaseModel):
    workspace_slug: str
    total: int
    counts_by_status: dict[str, int] = Field(default_factory=dict)
    events: list[CodeDriftEventOut] = Field(default_factory=list)


class CompanionChunkSpanOut(BaseModel):
    id: UUID
    locator: str
    title_or_symbol: str | None = None
    chunk_type: str
    start_pos: int
    end_pos: int
    content: str
    preview_image_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CompanionItemResponse(BaseModel):
    workspace_slug: str
    source_id: UUID
    source_type: Literal["pdf", "github"]
    title: str
    locator: str
    content: str
    preview_image_url: str | None = None
    language: str | None = None
    page_number: int | None = None
    commit_sha: str | None = None
    chunks: list[CompanionChunkSpanOut] = Field(default_factory=list)


RetrievalMode = Literal[
    "vector_only",
    "lexical_only",
    "visual_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
]
SearchScope = Literal["all", "video", "visual", "pdf", "github"]


class WorkspaceSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode = "hybrid_rrf_rerank"
    scope: SearchScope = "all"
    top_k: int = Field(default=10, ge=1, le=50)
    include_xray: bool = True


class CandidateXRayOut(BaseModel):
    dense_rank: int | None = None
    lexical_rank: int | None = None
    visual_rank: int | None = None
    rrf_rank: int | None = None
    final_rank: int
    rank_delta_from_vector: int | None = None
    dense_score: float | None = None
    lexical_score: float | None = None
    visual_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    matched_terms: list[str] = Field(default_factory=list)


class LinkedCompanionBriefOut(BaseModel):
    companion_chunk_id: UUID
    source_id: UUID
    source_type: Literal["pdf", "github"]
    locator: str
    title_or_symbol: str | None = None
    start_pos: int
    end_pos: int
    score: float
    matched_terms: list[str] = Field(default_factory=list)


class SearchResultItemOut(BaseModel):
    id: UUID
    modality: Literal["video", "visual", "pdf", "github"]
    score: float
    citation_label: str
    title: str | None = None
    snippet: str
    start_sec: float | None = None
    end_sec: float | None = None
    linked_video_sec: float | None = None
    source_id: UUID | None = None
    locator: str | None = None
    start_pos: int | None = None
    end_pos: int | None = None
    frame_type: str | None = None
    frame_url: str | None = None
    preview_image_url: str | None = None
    linked_companions: list[LinkedCompanionBriefOut] = Field(default_factory=list)
    xray: CandidateXRayOut | None = None


class SearchTelemetryOut(BaseModel):
    mode: RetrievalMode
    scope: SearchScope
    cache_hit: bool
    encode_bge_ms: float
    encode_siglip_ms: float
    db_parallel_fetch_ms: float
    rrf_fusion_ms: float
    rerank_ms: float
    total_ms: float
    candidate_pool_size: int


class WorkspaceSearchResponse(BaseModel):
    workspace_slug: str
    query: str
    mode: RetrievalMode
    scope: SearchScope
    total: int
    results: list[SearchResultItemOut]
    telemetry: SearchTelemetryOut


# --- Phase 6: Two-Part Citation-Locked Copilot & NLI Verifier ---

NliVerdict = Literal["VERIFIED", "PARTIAL", "UNSUPPORTED"]


class CopilotAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = "hybrid_rrf_rerank"
    scope: SearchScope = "all"
    top_k: int = Field(default=6, ge=1, le=12)
    include_deep_dive: bool = True
    current_video_sec: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _accept_query_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("question") and data.get("query"):
            return {**data, "question": data["query"]}
        return data


class CopilotEvidenceCardOut(BaseModel):
    id: UUID
    citation_label: str
    modality: Literal["video", "visual", "pdf", "github"]
    score: float
    title: str | None = None
    snippet: str
    start_sec: float | None = None
    end_sec: float | None = None
    linked_video_sec: float | None = None
    source_id: UUID | None = None
    locator: str | None = None
    start_pos: int | None = None
    end_pos: int | None = None
    frame_type: str | None = None
    frame_url: str | None = None
    preview_image_url: str | None = None
    xray: CandidateXRayOut | None = None


class CopilotDriftNoteOut(BaseModel):
    video_symbol: str
    drift_status: Literal[
        "EXACT_MATCH",
        "RENAMED_OR_MOVED",
        "SIGNATURE_CHANGED",
        "REMOVED",
    ]
    timestamp_sec: float
    video_file_hint: str | None = None
    current_locator: str | None = None
    current_symbol: str | None = None
    explanation: str


class SentenceVerificationOut(BaseModel):
    sentence_index: int
    sentence: str
    cleaned_claim: str
    citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    supporting_citation: str | None = None
    entailment_score: float
    contradiction_score: float = 0.0
    neutral_score: float = 0.0
    verdict: NliVerdict


class CopilotVerificationEventOut(BaseModel):
    context_kind: Literal["verified_source"] = "verified_source"
    abstained: bool
    faithfulness_score: float
    verified_count: int
    partial_count: int
    unsupported_count: int
    nli_latency_ms: float
    sentences: list[SentenceVerificationOut] = Field(default_factory=list)


# --- Phase 8: Optional Accounts & Automated Evals ---


class AuthUserOut(BaseModel):
    id: UUID
    email: str
    display_name: str
    created_at: datetime


class SignUpRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    display_name: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=8, max_length=128)


class SignInRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class AuthTokenResponse(BaseModel):
    token: str
    expires_at: datetime
    user: AuthUserOut


class AuthSessionResponse(BaseModel):
    authenticated: bool
    user: AuthUserOut | None = None


class EvalRunOut(BaseModel):
    id: UUID
    run_label: str
    retrieval_mode: RetrievalMode
    dataset_size: int
    recall_at_5: float
    visual_recall_at_5: float | None = None
    mrr_at_10: float
    p95_latency_ms: float
    copilot_block1_faithfulness: float | None = None
    avg_cost_per_hour_usd: float | None = None
    created_at: datetime


class LatestEvalsResponse(BaseModel):
    run_label: str | None = None
    runs: list[EvalRunOut] = Field(default_factory=list)


# --- Step 9B: Auto-Generated Slides from Video ---


class GenerateSlidesRequest(BaseModel):
    regenerate: bool = False


class GenerateSlidesResponse(BaseModel):
    workspace_slug: str
    companion: CompanionSourceOut
    slide_count: int
    already_existed: bool = False
    synthesis_mode: Literal["groq_llm", "deterministic", "cached"]
    generated_ms: float
