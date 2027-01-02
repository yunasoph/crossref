"""Workspace listing, detail, and creation endpoints."""

from __future__ import annotations

import posixpath
from typing import Literal
from urllib.parse import urlparse
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.api.deps import (
    CompanionDispatcher,
    JobDispatcher,
    compute_workspace_permissions,
    ensure_workspace_readable,
    get_app_settings,
    get_companion_dispatcher,
    get_copilot_llm,
    get_job_dispatcher,
    get_optional_current_user,
    get_presigner,
    get_query_encoder,
    get_rate_limiter,
    get_repository,
    get_reranker,
    require_db_configured,
)
from backend.api.rate_limit import SlidingWindowIpRateLimiter
from backend.config import Settings
from backend.db.repository import WorkspaceRepository
from backend.pipeline.slide_generator import (
    delete_generated_slides_for_workspace,
    generate_slides_for_workspace,
)
from backend.retrieval.encoders import QueryEncoderProtocol
from backend.retrieval.hybrid import execute_hybrid_search
from backend.retrieval.reranker import RerankerProtocol
from backend.schemas import (
    AttachCompanionRequest,
    AttachCompanionResponse,
    CodeDriftEventOut,
    CompanionChunkSpanOut,
    CompanionItemResponse,
    CompanionSourceOut,
    CreateWorkspaceRequest,
    CreateWorkspaceResponse,
    GenerateSlidesRequest,
    GenerateSlidesResponse,
    VisualFrameListResponse,
    VisualFrameOut,
    WorkspaceDetailResponse,
    WorkspaceDriftResponse,
    WorkspaceListResponse,
    WorkspaceSearchRequest,
    WorkspaceSearchResponse,
    WorkspaceSummary,
    WorkspaceTimelineResponse,
    WorkspaceTraceResponse,
)
from backend.storage.s3 import S3ObjectStorage

router = APIRouter(
    prefix="/workspaces",
    tags=["workspaces"],
    dependencies=[Depends(require_db_configured)],
)


def _infer_video_source_type(
    video_url: str,
    explicit: Literal["youtube", "r2_upload"] | None,
) -> Literal["youtube", "r2_upload"]:
    if explicit is not None:
        return explicit
    host = urlparse(video_url).netloc.lower()
    if any(marker in host for marker in ("youtube.com", "youtu.be", "youtube-nocookie.com")):
        return "youtube"
    return "r2_upload"


def _derive_title(payload: CreateWorkspaceRequest) -> str:
    if payload.title and payload.title.strip():
        return payload.title.strip()
    if payload.slug and payload.slug.strip():
        return payload.slug.strip().replace("-", " ").title()
    parsed = urlparse(payload.video_url)
    tail = posixpath.basename(parsed.path.rstrip("/"))
    if tail:
        return tail.rsplit(".", 1)[0].replace("-", " ").replace("_", " ").title()
    return "Untitled Workspace"


def _normalize_companions(payload: CreateWorkspaceRequest) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for comp in payload.companions:
        url = comp.source_url.strip()
        key = (comp.source_type, url)
        if key in seen:
            continue
        seen.add(key)
        default_title = posixpath.basename(urlparse(url).path.rstrip("/")) or (
            "PDF Companion" if comp.source_type == "pdf" else "GitHub Repository"
        )
        normalized.append(
            {
                "source_type": comp.source_type,
                "title": (comp.title or default_title).strip(),
                "source_url": url,
            }
        )

    if payload.pdf_url and payload.pdf_url.strip():
        pdf_url = payload.pdf_url.strip()
        key = ("pdf", pdf_url)
        if key not in seen:
            seen.add(key)
            normalized.append(
                {
                    "source_type": "pdf",
                    "title": posixpath.basename(urlparse(pdf_url).path.rstrip("/"))
                    or "PDF Companion",
                    "source_url": pdf_url,
                }
            )

    if payload.repo_url and payload.repo_url.strip():
        repo_url = payload.repo_url.strip()
        key = ("github", repo_url)
        if key not in seen:
            seen.add(key)
            normalized.append(
                {
                    "source_type": "github",
                    "title": posixpath.basename(urlparse(repo_url).path.rstrip("/"))
                    or "GitHub Repository",
                    "source_url": repo_url,
                }
            )

    return normalized


@router.get("", response_model=WorkspaceListResponse)
async def list_workspaces(
    limit: int = Query(default=50, ge=1, le=200),
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> WorkspaceListResponse:
    """List public demo workspaces, community workspaces, and the viewer's private workspaces."""
    viewer_id = current_user["id"] if current_user is not None else None
    rows = await repo.list_workspaces(limit=limit, viewer_user_id=viewer_id)  # type: ignore[arg-type]
    summaries: list[WorkspaceSummary] = []
    for row in rows:
        owner_scope, can_delete = compute_workspace_permissions(row, current_user)
        summaries.append(
            WorkspaceSummary.model_validate(
                {**row, "owner_scope": owner_scope, "can_delete": can_delete}
            )
        )
    return WorkspaceListResponse(workspaces=summaries, total=len(summaries))


@router.get("/{slug}", response_model=WorkspaceDetailResponse)
async def get_workspace(
    slug: str,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> WorkspaceDetailResponse:
    """Fetch workspace metadata, companions, chapters, and latest ingestion job."""
    await ensure_workspace_readable(repo, slug, current_user)
    row = await repo.get_workspace_by_slug(slug)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )
    owner_scope, can_delete = compute_workspace_permissions(row, current_user)
    return WorkspaceDetailResponse.model_validate(
        {**row, "owner_scope": owner_scope, "can_delete": can_delete}
    )


@router.delete("/{slug}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_workspace(
    slug: str,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> Response:
    """Delete a personal workspace owned by the signed-in caller."""
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to delete a personal workspace.",
        )
    access = await ensure_workspace_readable(repo, slug, current_user)
    if access["is_public_demo"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public showcase workspaces cannot be deleted.",
        )
    if access["owner_user_id"] != current_user["id"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only delete your own personal workspaces.",
        )
    await repo.delete_workspace(access["id"])
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{slug}/trace", response_model=WorkspaceTraceResponse)
async def get_workspace_trace(
    slug: str,
    job_id: UUID | None = Query(default=None),  # noqa: B008
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> WorkspaceTraceResponse:
    """Return full waterfall trace spans, speedup ratio, and cost estimate for a workspace job."""
    await ensure_workspace_readable(repo, slug, current_user)
    trace = await repo.get_workspace_trace(slug, job_id=job_id)
    if trace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trace for workspace '{slug}' was not found.",
        )
    return WorkspaceTraceResponse.model_validate(trace)


@router.get("/{slug}/frames", response_model=VisualFrameListResponse)
async def list_workspace_frames(
    slug: str,
    frame_type: Literal[
        "code_editor",
        "terminal",
        "architecture_diagram",
        "equation",
        "slide",
        "speaker",
    ]
    | None = Query(default=None),  # noqa: B008
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    storage: S3ObjectStorage = Depends(get_presigner),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> VisualFrameListResponse:
    """List extracted visual keyframes with VLM metadata and vector dimensions."""
    await ensure_workspace_readable(repo, slug, current_user)
    rows = await repo.list_visual_frames(slug, frame_type=frame_type)
    if rows is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )
    frames = [
        VisualFrameOut.model_validate(
            {**row, "frame_url": storage.resolve_read_url(row["frame_url"])}
        )
        for row in rows
    ]
    return VisualFrameListResponse(workspace_slug=slug, total=len(frames), frames=frames)


@router.post(
    "/{slug}/companions",
    response_model=AttachCompanionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def attach_companion(
    slug: str,
    payload: AttachCompanionRequest,
    request: Request,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
    rate_limiter: SlidingWindowIpRateLimiter = Depends(get_rate_limiter),  # noqa: B008
    dispatch_companion: CompanionDispatcher = Depends(get_companion_dispatcher),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> AttachCompanionResponse:
    """Attach a PDF or GitHub repo to an existing workspace without re-transcribing video."""
    await ensure_workspace_readable(repo, slug, current_user)
    is_signed_in = current_user is not None
    rate_limiter.enforce(
        request,
        bucket="custom_ingestion",
        limit=settings.rate_limit_ingestions_per_day * (3 if is_signed_in else 1),
        enabled=settings.rate_limit_enabled,
        subject_key=f"user:{current_user['id']}" if is_signed_in else None,
    )

    url = payload.source_url.strip()
    default_title = posixpath.basename(urlparse(url).path.rstrip("/")) or (
        "PDF Companion" if payload.source_type == "pdf" else "GitHub Repository"
    )
    title = (payload.title or default_title).strip()

    created = await repo.create_attach_companion_job(
        slug,
        source_type=payload.source_type,
        title=title,
        source_url=url,
    )
    if created is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )
    ws_row, comp_row, job_id = created
    await dispatch_companion(ws_row["id"], job_id, comp_row["id"])
    return AttachCompanionResponse(
        job_id=job_id,
        companion=CompanionSourceOut.model_validate(comp_row),
    )


@router.post(
    "/{slug}/slides/generate",
    response_model=GenerateSlidesResponse,
)
async def generate_workspace_slides(
    slug: str,
    request: Request,
    payload: GenerateSlidesRequest | None = None,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
    rate_limiter: SlidingWindowIpRateLimiter = Depends(get_rate_limiter),  # noqa: B008
    encoder: QueryEncoderProtocol = Depends(get_query_encoder),  # noqa: B008
    copilot_llm: object = Depends(get_copilot_llm),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> GenerateSlidesResponse:
    """Synthesize structured, timestamp-aligned slides directly from indexed video content."""
    await ensure_workspace_readable(repo, slug, current_user)
    is_signed_in = current_user is not None
    rate_limiter.enforce(
        request,
        bucket="slide_generation",
        limit=20 * (3 if is_signed_in else 1),
        enabled=settings.rate_limit_enabled,
        subject_key=f"user:{current_user['id']}" if is_signed_in else None,
    )
    regenerate = bool(payload.regenerate) if payload is not None else False
    try:
        result = await generate_slides_for_workspace(
            slug=slug,
            repo=repo,
            encoder=encoder,
            llm=copilot_llm,
            regenerate=regenerate,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return GenerateSlidesResponse.model_validate(result)


@router.delete(
    "/{slug}/slides/generated",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_workspace_generated_slides(
    slug: str,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> Response:
    """Remove any AI-generated slide deck from a workspace without affecting uploaded PDFs."""
    await ensure_workspace_readable(repo, slug, current_user)
    try:
        await delete_generated_slides_for_workspace(slug=slug, repo=repo)
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{slug}/timeline", response_model=WorkspaceTimelineResponse)
async def get_workspace_timeline(
    slug: str,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    storage: S3ObjectStorage = Depends(get_presigner),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> WorkspaceTimelineResponse:
    """Return adaptive Follow-Along intervals, chapters, keyframes, heatmap, and drift."""
    await ensure_workspace_readable(repo, slug, current_user)
    timeline = await repo.get_workspace_timeline(slug)
    if timeline is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )

    for kf in timeline["keyframes"]:
        kf["frame_url"] = storage.resolve_read_url(kf["frame_url"])
    for fa in timeline["follow_along"]:
        if fa.get("preview_image_url"):
            fa["preview_image_url"] = storage.resolve_read_url(str(fa["preview_image_url"]))

    return WorkspaceTimelineResponse.model_validate(timeline)


@router.get("/{slug}/drift", response_model=WorkspaceDriftResponse)
async def list_workspace_drift(
    slug: str,
    drift_status: Literal[
        "EXACT_MATCH",
        "RENAMED_OR_MOVED",
        "SIGNATURE_CHANGED",
        "REMOVED",
    ]
    | None = Query(default=None),  # noqa: B008
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> WorkspaceDriftResponse:
    """Return all code_drift_events detected for GitHub companions on this workspace."""
    await ensure_workspace_readable(repo, slug, current_user)
    rows = await repo.list_workspace_drift(slug, drift_status=drift_status)
    if rows is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )
    events = [CodeDriftEventOut.model_validate(row) for row in rows]
    counts: dict[str, int] = {}
    for ev in events:
        counts[ev.drift_status] = counts.get(ev.drift_status, 0) + 1
    return WorkspaceDriftResponse(
        workspace_slug=slug,
        total=len(events),
        counts_by_status=counts,
        events=events,
    )


@router.get(
    "/{slug}/companions/{source_id}/item",
    response_model=CompanionItemResponse,
)
async def get_companion_item(
    slug: str,
    source_id: UUID,
    locator: str = Query(..., min_length=1, max_length=512),  # noqa: B008
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    storage: S3ObjectStorage = Depends(get_presigner),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> CompanionItemResponse:
    """Return full GitHub file content or PDF page text + WebP preview thumbnail."""
    await ensure_workspace_readable(repo, slug, current_user)
    item = await repo.get_companion_item(slug, source_id, locator)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Companion item '{locator}' not found on workspace '{slug}'.",
        )

    chunks_out: list[CompanionChunkSpanOut] = []
    preview_url: str | None = None
    language: str | None = None
    page_number: int | None = None
    commit_sha: str | None = item["source_metadata"].get("commit_sha")

    for ch in item["chunks"]:
        ch_preview = ch.get("preview_image_url")
        if ch_preview:
            ch_preview = storage.resolve_read_url(str(ch_preview))
            if preview_url is None:
                preview_url = ch_preview
        meta = ch.get("metadata") or {}
        if language is None and meta.get("language"):
            language = str(meta["language"])
        if page_number is None and meta.get("page_number") is not None:
            page_number = int(meta["page_number"])
        chunks_out.append(
            CompanionChunkSpanOut.model_validate({**ch, "preview_image_url": ch_preview})
        )

    full_content = "\n\n".join(c.content for c in chunks_out)
    if item["source_type"] == "github" and storage._settings.storage_configured:
        import tempfile
        from pathlib import Path

        key = f"workspaces/{item['workspace_id']}/companions/{source_id}/files/{locator}"
        try:
            with tempfile.TemporaryDirectory(prefix="cr_file_") as tmp:
                dest = Path(tmp) / "file.txt"
                storage.download_to_path(key, dest)
                full_content = dest.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass

    return CompanionItemResponse(
        workspace_slug=slug,
        source_id=item["source_id"],
        source_type=item["source_type"],
        title=item["title"],
        locator=locator,
        content=full_content,
        preview_image_url=preview_url,
        language=language,
        page_number=page_number,
        commit_sha=commit_sha,
        chunks=chunks_out,
    )


@router.post("/{slug}/search", response_model=WorkspaceSearchResponse)
async def search_workspace(
    slug: str,
    payload: WorkspaceSearchRequest,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    storage: S3ObjectStorage = Depends(get_presigner),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
    encoder: QueryEncoderProtocol = Depends(get_query_encoder),  # noqa: B008
    reranker: RerankerProtocol = Depends(get_reranker),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> WorkspaceSearchResponse:
    """Multi-modal hybrid search (BGE + FTS + SigLIP) with weighted RRF, rerank, and X-Ray."""
    access = await ensure_workspace_readable(repo, slug, current_user)
    ws_id: UUID = access["id"]

    response_payload = await execute_hybrid_search(
        workspace_id=ws_id,
        workspace_slug=slug,
        query=payload.query.strip(),
        mode=payload.mode,
        scope=payload.scope,
        top_k=payload.top_k,
        include_xray=payload.include_xray,
        repository=repo,
        settings=settings,
        storage=storage,
        encoder=encoder,
        reranker=reranker,
    )
    return WorkspaceSearchResponse.model_validate(response_payload)


@router.post(
    "",
    response_model=CreateWorkspaceResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_workspace(
    payload: CreateWorkspaceRequest,
    request: Request,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
    rate_limiter: SlidingWindowIpRateLimiter = Depends(get_rate_limiter),  # noqa: B008
    dispatch_job: JobDispatcher = Depends(get_job_dispatcher),  # noqa: B008
    current_user: dict[str, object] | None = Depends(get_optional_current_user),  # noqa: B008
) -> CreateWorkspaceResponse:
    """Create a QUEUED workspace and ingestion job, then dispatch async ingestion."""
    is_signed_in = current_user is not None
    rate_limiter.enforce(
        request,
        bucket="custom_ingestion",
        limit=settings.rate_limit_ingestions_per_day * (3 if is_signed_in else 1),
        enabled=settings.rate_limit_enabled,
        subject_key=f"user:{current_user['id']}" if is_signed_in else None,
    )
    video_source_type = _infer_video_source_type(payload.video_url, payload.video_source_type)
    title = _derive_title(payload)
    companions = _normalize_companions(payload)

    owner_id = current_user["id"] if is_signed_in else None
    workspace_row, job_id = await repo.create_workspace_with_job(
        title=title,
        description=payload.description.strip() if payload.description else None,
        requested_slug=payload.slug.strip() if payload.slug else None,
        video_source_type=video_source_type,
        video_url=payload.video_url.strip(),
        companions=companions,
        owner_user_id=owner_id,  # type: ignore[arg-type]
    )
    await dispatch_job(workspace_row["id"], job_id)
    owner_scope, can_delete = compute_workspace_permissions(workspace_row, current_user)
    return CreateWorkspaceResponse(
        job_id=job_id,
        workspace=WorkspaceDetailResponse.model_validate(
            {**workspace_row, "owner_scope": owner_scope, "can_delete": can_delete}
        ),
    )
