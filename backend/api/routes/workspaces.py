"""Workspace listing, detail, and creation endpoints."""

from __future__ import annotations

import posixpath
from typing import Literal
from urllib.parse import urlparse
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.api.deps import (
    JobDispatcher,
    get_job_dispatcher,
    get_presigner,
    get_repository,
    require_db_configured,
)
from backend.db.repository import WorkspaceRepository
from backend.schemas import (
    CreateWorkspaceRequest,
    CreateWorkspaceResponse,
    VisualFrameListResponse,
    VisualFrameOut,
    WorkspaceDetailResponse,
    WorkspaceListResponse,
    WorkspaceSummary,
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
) -> WorkspaceListResponse:
    """List public demo workspaces and user-created workspaces."""
    rows = await repo.list_workspaces(limit=limit)
    summaries = [WorkspaceSummary.model_validate(row) for row in rows]
    return WorkspaceListResponse(workspaces=summaries, total=len(summaries))


@router.get("/{slug}", response_model=WorkspaceDetailResponse)
async def get_workspace(
    slug: str,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
) -> WorkspaceDetailResponse:
    """Fetch workspace metadata, companions, chapters, and latest ingestion job."""
    row = await repo.get_workspace_by_slug(slug)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )
    return WorkspaceDetailResponse.model_validate(row)


@router.get("/{slug}/trace", response_model=WorkspaceTraceResponse)
async def get_workspace_trace(
    slug: str,
    job_id: UUID | None = Query(default=None),  # noqa: B008
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
) -> WorkspaceTraceResponse:
    """Return full waterfall trace spans, speedup ratio, and cost estimate for a workspace job."""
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
) -> VisualFrameListResponse:
    """List extracted visual keyframes with VLM metadata and vector dimensions."""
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
    "",
    response_model=CreateWorkspaceResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_workspace(
    payload: CreateWorkspaceRequest,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    dispatch_job: JobDispatcher = Depends(get_job_dispatcher),  # noqa: B008
) -> CreateWorkspaceResponse:
    """Create a QUEUED workspace and ingestion job, then dispatch async ingestion."""
    video_source_type = _infer_video_source_type(payload.video_url, payload.video_source_type)
    title = _derive_title(payload)
    companions = _normalize_companions(payload)

    workspace_row, job_id = await repo.create_workspace_with_job(
        title=title,
        description=payload.description.strip() if payload.description else None,
        requested_slug=payload.slug.strip() if payload.slug else None,
        video_source_type=video_source_type,
        video_url=payload.video_url.strip(),
        companions=companions,
    )
    await dispatch_job(workspace_row["id"], job_id)
    return CreateWorkspaceResponse(
        job_id=job_id,
        workspace=WorkspaceDetailResponse.model_validate(workspace_row),
    )
