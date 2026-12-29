"""Shared FastAPI dependencies and container runtime state."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from fastapi import HTTPException, Request, status

from backend.api.rate_limit import SlidingWindowIpRateLimiter
from backend.auth import hash_session_token
from backend.config import Settings
from backend.db.repository import WorkspaceRepository
from backend.retrieval.encoders import QueryEncoderProtocol
from backend.retrieval.nli_verifier import NliVerifierProtocol
from backend.retrieval.reranker import RerankerProtocol
from backend.schemas import WorkspaceOwnerScope
from backend.storage.s3 import S3ObjectStorage

JobDispatcher = Callable[[UUID, UUID], Awaitable[None]]
CompanionDispatcher = Callable[[UUID, UUID, UUID], Awaitable[None]]


@dataclass
class AppRuntimeState:
    """Mutable per-container state tracked on app.state."""

    settings: Settings
    repository: WorkspaceRepository
    presigner: S3ObjectStorage
    dispatch_job: JobDispatcher
    dispatch_companion: CompanionDispatcher
    query_encoder: QueryEncoderProtocol
    reranker: RerankerProtocol
    nli_verifier: NliVerifierProtocol
    copilot_llm: object
    rate_limiter: SlidingWindowIpRateLimiter
    first_health_check_pending: bool = True

    def consume_cold_start_flag(self) -> bool:
        """Return True on the first health probe after container boot, False thereafter."""
        if self.first_health_check_pending:
            self.first_health_check_pending = False
            return True
        return False


def get_runtime_state(request: Request) -> AppRuntimeState:
    state: AppRuntimeState = request.app.state.runtime
    return state


def get_app_settings(request: Request) -> Settings:
    return get_runtime_state(request).settings


def get_repository(request: Request) -> WorkspaceRepository:
    return get_runtime_state(request).repository


def get_presigner(request: Request) -> S3ObjectStorage:
    return get_runtime_state(request).presigner


def get_job_dispatcher(request: Request) -> JobDispatcher:
    return get_runtime_state(request).dispatch_job


def get_companion_dispatcher(request: Request) -> CompanionDispatcher:
    return get_runtime_state(request).dispatch_companion


def get_query_encoder(request: Request) -> QueryEncoderProtocol:
    return get_runtime_state(request).query_encoder


def get_reranker(request: Request) -> RerankerProtocol:
    return get_runtime_state(request).reranker


def get_nli_verifier(request: Request) -> NliVerifierProtocol:
    return get_runtime_state(request).nli_verifier


def get_copilot_llm(request: Request) -> object:
    return get_runtime_state(request).copilot_llm


def get_rate_limiter(request: Request) -> SlidingWindowIpRateLimiter:
    return get_runtime_state(request).rate_limiter


def require_db_configured(request: Request) -> None:
    if not get_app_settings(request).db_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="DATABASE_URL is not configured on this server.",
        )


def extract_bearer_token(request: Request) -> str | None:
    """Extract a Bearer token from the Authorization header if present."""
    header = request.headers.get("authorization", "").strip()
    if not header:
        return None
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


async def get_optional_current_user(request: Request) -> dict[str, Any] | None:
    """Resolve the signed-in user from a Bearer token with zero DB hits for guests."""
    token = extract_bearer_token(request)
    if not token or not get_app_settings(request).db_configured:
        return None
    repo = get_repository(request)
    return await repo.get_user_by_session_token_hash(hash_session_token(token))


def compute_workspace_permissions(
    ws_row: Mapping[str, Any],
    current_user: Mapping[str, Any] | None,
) -> tuple[WorkspaceOwnerScope, bool]:
    """Compute public-safe owner_scope and can_delete flags without exposing owner UUID."""
    is_demo = bool(ws_row.get("is_public_demo"))
    owner_id = ws_row.get("owner_user_id")
    viewer_id = current_user.get("id") if current_user is not None else None
    if is_demo:
        return "showcase", False
    if owner_id is not None and viewer_id is not None and owner_id == viewer_id:
        return "personal", True
    return "community", False


async def ensure_workspace_readable(
    repo: WorkspaceRepository,
    slug: str,
    current_user: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return workspace access metadata or raise 404 if missing or private to another user."""
    lookup = getattr(repo, "get_workspace_access", None)
    if callable(lookup):
        access = await lookup(slug)
    else:
        ws = await repo.get_workspace_by_slug(slug)
        access = (
            {
                "id": ws["id"],
                "is_public_demo": bool(ws.get("is_public_demo")),
                "owner_user_id": ws.get("owner_user_id"),
            }
            if ws is not None
            else None
        )
    if access is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )
    is_demo = bool(access.get("is_public_demo"))
    owner_id = access.get("owner_user_id")
    viewer_id = current_user.get("id") if current_user is not None else None
    if not is_demo and owner_id is not None and owner_id != viewer_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workspace '{slug}' was not found.",
        )
    return dict(access)
