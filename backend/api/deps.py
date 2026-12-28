"""Shared FastAPI dependencies and container runtime state."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import UUID

from fastapi import HTTPException, Request, status

from backend.api.rate_limit import SlidingWindowIpRateLimiter
from backend.config import Settings
from backend.db.repository import WorkspaceRepository
from backend.retrieval.encoders import QueryEncoderProtocol
from backend.retrieval.nli_verifier import NliVerifierProtocol
from backend.retrieval.reranker import RerankerProtocol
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
