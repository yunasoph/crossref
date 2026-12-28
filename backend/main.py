"""FastAPI application factory and ASGI entrypoint for CrossRef."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend import __version__
from backend.api import copilot
from backend.api.deps import AppRuntimeState, CompanionDispatcher, JobDispatcher
from backend.api.rate_limit import SlidingWindowIpRateLimiter
from backend.api.routes import auth, evals, health, jobs, uploads, workspaces
from backend.config import Settings, get_settings
from backend.db.pool import DatabasePoolManager, ensure_windows_selector_event_loop
from backend.db.repository import WorkspaceRepository
from backend.pipeline.orchestrator import (
    build_default_companion_dispatcher,
    build_default_dispatcher,
)
from backend.retrieval.encoders import OnnxQueryEncoderService, QueryEncoderProtocol
from backend.retrieval.nli_verifier import NliVerifierProtocol, OnnxDebertaNliVerifier
from backend.retrieval.reranker import OnnxCrossEncoderReranker, RerankerProtocol
from backend.storage.s3 import S3ObjectStorage

ensure_windows_selector_event_loop()


def create_app(
    settings: Settings | None = None,
    *,
    repository: WorkspaceRepository | None = None,
    presigner: S3ObjectStorage | None = None,
    job_dispatcher: JobDispatcher | None = None,
    companion_dispatcher: CompanionDispatcher | None = None,
    query_encoder: QueryEncoderProtocol | None = None,
    reranker: RerankerProtocol | None = None,
    nli_verifier: NliVerifierProtocol | None = None,
    copilot_llm: copilot.CopilotLLMProtocol | None = None,
    rate_limiter: SlidingWindowIpRateLimiter | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    pool_manager = DatabasePoolManager()
    resolved_repo = repository or WorkspaceRepository(pool_manager)
    resolved_presigner = presigner or S3ObjectStorage(resolved_settings)
    resolved_dispatcher = job_dispatcher or build_default_dispatcher(
        resolved_repo,
        resolved_settings,
        resolved_presigner,
    )
    resolved_companion_dispatcher = companion_dispatcher or build_default_companion_dispatcher(
        resolved_repo,
        resolved_settings,
        resolved_presigner,
    )
    resolved_encoder: QueryEncoderProtocol = query_encoder or OnnxQueryEncoderService(
        bge_model_name=resolved_settings.bge_model_name,
        siglip_onnx_model_name=resolved_settings.siglip_onnx_model_name,
        cache_maxsize=resolved_settings.query_cache_maxsize,
        hf_token=resolved_settings.hf_token,
    )
    resolved_reranker: RerankerProtocol = reranker or OnnxCrossEncoderReranker(
        model_name=resolved_settings.reranker_onnx_model_name,
        hf_token=resolved_settings.hf_token,
    )
    resolved_nli: NliVerifierProtocol = nli_verifier or OnnxDebertaNliVerifier(
        model_name=resolved_settings.nli_onnx_model_name,
        hf_token=resolved_settings.hf_token,
    )
    resolved_llm: copilot.CopilotLLMProtocol = copilot_llm or copilot.GroqStreamingChatClient(
        resolved_settings
    )
    resolved_rate_limiter = rate_limiter or SlidingWindowIpRateLimiter()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if repository is None and resolved_settings.db_configured:
            await pool_manager.open(resolved_settings.database_url)
        try:
            yield
        finally:
            if repository is None:
                await pool_manager.close()

    application = FastAPI(
        title="CrossRef API",
        version=__version__,
        description="Serverless Video-First Multi-Modal Intelligence Studio API",
        lifespan=lifespan,
    )
    application.state.runtime = AppRuntimeState(
        settings=resolved_settings,
        repository=resolved_repo,
        presigner=resolved_presigner,
        dispatch_job=resolved_dispatcher,
        dispatch_companion=resolved_companion_dispatcher,
        query_encoder=resolved_encoder,
        reranker=resolved_reranker,
        nli_verifier=resolved_nli,
        copilot_llm=resolved_llm,
        rate_limiter=resolved_rate_limiter,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_origin_regex=resolved_settings.cors_origin_regex or None,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router, prefix="/api/v1")
    application.include_router(auth.router, prefix="/api/v1")
    application.include_router(evals.router, prefix="/api/v1")
    application.include_router(uploads.router, prefix="/api/v1")
    application.include_router(workspaces.router, prefix="/api/v1")
    application.include_router(copilot.router, prefix="/api/v1")
    application.include_router(jobs.router, prefix="/api/v1")

    return application


app = create_app()
