"""Health endpoint reporting Neon DB, pgvector, R2, and cold-start status."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Depends

from backend import __version__
from backend.api.deps import AppRuntimeState, get_repository, get_runtime_state
from backend.db.repository import WorkspaceRepository
from backend.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def get_health(
    state: AppRuntimeState = Depends(get_runtime_state),  # noqa: B008
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
) -> HealthResponse:
    """Report gateway readiness, Neon pgvector connectivity, and container cold-start flag."""
    cold_start = state.consume_cold_start_flag()
    db_connected = False
    pgvector_installed = False
    db_latency_ms: float | None = None
    db_status: Literal["connected", "unconfigured", "error"] = "unconfigured"

    if state.settings.db_configured:
        try:
            db_connected, pgvector_installed, db_latency_ms = await repo.ping_db()
            db_status = "connected" if db_connected else "error"
        except Exception:
            db_connected = False
            pgvector_installed = False
            db_latency_ms = None
            db_status = "error"

    overall_status: Literal["ok", "degraded"] = "ok" if db_connected else "degraded"
    return HealthResponse(
        status=overall_status,
        db_connected=db_connected,
        db_status=db_status,
        pgvector_installed=pgvector_installed,
        db_latency_ms=db_latency_ms,
        storage_configured=state.settings.storage_configured,
        r2_configured=state.settings.storage_configured,
        onnx_ready=state.query_encoder.is_ready,
        cold_start=cold_start,
        version=__version__,
        timestamp=datetime.now(UTC),
    )
