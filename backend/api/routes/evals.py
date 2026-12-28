"""Automated benchmark and evaluation readout endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from backend.api.deps import get_repository, require_db_configured
from backend.db.repository import WorkspaceRepository
from backend.schemas import EvalRunOut, LatestEvalsResponse

router = APIRouter(
    prefix="/evals",
    tags=["evals"],
    dependencies=[Depends(require_db_configured)],
)


@router.get("/latest", response_model=LatestEvalsResponse)
async def get_latest_evals(
    run_label: str | None = Query(default=None, max_length=120),  # noqa: B008
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
) -> LatestEvalsResponse:
    """Return all retrieval mode rows from the most recent persisted evaluation run."""
    rows = await repo.list_latest_eval_runs(run_label=run_label)
    if not rows:
        return LatestEvalsResponse(run_label=None, runs=[])
    runs = [EvalRunOut.model_validate(row) for row in rows]
    return LatestEvalsResponse(run_label=runs[0].run_label, runs=runs)
