"""Job trace span recorder and cost/speedup math for the GPU Fan-Out Waterfall."""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

import psycopg

HardwareTier = Literal["CPU", "GPU_T4", "GPU_L4"]

# Approximate Modal per-second compute rates (USD/sec)
HARDWARE_COST_PER_SEC_USD: dict[str, float] = {
    "CPU": 0.000038,
    "GPU_T4": 0.000164,
    "GPU_L4": 0.000222,
}

_COLD_START_LOCK = threading.Lock()
_COLD_START_REPORTED = False


def current_worker_id(prefix: str = "worker") -> str:
    """Return a concise container/process identifier for trace spans."""
    modal_task = os.environ.get("MODAL_TASK_ID", "").strip()
    if modal_task:
        return f"{prefix}-{modal_task[:12]}"
    host = os.environ.get("HOSTNAME", "").strip() or os.environ.get("COMPUTERNAME", "").strip()
    if host:
        return f"{prefix}-{host[:10]}-{os.getpid()}"
    return f"{prefix}-pid{os.getpid()}"


def claim_cold_start_ms(load_duration_ms: int = 0) -> int:
    """Return load_duration_ms once per container process lifetime, then 0."""
    global _COLD_START_REPORTED
    with _COLD_START_LOCK:
        if _COLD_START_REPORTED:
            return 0
        _COLD_START_REPORTED = True
        return max(0, int(load_duration_ms))


def compute_span_cost_usd(hardware_tier: str, duration_ms: int) -> float:
    """Estimate compute cost in USD for a single trace span."""
    rate = HARDWARE_COST_PER_SEC_USD.get(hardware_tier, HARDWARE_COST_PER_SEC_USD["CPU"])
    return round(rate * (max(0, duration_ms) / 1000.0), 6)


def compute_peak_workers(spans: Sequence[Mapping[str, Any]]) -> int:
    """Compute maximum concurrent trace spans via sweep-line overlap counting."""
    events: list[tuple[int, int]] = []
    for span in spans:
        start = int(span.get("start_offset_ms", 0))
        end = max(start, int(span.get("end_offset_ms", start)))
        if end == start:
            # Zero-duration span counts as instantaneous concurrency 1 at start
            events.append((start, 1))
            events.append((start, -1))
        else:
            events.append((start, 1))
            events.append((end, -1))

    if not events:
        return 1

    # Process end events (-1) before start events (+1) at identical timestamps
    # so back-to-back sequential spans do not double-count.
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        if active > peak:
            peak = active
    return max(1, peak)


def compute_trace_summary(
    spans: Sequence[Mapping[str, Any]],
    wall_clock_ms: int | None = None,
) -> dict[str, Any]:
    """Aggregate cumulative compute, wall-clock duration, speedup ratio, and cost."""
    cumulative_ms = 0
    max_end = 0
    total_cost = 0.0

    for span in spans:
        start = int(span.get("start_offset_ms", 0))
        end = max(start, int(span.get("end_offset_ms", start)))
        duration = end - start
        cumulative_ms += duration
        if end > max_end:
            max_end = end
        cost = span.get("estimated_cost_usd")
        if cost is not None:
            total_cost += float(cost)
        else:
            total_cost += compute_span_cost_usd(str(span.get("hardware_tier", "CPU")), duration)

    resolved_wall = wall_clock_ms if wall_clock_ms is not None else max_end
    resolved_wall = max(0, int(resolved_wall))
    speedup = (
        round(float(cumulative_ms) / max(float(resolved_wall), 1.0), 2)
        if resolved_wall > 0 and cumulative_ms > 0
        else 1.0
    )

    return {
        "wall_clock_ms": resolved_wall,
        "cumulative_compute_ms": cumulative_ms,
        "parallel_speedup_ratio": speedup,
        "peak_worker_count": compute_peak_workers(spans),
        "estimated_cost_usd": round(total_cost, 6),
    }


class JobTracer:
    """Async context manager recording execution spans into job_trace_spans."""

    def __init__(
        self,
        repository: Any,
        job_id: UUID,
        workspace_id: UUID,
        job_started_at: datetime | None = None,
    ) -> None:
        self._repository = repository
        self.job_id = job_id
        self.workspace_id = workspace_id
        self.job_started_at = job_started_at or datetime.now(UTC)

    def offset_ms(self) -> int:
        """Return elapsed milliseconds since the ingestion job started."""
        elapsed = (datetime.now(UTC) - self.job_started_at).total_seconds() * 1000.0
        return max(0, int(elapsed))

    @asynccontextmanager
    async def span(
        self,
        stage: str,
        label: str,
        *,
        hardware_tier: HardwareTier = "CPU",
        worker_id: str | None = None,
        cold_start_ms: int = 0,
    ) -> AsyncIterator[UUID]:
        """Record a RUNNING span on entry and COMPLETED/FAILED span on exit."""
        start_ms = self.offset_ms()
        span_id: UUID = await self._repository.insert_trace_span(
            job_id=self.job_id,
            workspace_id=self.workspace_id,
            stage=stage,
            label=label,
            worker_id=worker_id or current_worker_id(hardware_tier.lower()),
            hardware_tier=hardware_tier,
            start_offset_ms=start_ms,
            end_offset_ms=start_ms,
            cold_start_ms=cold_start_ms,
            status="RUNNING",
            estimated_cost_usd=0.0,
        )
        status = "COMPLETED"
        try:
            yield span_id
        except BaseException:
            status = "FAILED"
            raise
        finally:
            end_ms = max(start_ms, self.offset_ms())
            cost = compute_span_cost_usd(hardware_tier, end_ms - start_ms)
            await self._repository.complete_trace_span(
                span_id,
                end_offset_ms=end_ms,
                status=status,
                estimated_cost_usd=cost,
            )


@contextmanager
def sync_worker_span(
    database_url: str,
    *,
    job_id: UUID,
    workspace_id: UUID,
    job_started_at: datetime,
    stage: str,
    label: str,
    hardware_tier: HardwareTier,
    worker_id: str | None = None,
    cold_start_ms: int = 0,
) -> Iterator[None]:
    """Best-effort synchronous span recorder for remote Modal GPU worker processes."""
    if not database_url.strip():
        yield
        return

    def _offset() -> int:
        return max(0, int((datetime.now(UTC) - job_started_at).total_seconds() * 1000.0))

    span_id: UUID | None = None
    start_ms = _offset()
    try:
        with psycopg.connect(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO job_trace_spans (
                        job_id, workspace_id, stage, label, worker_id,
                        hardware_tier, start_offset_ms, end_offset_ms,
                        cold_start_ms, status, estimated_cost_usd
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'RUNNING', 0)
                    RETURNING id;
                    """,
                    (
                        job_id,
                        workspace_id,
                        stage,
                        label,
                        worker_id or current_worker_id(hardware_tier.lower()),
                        hardware_tier,
                        start_ms,
                        start_ms,
                        max(0, int(cold_start_ms)),
                    ),
                )
                row = cur.fetchone()
                if row is not None:
                    span_id = row[0]
            conn.commit()
    except Exception:
        span_id = None

    final_status = "COMPLETED"
    try:
        yield
    except BaseException:
        final_status = "FAILED"
        raise
    finally:
        if span_id is not None:
            end_ms = max(start_ms, _offset())
            cost = compute_span_cost_usd(hardware_tier, end_ms - start_ms)
            try:
                with psycopg.connect(database_url) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            UPDATE job_trace_spans
                            SET end_offset_ms = %s,
                                status = %s,
                                estimated_cost_usd = %s
                            WHERE id = %s;
                            """,
                            (end_ms, final_status, cost, span_id),
                        )
                    conn.commit()
            except Exception:
                pass
