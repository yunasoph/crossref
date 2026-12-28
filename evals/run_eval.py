"""5-mode retrieval ablation harness over evals/golden_queries.json (writes to Neon eval_runs).

Usage:
  .venv\\Scripts\\python.exe evals/run_eval.py --base-url https://<modal-url> --persist
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODES = ("vector_only", "lexical_only", "visual_only", "hybrid_rrf", "hybrid_rrf_rerank")


def _hit_matches(item: dict[str, Any], expected: dict[str, Any]) -> bool:
    exp_mods = expected.get("expected_modalities")
    if exp_mods and item.get("modality") not in exp_mods:
        return False
    blob = " ".join(
        str(item.get(k) or "") for k in ("title", "snippet", "locator", "citation_label")
    ).lower()
    subs = [str(s).lower() for s in expected.get("expected_substrings") or []]
    return any(s in blob for s in subs) if subs else False


async def evaluate(base_url: str, dataset_path: Path, *, run_label: str, persist: bool) -> dict[str, Any]:
    queries = json.loads(dataset_path.read_text(encoding="utf-8"))
    base = base_url.rstrip("/")

    results_by_mode: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=45.0) as client:
        # Warm container & ONNX models before recording latency percentiles.
        first_q = queries[0]
        await client.post(
            f"{base}/api/v1/workspaces/{first_q['workspace_slug']}/search",
            json={"query": first_q["query"], "mode": "hybrid_rrf_rerank", "top_k": 10, "include_xray": True},
        )

        for mode in MODES:
            hits_at_5 = 0
            vis_total = 0
            vis_hits_at_5 = 0
            rr_sum = 0.0
            latencies_ms: list[float] = []

            for q in queries:
                t0 = time.perf_counter()
                resp = await client.post(
                    f"{base}/api/v1/workspaces/{q['workspace_slug']}/search",
                    json={
                        "query": q["query"],
                        "mode": mode,
                        "scope": "all",
                        "top_k": 10,
                        "include_xray": True,
                    },
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    raise RuntimeError(f"Search failed ({resp.status_code}) on {q['id']}/{mode}: {resp.text}")
                data = resp.json()
                latencies_ms.append(float(data["telemetry"]["total_ms"]) or elapsed_ms)
                items = data.get("results") or []

                rank_hit = None
                for idx, item in enumerate(items[:10], start=1):
                    if _hit_matches(item, q):
                        rank_hit = idx
                        break

                is_vis = q.get("category") == "visual_only"
                if is_vis:
                    vis_total += 1
                if rank_hit is not None:
                    rr_sum += 1.0 / rank_hit
                    if rank_hit <= 5:
                        hits_at_5 += 1
                        if is_vis:
                            vis_hits_at_5 += 1

            n = max(len(queries), 1)
            row = {
                "run_label": run_label,
                "retrieval_mode": mode,
                "dataset_size": len(queries),
                "recall_at_5": round(hits_at_5 / n, 4),
                "visual_recall_at_5": round(vis_hits_at_5 / max(vis_total, 1), 4),
                "mrr_at_10": round(rr_sum / n, 4),
                "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
                "avg_cost_per_hour_usd": 0.0155,
            }
            results_by_mode.append(row)
            print(
                f"{mode:18s} | Recall@5={row['recall_at_5']:.1%} | "
                f"Visual@5={row['visual_recall_at_5']:.1%} | MRR@10={row['mrr_at_10']:.3f} | "
                f"p95={row['p95_latency_ms']:.1f}ms"
            )

    if persist:
        from backend.config import get_settings
        from backend.db.pool import DatabasePoolManager
        from backend.db.repository import WorkspaceRepository

        settings = get_settings()
        pool = DatabasePoolManager()
        await pool.open(settings.database_url)
        repo = WorkspaceRepository(pool)
        try:
            for row in results_by_mode:
                await repo.insert_eval_run(**row)
        finally:
            await pool.close()

    report = {
        "run_label": run_label,
        "generated_at": datetime.now(UTC).isoformat(),
        "base_url": base,
        "modes": results_by_mode,
    }
    out_path = REPO_ROOT / "evals" / "latest_retrieval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 60-query 5-mode retrieval ablation.")
    parser.add_argument("--base-url", required=True, help="Target FastAPI base URL.")
    parser.add_argument("--dataset", default=str(REPO_ROOT / "evals" / "golden_queries.json"))
    parser.add_argument("--run-label", default=f"phase8-{datetime.now(UTC).strftime('%Y%m%d-%H%M')}")
    parser.add_argument("--persist", action="store_true", help="Insert results into Neon eval_runs.")
    args = parser.parse_args()

    from backend.db.pool import create_selector_event_loop

    asyncio.run(
        evaluate(args.base_url, Path(args.dataset), run_label=args.run_label, persist=args.persist),
        loop_factory=create_selector_event_loop,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
