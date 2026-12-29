"""50-VU async HTTP load benchmark mirroring evals/k6_search.js (0.1s VU think-time)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np

SAMPLES = [
    ("raft-consensus-talk", "randomized election timeout RequestVote"),
    ("flash-attention-io-paper", "Theorem 1 SRAM HBM IO complexity"),
    ("distributed-token-bucket-repo", "ConsistentHashRing locate_shard token bucket"),
    ("distributed-token-bucket-repo", "try_acquire check_quota rate_limiter.py"),
]


async def _run_bench(base_url: str, vus: int, total_requests: int) -> dict[str, object]:
    base = base_url.rstrip("/")
    wall_ms: list[float] = []
    server_ms: list[float] = []
    errors = 0
    counter = 0
    lock = asyncio.Lock()

    async with httpx.AsyncClient(
        timeout=30.0,
        limits=httpx.Limits(max_connections=vus, max_keepalive_connections=vus),
    ) as client:
        # Warm container & LRU cache across all 4 queries.
        for slug, q in SAMPLES:
            await client.post(
                f"{base}/api/v1/workspaces/{slug}/search",
                json={"query": q, "mode": "hybrid_rrf_rerank", "top_k": 10, "include_xray": True},
            )

        async def _worker() -> None:
            nonlocal counter, errors
            while True:
                async with lock:
                    if counter >= total_requests:
                        return
                    idx = counter
                    counter += 1
                slug, q = SAMPLES[idx % len(SAMPLES)]
                t0 = time.perf_counter()
                try:
                    resp = await client.post(
                        f"{base}/api/v1/workspaces/{slug}/search",
                        json={
                            "query": q,
                            "mode": "hybrid_rrf_rerank",
                            "top_k": 10,
                            "include_xray": True,
                        },
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code == 200:
                        wall_ms.append(dt)
                        server_ms.append(float(resp.json()["telemetry"]["total_ms"]))
                    else:
                        errors += 1
                except Exception:
                    errors += 1
                await asyncio.sleep(0.1)

        t_start = time.perf_counter()
        await asyncio.gather(*[_worker() for _ in range(vus)])
        total_s = max(time.perf_counter() - t_start, 0.001)

    report = {
        "base_url": base,
        "vus": vus,
        "requests": total_requests,
        "errors": errors,
        "rps": round(total_requests / total_s, 1),
        "client_p50_ms": round(float(np.percentile(wall_ms, 50)), 2) if wall_ms else None,
        "client_p95_ms": round(float(np.percentile(wall_ms, 95)), 2) if wall_ms else None,
        "server_p50_ms": round(float(np.percentile(server_ms, 50)), 2) if server_ms else None,
        "server_p95_ms": round(float(np.percentile(server_ms, 95)), 2) if server_ms else None,
    }
    print(json.dumps(report, indent=2))
    out = Path(__file__).resolve().parent / "latest_load_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="50-VU hybrid search latency benchmark.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--vus", type=int, default=50)
    parser.add_argument("--requests", type=int, default=250)
    args = parser.parse_args()
    asyncio.run(_run_bench(args.base_url, args.vus, args.requests))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
