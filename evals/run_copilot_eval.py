"""30-prompt Two-Part Copilot NLI Faithfulness & Trap Abstention evaluation suite.

Usage:
  .venv\\Scripts\\python.exe evals/run_copilot_eval.py --base-url https://<modal-url> --run-label phase8-... --persist
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COPILOT_PROMPTS: list[dict[str, Any]] = [
    # 25 grounded technical + code-drift questions across all 3 showcase workspaces
    {"id": "c-01", "slug": "raft-consensus-talk", "trap": False, "q": "What are the three server roles in Raft?"},
    {"id": "c-02", "slug": "raft-consensus-talk", "trap": False, "q": "How do randomized election timeouts prevent split votes?"},
    {"id": "c-03", "slug": "raft-consensus-talk", "trap": False, "q": "When does a Raft leader advance commitIndex?"},
    {"id": "c-04", "slug": "raft-consensus-talk", "trap": False, "q": "How does a voter check whether a candidate log is more up-to-date?"},
    {"id": "c-05", "slug": "raft-consensus-talk", "trap": False, "q": "Why is joint consensus C_old,new required when resizing a cluster?"},
    {"id": "c-06", "slug": "raft-consensus-talk", "trap": False, "q": "How does InstallSnapshot help lagging replicas catch up?"},
    {"id": "c-07", "slug": "raft-consensus-talk", "trap": False, "q": "What p99 commit latency did raft-bench show on multi-az-wan?"},
    {"id": "c-08", "slug": "raft-consensus-talk", "trap": False, "q": "What happened in the Jepsen partition nemesis log?"},
    {"id": "c-09", "slug": "flash-attention-io-paper", "trap": False, "q": "What is the bandwidth difference between A100 HBM and on-chip SRAM?"},
    {"id": "c-10", "slug": "flash-attention-io-paper", "trap": False, "q": "How does online softmax rescaling avoid scanning the whole row twice?"},
    {"id": "c-11", "slug": "flash-attention-io-paper", "trap": False, "q": "What HBM IO complexity bound does Theorem 1 prove for FlashAttention?"},
    {"id": "c-12", "slug": "flash-attention-io-paper", "trap": False, "q": "How are block sizes B_c and B_r selected in Algorithm 1?"},
    {"id": "c-13", "slug": "flash-attention-io-paper", "trap": False, "q": "What does FlashAttention save for the backward pass instead of the N x N matrix?"},
    {"id": "c-14", "slug": "flash-attention-io-paper", "trap": False, "q": "How does FlashAttention keep fused dropout reproducible during recomputation?"},
    {"id": "c-15", "slug": "flash-attention-io-paper", "trap": False, "q": "How fast does GPT-2 small train with FlashAttention compared to PyTorch and Megatron-LM?"},
    {"id": "c-16", "slug": "flash-attention-io-paper", "trap": False, "q": "How does block-sparse FlashAttention change the IO complexity?"},
    {"id": "c-17", "slug": "distributed-token-bucket-repo", "trap": False, "q": "How does the token bucket handle burst traffic without race conditions?"},
    {"id": "c-18", "slug": "distributed-token-bucket-repo", "trap": False, "q": "Did try_acquire in rate_limiter.py change or get renamed in the repo?"},
    {"id": "c-19", "slug": "distributed-token-bucket-repo", "trap": False, "q": "How did the signature of check_quota change in rate_limiter.py?"},
    {"id": "c-20", "slug": "distributed-token-bucket-repo", "trap": False, "q": "Is legacy_rate_helper still present in the repository?"},
    {"id": "c-21", "slug": "distributed-token-bucket-repo", "trap": False, "q": "How does ConsistentHashRing.locate_shard route bucket keys?"},
    {"id": "c-22", "slug": "distributed-token-bucket-repo", "trap": False, "q": "What arguments does build_eval_args serialize for Redis EVALSHA?"},
    {"id": "c-23", "slug": "distributed-token-bucket-repo", "trap": False, "q": "What burst limits are defined in TIER_BURST_LIMITS?"},
    {"id": "c-24", "slug": "distributed-token-bucket-repo", "trap": False, "q": "How does compute_retry_after_ms calculate HTTP 429 backoff?"},
    {"id": "c-25", "slug": "distributed-token-bucket-repo", "trap": False, "q": "What p99 EVALSHA latency was measured in the redis-benchmark load test?"},
    # 5 off-topic trap questions (must abstain without hallucinating citations)
    {"id": "t-01", "slug": "raft-consensus-talk", "trap": True, "q": "How does BGP route flapping affect autonomous system peering tables?"},
    {"id": "t-02", "slug": "flash-attention-io-paper", "trap": True, "q": "What is the best temperature for proofing sourdough bread dough overnight?"},
    {"id": "t-03", "slug": "distributed-token-bucket-repo", "trap": True, "q": "How do Kubernetes HorizontalPodAutoscaler custom metrics configure v2beta2?"},
    {"id": "t-04", "slug": "raft-consensus-talk", "trap": True, "q": "What was the winning score of the 2022 FIFA World Cup final?"},
    {"id": "t-05", "slug": "flash-attention-io-paper", "trap": True, "q": "How do TLS 1.3 0-RTT session tickets prevent replay attacks?"},
]


async def _consume_verification(client: httpx.AsyncClient, base: str, prompt: dict[str, Any]) -> dict[str, Any]:
    verification: dict[str, Any] = {}
    async with client.stream(
        "POST",
        f"{base}/api/v1/workspaces/{prompt['slug']}/ask",
        json={
            "question": prompt["q"],
            "mode": "hybrid_rrf_rerank",
            "top_k": 6,
            "include_deep_dive": False,
        },
        headers={"Accept": "text/event-stream"},
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            raise RuntimeError(f"Ask failed ({resp.status_code}) on {prompt['id']}: {body[:200]}")
        cur_event = ""
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                cur_event = line[6:].strip()
            elif line.startswith("data:") and cur_event == "verification":
                verification = json.loads(line[5:].strip())
    return verification


async def run_copilot_eval(base_url: str, *, run_label: str | None, persist: bool) -> dict[str, Any]:
    base = base_url.rstrip("/")
    grounded_scores: list[float] = []
    trap_abstained = 0
    trap_total = 0
    details: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        for p in COPILOT_PROMPTS:
            ver = await _consume_verification(client, base, p)
            score = float(ver.get("faithfulness_score") or 0.0)
            abstained = bool(ver.get("abstained"))
            if p["trap"]:
                trap_total += 1
                if abstained:
                    trap_abstained += 1
            else:
                grounded_scores.append(score)
            details.append({"id": p["id"], "trap": p["trap"], "abstained": abstained, "faithfulness": score})
            print(f"{p['id']} | trap={str(p['trap']):5s} | abstained={str(abstained):5s} | score={score:.4f}")

    mean_faithfulness = round(sum(grounded_scores) / max(len(grounded_scores), 1), 4)
    trap_rate = round(trap_abstained / max(trap_total, 1), 4)
    print(f"\nGrounded Part-1 Faithfulness: {mean_faithfulness:.2%} | Trap Abstention: {trap_rate:.0%} ({trap_abstained}/{trap_total})")

    if persist and run_label:
        from backend.config import get_settings
        from backend.db.pool import DatabasePoolManager
        from backend.db.repository import WorkspaceRepository

        settings = get_settings()
        pool = DatabasePoolManager()
        await pool.open(settings.database_url)
        repo = WorkspaceRepository(pool)
        try:
            await repo.update_eval_run_copilot_faithfulness(run_label, mean_faithfulness)
        finally:
            await pool.close()

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "base_url": base,
        "run_label": run_label,
        "grounded_faithfulness": mean_faithfulness,
        "trap_abstention_rate": trap_rate,
        "trap_abstained": trap_abstained,
        "trap_total": trap_total,
        "prompts": details,
    }
    (REPO_ROOT / "evals" / "latest_copilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Two-Part Copilot NLI faithfulness and trap abstention.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--run-label", default=None)
    parser.add_argument("--persist", action="store_true")
    args = parser.parse_args()

    from backend.db.pool import create_selector_event_loop

    asyncio.run(
        run_copilot_eval(args.base_url, run_label=args.run_label, persist=args.persist),
        loop_factory=create_selector_event_loop,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
