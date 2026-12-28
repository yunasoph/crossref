"""Phase 6 tests: NLI verifier, Two-Part SSE Copilot, trap abstention, and IP rate limits."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.api.copilot import ThinkTagStreamFilter
from backend.api.rate_limit import SlidingWindowIpRateLimiter
from backend.config import Settings
from backend.main import create_app
from backend.pipeline.embedder import BGE_EMBEDDING_DIM, format_pgvector
from backend.retrieval.nli_verifier import (
    NliScores,
    OnnxDebertaNliVerifier,
    classify_entailment,
    extract_inline_citations,
    split_claim_sentences,
)
from backend.tests.conftest import (
    DeterministicTestCopilotLLM,
    DeterministicTestEncoder,
    DeterministicTestNliVerifier,
    DeterministicTestReranker,
    FakeWorkspaceRepository,
)


def _unit_vec(seed: int, dim: int = BGE_EMBEDDING_DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_raw += line.split(":", 1)[1].strip()
        if data_raw:
            events.append((ev_name, json.loads(data_raw)))
    return events


async def _seed_copilot_workspace(
    repo: FakeWorkspaceRepository,
    slug: str = "rate-limiter-talk",
) -> None:
    ws_row, _job_id = await repo.create_workspace_with_job(
        title="Rate Limiter Talk",
        description="Distributed token bucket walkthrough",
        requested_slug=slug,
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        companions=[
            {"source_type": "github", "title": "Repo", "source_url": "https://github.com/ex/rl"}
        ],
    )
    ws_id = ws_row["id"]
    gh_src_id = ws_row["companions"][0]["id"]
    vec = _unit_vec(11)
    await repo.save_chapters_and_segments(
        ws_id,
        duration_sec=120,
        heatmap_color_map={"chapter:0": "#c2480f"},
        chapters=[
            {
                "chapter_index": 0,
                "title": "Token Buckets",
                "summary": "Redis token bucket rate limiter design.",
                "start_sec": 0.0,
                "end_sec": 120.0,
                "key_concepts": ["redis", "token", "bucket"],
            }
        ],
        segments=[
            {
                "chapter_index": 0,
                "segment_index": 0,
                "start_sec": 0.0,
                "end_sec": 35.0,
                "text": (
                    "Redis token bucket rate limiter absorbs burst traffic using atomic Lua "
                    "scripts and calls try_acquire in rate_limiter.py."
                ),
                "embedding_literal": format_pgvector(vec),
            }
        ],
    )
    chunks = await repo.save_companion_chunks(
        ws_id,
        gh_src_id,
        [
            {
                "id": uuid4(),
                "source_type": "github",
                "locator": "rate_limiter.py",
                "title_or_symbol": "acquire_token",
                "chunk_type": "function",
                "start_pos": 10,
                "end_pos": 24,
                "content": "def acquire_token(bucket_key: str, cost: int = 1) -> bool:\n    pass",
                "preview_image_url": None,
                "metadata": {"language": "python", "symbol_short": "acquire_token"},
                "embedding_literal": format_pgvector(vec),
            }
        ],
    )
    await repo.save_code_drift_events(
        ws_id,
        gh_src_id,
        [
            {
                "timestamp_sec": 12.0,
                "source_channel": "transcript",
                "video_symbol": "try_acquire",
                "video_file_hint": "rate_limiter.py",
                "drift_status": "RENAMED_OR_MOVED",
                "current_chunk_id": chunks[0]["id"],
                "commit_sha": "abc1234",
                "commit_date": datetime.now(UTC),
                "explanation": "Renamed try_acquire to acquire_token in commit abc1234.",
            }
        ],
    )


def test_split_claim_sentences_handles_technical_tokens() -> None:
    text = (
        "- Theorem 3.2 bounds p99 latency below 0.70 ms, e.g. under burst traffic [pdf:p1]. "
        "It uses rate_limiter.py at v1.5 for token checks. [code:rate_limiter.py:10-24]\n"
        "- Refactored from try_acquire to acquire_token [video:0]."
    )
    sents = split_claim_sentences(text)
    assert len(sents) == 3
    assert "Theorem 3.2" in sents[0] and "0.70" in sents[0] and "[pdf:p1]" in sents[0]
    assert "rate_limiter.py" in sents[1] and "[code:rate_limiter.py:10-24]" in sents[1]
    assert "acquire_token" in sents[2] and "[video:0]" in sents[2]


def test_extract_inline_citations_multi_suffix_and_hallucinated() -> None:
    valid = {"[video:0]", "[video:28]", "[pdf:p1]", "[code:rate_limiter.py:10-24]"}
    sentence = (
        "Burst limits come from Redis [video:28s, pdf:p1] and not fake slides "
        "[frame:deadbeef]."
    )
    found_valid, found_invalid, cleaned = extract_inline_citations(sentence, valid)
    assert found_valid == ["[video:28]", "[pdf:p1]"]
    assert found_invalid == ["[frame:deadbeef]"]
    assert "[" not in cleaned
    assert cleaned.endswith("fake slides.")


def test_nli_thresholds_multi_citation_and_abstention(monkeypatch: pytest.MonkeyPatch) -> None:
    verifier = OnnxDebertaNliVerifier()
    assert classify_entailment(0.71) == "VERIFIED"
    assert classify_entailment(0.70) == "PARTIAL"
    assert classify_entailment(0.40) == "PARTIAL"
    assert classify_entailment(0.39) == "UNSUPPORTED"

    def _fake_score_pairs(pairs: list[tuple[str, str]]) -> list[NliScores]:
        scores: list[NliScores] = []
        for premise, hypothesis in pairs:
            if "Redis" in premise and "Redis" in hypothesis:
                scores.append(NliScores(entailment=0.92, contradiction=0.02, neutral=0.06))
            elif "partial" in hypothesis:
                scores.append(NliScores(entailment=0.55, contradiction=0.10, neutral=0.35))
            else:
                scores.append(NliScores(entailment=0.12, contradiction=0.60, neutral=0.28))
        return scores

    monkeypatch.setattr(verifier, "score_pairs", _fake_score_pairs)
    evidence = {
        "[video:0]": "Redis token buckets absorb bursts.",
        "[pdf:p1]": "Theorem 3.2 proves bounded latency.",
    }
    valid = set(evidence.keys())
    answer = (
        "Redis absorbs burst traffic [video:0, pdf:p1]. "
        "This is a partial claim [pdf:p1]. "
        "This claim has no citation at all."
    )
    res = verifier.verify_answer(answer, evidence_by_label=evidence, valid_labels=valid)
    assert res.abstained is False
    assert res.verified_count == 1
    assert res.partial_count == 1
    assert res.unsupported_count == 1
    assert res.sentences[0].verdict == "VERIFIED"
    assert res.sentences[0].entailment_score == pytest.approx(0.92, abs=1e-4)
    assert res.sentences[1].verdict == "PARTIAL"
    assert res.sentences[2].verdict == "UNSUPPORTED"
    assert res.sentences[2].entailment_score == 0.0
    assert res.faithfulness_score == pytest.approx((0.92 + 0.55 + 0.0) / 3.0, abs=1e-4)

    abstain = verifier.verify_answer(
        "This topic is not covered in the indexed video segments, visual keyframes, or "
        "companion sources.",
        evidence_by_label=evidence,
        valid_labels=valid,
    )
    assert abstain.abstained is True
    assert abstain.faithfulness_score == 1.0
    assert abstain.unsupported_count == 0


def test_think_tag_stream_filter_strips_split_reasoning_tags() -> None:
    flt = ThinkTagStreamFilter()
    chunks = ["<thi", "nk>internal scratchpad</th", "ink>Visible ", "answer!"]
    emitted = "".join(flt.feed(c) for c in chunks) + flt.flush()
    assert emitted == "Visible answer!"


async def test_ask_copilot_streams_all_events_in_order_with_drift(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
    fake_copilot_llm: DeterministicTestCopilotLLM,
) -> None:
    await _seed_copilot_workspace(fake_repo)
    fake_copilot_llm.part1_tokens = [
        "Redis token bucket rate limiter absorbs burst traffic [video:0]. ",
        "try_acquire was renamed to acquire_token [code:rate_limiter.py:10-24].",
    ]

    res = await client.post(
        "/api/v1/workspaces/rate-limiter-talk/ask",
        json={
            "question": "How does Redis rate limiter handle bursts and try_acquire?",
            "include_deep_dive": True,
        },
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert res.headers.get("x-ratelimit-limit") == "20"
    assert res.headers.get("x-ratelimit-remaining") == "19"

    events = _parse_sse(res.text)
    names = [name for name, _ in events]
    assert names[0] == "evidence"
    assert "source_token" in names
    assert "verification" in names
    assert "deep_dive_start" in names
    assert "deep_dive_token" in names
    assert names[-1] == "done"

    ev_idx = names.index("evidence")
    first_src_idx = names.index("source_token")
    ver_idx = names.index("verification")
    dd_start_idx = names.index("deep_dive_start")
    first_dd_idx = names.index("deep_dive_token")
    assert ev_idx < first_src_idx < ver_idx < dd_start_idx < first_dd_idx

    ev_payload = events[ev_idx][1]
    assert len(ev_payload["cards"]) >= 1
    assert len(ev_payload["drift_notes"]) == 1
    assert ev_payload["drift_notes"][0]["drift_status"] == "RENAMED_OR_MOVED"

    ver_payload = events[ver_idx][1]
    assert ver_payload["abstained"] is False
    assert ver_payload["context_kind"] == "verified_source"
    assert ver_payload["faithfulness_score"] > 0.7

    # Part 2 strips accidental bracketed citations and tags context_kind="general_knowledge".
    dd_start_payload = events[dd_start_idx][1]
    assert dd_start_payload["context_kind"] == "general_knowledge"
    dd_text = "".join(p["token"] for n, p in events if n == "deep_dive_token")
    assert "[video:999]" not in dd_text
    assert all(
        p["context_kind"] == "general_knowledge" for n, p in events if n == "deep_dive_token"
    )

    # Query alias + include_deep_dive=False omits Part 2.
    res_no_dd = await client.post(
        "/api/v1/workspaces/rate-limiter-talk/ask",
        json={"query": "Redis token bucket", "include_deep_dive": False},
    )
    assert res_no_dd.status_code == 200
    no_dd_names = [n for n, _ in _parse_sse(res_no_dd.text)]
    assert "deep_dive_start" not in no_dd_names
    assert "deep_dive_token" not in no_dd_names
    assert no_dd_names[-1] == "done"


async def test_ask_copilot_trap_question_abstains_cleanly(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
    fake_copilot_llm: DeterministicTestCopilotLLM,
) -> None:
    await _seed_copilot_workspace(fake_repo)
    fake_copilot_llm.part1_tokens = [
        "This topic is not covered in the indexed video segments, visual keyframes, or "
        "companion sources."
    ]
    res = await client.post(
        "/api/v1/workspaces/rate-limiter-talk/ask",
        json={"question": "How does BGP route reflector oscillation work in Cisco IOS?"},
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    ver_payload = next(p for n, p in events if n == "verification")
    assert ver_payload["abstained"] is True
    assert ver_payload["faithfulness_score"] == 1.0
    assert ver_payload["sentences"][0]["citations"] == []
    assert ver_payload["sentences"][0]["invalid_citations"] == []
    assert any(n == "deep_dive_token" for n, _ in events)


async def test_ask_copilot_404_and_503_guards(
    configured_settings: Settings,
    fake_repo: FakeWorkspaceRepository,
    fake_encoder: DeterministicTestEncoder,
    fake_reranker: DeterministicTestReranker,
    fake_nli_verifier: DeterministicTestNliVerifier,
) -> None:
    await _seed_copilot_workspace(fake_repo)
    unconfigured_llm = DeterministicTestCopilotLLM(configured=False)
    app = create_app(
        configured_settings,
        repository=fake_repo,  # type: ignore[arg-type]
        query_encoder=fake_encoder,
        reranker=fake_reranker,
        nli_verifier=fake_nli_verifier,
        copilot_llm=unconfigured_llm,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        missing = await ac.post("/api/v1/workspaces/missing-ws/ask", json={"question": "hi"})
        assert missing.status_code == 404

        no_llm = await ac.post(
            "/api/v1/workspaces/rate-limiter-talk/ask",
            json={"question": "hi"},
        )
        assert no_llm.status_code == 503


async def test_ip_rate_limits_ingestion_and_copilot(
    configured_settings: Settings,
    fake_repo: FakeWorkspaceRepository,
    fake_encoder: DeterministicTestEncoder,
    fake_reranker: DeterministicTestReranker,
    fake_nli_verifier: DeterministicTestNliVerifier,
    fake_copilot_llm: DeterministicTestCopilotLLM,
) -> None:
    now = [1000.0]
    limiter = SlidingWindowIpRateLimiter(window_sec=86400.0, clock=lambda: now[0])

    async def _noop_job(_ws: Any, _job: Any) -> None:
        return None

    async def _noop_comp(_ws: Any, _job: Any, _src: Any) -> None:
        return None

    app = create_app(
        configured_settings,
        repository=fake_repo,  # type: ignore[arg-type]
        job_dispatcher=_noop_job,
        companion_dispatcher=_noop_comp,
        query_encoder=fake_encoder,
        reranker=fake_reranker,
        nli_verifier=fake_nli_verifier,
        copilot_llm=fake_copilot_llm,
        rate_limiter=limiter,
    )
    await _seed_copilot_workspace(fake_repo)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        headers_a = {"X-Forwarded-For": "203.0.113.10"}
        headers_b = {"X-Forwarded-For": "203.0.113.20"}

        # 3 custom ingestions allowed per IP/day; 4th returns 429 with Retry-After.
        for i in range(3):
            r = await ac.post(
                "/api/v1/workspaces",
                json={"title": f"WS {i}", "video_url": "https://www.youtube.com/watch?v=abc123"},
                headers=headers_a,
            )
            assert r.status_code == 202

        blocked_ingest = await ac.post(
            "/api/v1/workspaces",
            json={"title": "WS 4", "video_url": "https://www.youtube.com/watch?v=abc123"},
            headers=headers_a,
        )
        assert blocked_ingest.status_code == 429
        assert int(blocked_ingest.headers["retry-after"]) > 0

        # Distinct IP succeeds independently.
        other_ip = await ac.post(
            "/api/v1/workspaces",
            json={"title": "WS B", "video_url": "https://www.youtube.com/watch?v=abc123"},
            headers=headers_b,
        )
        assert other_ip.status_code == 202

        # Search and timeline remain unlimited even when ingestion quota is exhausted.
        s_res = await ac.post(
            "/api/v1/workspaces/rate-limiter-talk/search",
            json={"query": "token"},
            headers=headers_a,
        )
        assert s_res.status_code == 200
        t_res = await ac.get("/api/v1/workspaces/rate-limiter-talk/timeline", headers=headers_a)
        assert t_res.status_code == 200

        # Missing workspace on /ask does NOT consume Copilot quota.
        nf = await ac.post(
            "/api/v1/workspaces/no-such-ws/ask",
            json={"question": "test"},
            headers=headers_a,
        )
        assert nf.status_code == 404

        # 20 Copilot asks allowed per IP/day; 21st returns 429.
        for _ in range(20):
            ask_ok = await ac.post(
                "/api/v1/workspaces/rate-limiter-talk/ask",
                json={"question": "Redis token bucket", "include_deep_dive": False},
                headers=headers_a,
            )
            assert ask_ok.status_code == 200

        ask_blocked = await ac.post(
            "/api/v1/workspaces/rate-limiter-talk/ask",
            json={"question": "Redis token bucket", "include_deep_dive": False},
            headers=headers_a,
        )
        assert ask_blocked.status_code == 429

        # Advancing clock past 24h resets the sliding window.
        now[0] += 86401.0
        ask_reset = await ac.post(
            "/api/v1/workspaces/rate-limiter-talk/ask",
            json={"question": "Redis token bucket", "include_deep_dive": False},
            headers=headers_a,
        )
        assert ask_reset.status_code == 200
