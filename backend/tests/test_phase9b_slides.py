"""Tests for Step 9B: zero-GPU auto-generated slide deck synthesis and API endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from uuid import UUID

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.config import Settings
from backend.main import create_app
from backend.pipeline.embedder import format_pgvector
from backend.pipeline.slide_generator import GENERATED_SLIDES_URL
from backend.tests.conftest import (
    DeterministicTestEncoder,
    DeterministicTestNliVerifier,
    DeterministicTestReranker,
    FakeWorkspaceRepository,
)


def _unit_vec(seed: int) -> str:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=768).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return format_pgvector([float(x) for x in vec])


async def _seed_video_only_workspace(fake_repo: FakeWorkspaceRepository, slug: str = "raft-demo") -> UUID:
    ws, job_id = await fake_repo.create_workspace_with_job(
        title="Raft Consensus Explained",
        description="Distributed consensus lecture",
        requested_slug=slug,
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=YbZ3zDzDnrw",
        companions=[],
        is_public_demo=True,
    )
    ws_id: UUID = ws["id"]
    chapters = [
        {
            "chapter_index": 0,
            "title": "Leader Election",
            "summary": "Randomized 150ms to 300ms timeouts break split votes.",
            "start_sec": 0.0,
            "end_sec": 120.0,
            "key_concepts": ["Follower", "Candidate", "RequestVote"],
        },
        {
            "chapter_index": 1,
            "title": "Log Replication",
            "summary": "Leaders replicate entries via AppendEntries with prevLogIndex checks.",
            "start_sec": 120.0,
            "end_sec": 240.0,
            "key_concepts": ["AppendEntries", "commitIndex", "majority quorum"],
        },
    ]
    segments = [
        {
            "segment_index": 0,
            "start_sec": 0.0,
            "end_sec": 40.0,
            "text": "Every Raft server starts as a Follower and waits for leader heartbeats every 50ms.",
            "chapter_index": 0,
            "embedding_literal": _unit_vec(1),
        },
        {
            "segment_index": 1,
            "start_sec": 40.0,
            "end_sec": 80.0,
            "text": "When electionTimeout fires between 150ms and 300ms, the server increments currentTerm and calls RequestVote.",
            "chapter_index": 0,
            "embedding_literal": _unit_vec(2),
        },
        {
            "segment_index": 2,
            "start_sec": 80.0,
            "end_sec": 120.0,
            "text": "A candidate wins a leader election once it collects votes from a majority quorum of N=5 nodes.",
            "chapter_index": 0,
            "embedding_literal": _unit_vec(3),
        },
        {
            "segment_index": 3,
            "start_sec": 120.0,
            "end_sec": 160.0,
            "text": "Client commands always enter through the Leader, which appends entries locally first.",
            "chapter_index": 1,
            "embedding_literal": _unit_vec(4),
        },
        {
            "segment_index": 4,
            "start_sec": 160.0,
            "end_sec": 200.0,
            "text": "AppendEntries carries prevLogIndex and prevLogTerm to guarantee the log matching property.",
            "chapter_index": 1,
            "embedding_literal": _unit_vec(5),
        },
        {
            "segment_index": 5,
            "start_sec": 200.0,
            "end_sec": 240.0,
            "text": "The leader advances commitIndex only after a majority replicates the entry in its current term.",
            "chapter_index": 1,
            "embedding_literal": _unit_vec(6),
        },
    ]
    await fake_repo.save_chapters_and_segments(
        ws_id,
        duration_sec=240,
        heatmap_color_map={},
        chapters=chapters,
        segments=segments,
    )
    await fake_repo.save_visual_frames(
        ws_id,
        [
            {
                "timestamp_sec": 55.0,
                "frame_url": "https://cdn.example.com/frames/raft_heartbeat.webp",
                "frame_type": "architecture_diagram",
                "caption": "Heartbeat interval 50ms versus randomized 150-300ms election timeout window.",
                "ocr_text": "heartbeat=50ms electionTimeout=150..300ms",
                "detected_symbols": ["electionTimeout"],
                "detected_files": [],
                "text_embedding_literal": _unit_vec(10),
                "visual_embedding_literal": _unit_vec(11),
            },
            {
                "timestamp_sec": 175.0,
                "frame_url": "https://cdn.example.com/frames/raft_quorum.webp",
                "frame_type": "equation",
                "caption": "Quorum intersection guarantees any two majorities share at least one node.",
                "ocr_text": "|Q1| + |Q2| > N  (N=5, f=2)",
                "detected_symbols": ["Q1", "Q2"],
                "detected_files": [],
                "text_embedding_literal": _unit_vec(12),
                "visual_embedding_literal": _unit_vec(13),
            },
            {
                "timestamp_sec": 10.0,
                "frame_url": "https://cdn.example.com/frames/speaker.webp",
                "frame_type": "speaker",
                "caption": "Speaker introducing Raft.",
                "ocr_text": "",
                "detected_symbols": [],
                "detected_files": [],
                "text_embedding_literal": _unit_vec(14),
                "visual_embedding_literal": None,
            },
        ],
    )
    await fake_repo.finalize_job_ready(
        job_id,
        ws_id,
        video_segments_count=len(segments),
        visual_frames_count=3,
        peak_worker_count=2,
        wall_clock_ms=1200,
        cumulative_compute_ms=1800,
        estimated_cost_usd=0.01,
        completed_at=datetime.now(UTC),
    )
    return ws_id


class JsonSlideLLM:
    """Test LLM double that returns valid structured JSON slide decks."""

    @property
    def is_configured(self) -> bool:
        return True

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        _ = (max_tokens, temperature)
        payload = json.loads(messages[1]["content"])
        count = int(payload["required_slide_count"])
        slides = []
        for idx in range(1, count + 1):
            slides.append(
                {
                    "slide_number": idx,
                    "kicker": f"PART {idx}",
                    "title": f"LLM Slide {idx}: Raft Core",
                    "subtitle": f"Concise synthesized framing for window {idx}.",
                    "layout": "diagram_focus" if idx == 2 else "code_or_math",
                    "bullets": [
                        f"Fact {idx}.1 anchored to 50ms heartbeat and RequestVote.",
                        f"Fact {idx}.2 covering majority quorum on N=5.",
                        f"Fact {idx}.3 preventing split-brain across terms.",
                    ],
                    "callout_kind": "metric",
                    "callout_label": "Key Timing",
                    "callout_text": "heartbeat=50ms · election=150-300ms",
                    "key_takeaway": f"Takeaway {idx}: term clocks enforce single-leader safety.",
                    "speaker_notes": f"Walk through slide {idx}. Highlight the quorum intersection.",
                }
            )
        yield json.dumps({"slides": slides})


async def test_generate_slides_deterministic_follow_along_and_delete(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
) -> None:
    await _seed_video_only_workspace(fake_repo)

    # Before generation: video_only
    tl_before = await client.get("/api/v1/workspaces/raft-demo/timeline")
    assert tl_before.status_code == 200
    assert tl_before.json()["operating_mode"] == "video_only"

    # Generate slides (DeterministicTestCopilotLLM emits non-JSON -> clean deterministic fallback)
    gen_resp = await client.post("/api/v1/workspaces/raft-demo/slides/generate", json={})
    assert gen_resp.status_code == 200
    gen_data = gen_resp.json()
    assert gen_data["slide_count"] == 6
    assert gen_data["already_existed"] is False
    assert gen_data["synthesis_mode"] == "deterministic"
    comp = gen_data["companion"]
    assert comp["source_type"] == "pdf"
    assert comp["source_url"] == GENERATED_SLIDES_URL
    assert comp["metadata"]["origin"] == "ai_generated"

    # Second call with regenerate=False is cached & idempotent
    cached_resp = await client.post("/api/v1/workspaces/raft-demo/slides/generate", json={})
    assert cached_resp.status_code == 200
    assert cached_resp.json()["already_existed"] is True
    assert cached_resp.json()["synthesis_mode"] == "cached"
    assert cached_resp.json()["companion"]["id"] == comp["id"]

    # Timeline switches to video_pdf with aligned follow-along cues and heatmap entries
    tl_after = await client.get("/api/v1/workspaces/raft-demo/timeline")
    assert tl_after.status_code == 200
    tl_json = tl_after.json()
    assert tl_json["operating_mode"] == "video_pdf"
    assert len(tl_json["follow_along"]) == 6
    assert any(k.startswith("pdf:page:") for k in tl_json["heatmap_color_map"])

    # Companion item returns structured slide metadata + matched diagram URL (never speaker frame)
    item_resp = await client.get(
        f"/api/v1/workspaces/raft-demo/companions/{comp['id']}/item?locator=page:2"
    )
    assert item_resp.status_code == 200
    item_json = item_resp.json()
    assert item_json["page_number"] == 2
    chunk_meta = item_json["chunks"][0]["metadata"]
    assert chunk_meta["origin"] == "ai_generated"
    assert chunk_meta["total_slides"] == 6
    assert len(chunk_meta["bullets"]) >= 1
    assert item_json["preview_image_url"] == "https://cdn.example.com/frames/raft_heartbeat.webp"

    # Search in pdf scope finds the generated slides with [pdf:pN] citations
    search_resp = await client.post(
        "/api/v1/workspaces/raft-demo/search",
        json={"query": "electionTimeout 150ms RequestVote", "scope": "pdf", "mode": "hybrid_rrf"},
    )
    assert search_resp.status_code == 200
    hits = search_resp.json()["results"]
    assert len(hits) >= 1
    assert hits[0]["modality"] == "pdf"
    assert hits[0]["citation_label"].startswith("[pdf:p")

    # Regenerate replaces old deck without duplicating companion sources
    regen_resp = await client.post(
        "/api/v1/workspaces/raft-demo/slides/generate",
        json={"regenerate": True},
    )
    assert regen_resp.status_code == 200
    new_comp = regen_resp.json()["companion"]
    assert new_comp["id"] != comp["id"]
    ws_detail = (await client.get("/api/v1/workspaces/raft-demo")).json()
    assert len(ws_detail["companions"]) == 1

    # Deleting generated slides restores video_only cleanly
    del_resp = await client.delete("/api/v1/workspaces/raft-demo/slides/generated")
    assert del_resp.status_code == 204
    tl_restored = (await client.get("/api/v1/workspaces/raft-demo/timeline")).json()
    assert tl_restored["operating_mode"] == "video_only"
    assert tl_restored["follow_along"] == []


async def test_generate_slides_with_groq_json_llm_and_conflict_when_not_ready(
    configured_settings: Settings,
    fake_repo: FakeWorkspaceRepository,
    fake_encoder: DeterministicTestEncoder,
    fake_reranker: DeterministicTestReranker,
    fake_nli_verifier: DeterministicTestNliVerifier,
) -> None:
    await _seed_video_only_workspace(fake_repo, slug="raft-llm")
    await fake_repo.create_workspace_with_job(
        title="Still Indexing",
        description=None,
        requested_slug="pending-ws",
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=12345678901",
        companions=[],
        is_public_demo=True,
    )

    async def _noop_job(_w: UUID, _j: UUID) -> None:
        return None

    async def _noop_comp(_w: UUID, _j: UUID, _s: UUID) -> None:
        return None

    app = create_app(
        configured_settings,
        repository=fake_repo,  # type: ignore[arg-type]
        job_dispatcher=_noop_job,
        companion_dispatcher=_noop_comp,
        query_encoder=fake_encoder,
        reranker=fake_reranker,
        nli_verifier=fake_nli_verifier,
        copilot_llm=JsonSlideLLM(),
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac:
        # Conflict while workspace is still QUEUED
        conflict_resp = await ac.post("/api/v1/workspaces/pending-ws/slides/generate", json={})
        assert conflict_resp.status_code == 409

        # Structured LLM synthesis succeeds
        ok_resp = await ac.post("/api/v1/workspaces/raft-llm/slides/generate", json={})
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["synthesis_mode"] == "groq_llm"
        assert body["slide_count"] == 6

        comp_id = body["companion"]["id"]
        item = (
            await ac.get(f"/api/v1/workspaces/raft-llm/companions/{comp_id}/item?locator=page:2")
        ).json()
        meta = item["chunks"][0]["metadata"]
        assert meta["kicker"] == "PART 2"
        assert meta["layout"] == "diagram_focus"
        assert meta["callout_kind"] == "metric"
        assert meta["callout_text"] == "heartbeat=50ms · election=150-300ms"
        assert "Takeaway 2" in meta["key_takeaway"]
        assert "Walk through slide 2" in meta["speaker_notes"]
