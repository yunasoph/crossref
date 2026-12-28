"""Phase 5 tests: weighted RRF fusion, LRU query cache, modality scopes, and X-Ray API."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import numpy as np
import pytest
from httpx import AsyncClient

from backend.pipeline.embedder import BGE_EMBEDDING_DIM, format_pgvector
from backend.retrieval.encoders import OnnxQueryEncoderService, run_with_hf_401_fallback
from backend.retrieval.hybrid import compute_weighted_rrf, extract_query_terms
from backend.tests.conftest import (
    DeterministicTestEncoder,
    FakeWorkspaceRepository,
)


def _unit_vec(seed: int, dim: int = BGE_EMBEDDING_DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def test_weighted_rrf_math_and_ranking() -> None:
    id_dense_only = uuid4()
    id_fused = uuid4()
    id_visual = uuid4()

    fused = compute_weighted_rrf(
        dense_hits=[
            ("video", id_dense_only, 0.92, {"text": "dense top"}),
            ("video", id_fused, 0.80, {"text": "both dense and lexical"}),
        ],
        lexical_hits=[
            ("video", id_fused, 1.50, {"text": "exact match"}),
        ],
        visual_hits=[
            ("visual", id_visual, 0.88, {"caption": "diagram"}),
        ],
        k=60,
        w_dense=1.0,
        w_lexical=0.9,
        w_siglip=1.1,
    )

    assert fused[0].item_id == id_fused
    expected_fused = (1.0 / 62.0) + (0.9 / 61.0)
    assert fused[0].rrf_score == pytest.approx(expected_fused, abs=1e-6)
    assert fused[0].dense_rank == 2
    assert fused[0].lexical_rank == 1
    assert fused[0].rrf_rank == 1

    # SigLIP (1.1 / 61) beats dense-only rank 1 (1.0 / 61).
    assert fused[1].item_id == id_visual
    assert fused[1].rrf_score == pytest.approx(1.1 / 61.0, abs=1e-6)
    assert fused[2].item_id == id_dense_only
    assert fused[2].rrf_score == pytest.approx(1.0 / 61.0, abs=1e-6)


def test_query_encoder_lru_cache_hits_and_evicts(monkeypatch: pytest.MonkeyPatch) -> None:
    service = OnnxQueryEncoderService(cache_maxsize=2)
    calls = {"bge": 0, "siglip": 0}

    def _fake_bge(_q: str) -> list[float]:
        calls["bge"] += 1
        return _unit_vec(calls["bge"])

    def _fake_siglip(_q: str) -> list[float]:
        calls["siglip"] += 1
        return _unit_vec(100 + calls["siglip"])

    monkeypatch.setattr(service, "_encode_bge", _fake_bge)
    monkeypatch.setattr(service, "_encode_siglip", _fake_siglip)

    r1 = service.encode("Token Bucket", need_bge=True, need_siglip=True)
    assert r1.cache_hit is False
    assert calls == {"bge": 1, "siglip": 1}

    # Same normalized query should hit LRU cache with zero encoder calls.
    r2 = service.encode("  token   bucket ", need_bge=True, need_siglip=True)
    assert r2.cache_hit is True
    assert r2.bge_vector == r1.bge_vector
    assert r2.siglip_vector == r1.siglip_vector
    assert calls == {"bge": 1, "siglip": 1}

    # Fill cache to capacity (2) and trigger eviction of "token bucket" (LRU).
    service.encode("Circuit Breaker", need_bge=True, need_siglip=False)
    service.encode("Backoff Jitter", need_bge=True, need_siglip=False)
    assert calls["bge"] == 3

    # Touching "token bucket" now should miss because it was evicted.
    r3 = service.encode("token bucket", need_bge=True, need_siglip=False)
    assert r3.cache_hit is False
    assert calls["bge"] == 4


def test_extract_query_terms_filters_stopwords() -> None:
    terms = extract_query_terms("How does the RateLimiter acquire_token handle 429 retries?")
    assert "RateLimiter" in terms
    assert "acquire_token" in terms
    assert "429" in terms
    assert "the" not in [t.lower() for t in terms]


async def test_multimodal_search_modes_scopes_and_xray(
    client: AsyncClient,
    fake_repo: FakeWorkspaceRepository,
    fake_encoder: DeterministicTestEncoder,
) -> None:
    # Seed distinct vectors for each modality so mode switching produces observable rank deltas.
    v_spoken = _unit_vec(1)
    v_diagram = _unit_vec(2)
    v_pdf = _unit_vec(3)
    v_code = _unit_vec(4)
    # Point fake encoder close to spoken segment for dense, and straight at diagram for SigLIP.
    fake_encoder.bge_vec = v_spoken
    fake_encoder.siglip_vec = v_diagram

    ws, _job_id = await fake_repo.create_workspace_with_job(
        title="Distributed Rate Limiter",
        description=None,
        requested_slug="dist-limiter",
        video_source_type="youtube",
        video_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        companions=[],
    )
    ws_id = ws["id"]

    seg_id = uuid4()
    fake_repo._segments[ws_id] = [
        {
            "id": seg_id,
            "segment_index": 0,
            "chapter_id": None,
            "start_sec": 45.0,
            "end_sec": 80.0,
            "text": "When traffic spikes we smooth bursts using a token bucket algorithm.",
            "embedding_literal": format_pgvector(v_spoken),
        }
    ]

    await fake_repo.save_visual_frames(
        ws_id,
        [
            {
                "timestamp_sec": 120.0,
                "frame_url": "https://storage.test/frame_arch.webp",
                "frame_type": "architecture_diagram",
                "caption": "Redis cluster architecture diagram showing API Gateway fan-out.",
                "ocr_text": "Client -> API Gateway -> Redis Token Bucket",
                "detected_symbols": ["RedisLimiter"],
                "detected_files": ["gateway.yaml"],
                "text_embedding_literal": format_pgvector(v_pdf),
                "visual_embedding_literal": format_pgvector(v_diagram),
            },
            {
                "timestamp_sec": 180.0,
                "frame_url": "https://storage.test/frame_speaker.webp",
                "frame_type": "speaker",
                "caption": "Presenter talking.",
                "ocr_text": "",
                "detected_symbols": [],
                "detected_files": [],
                "text_embedding_literal": format_pgvector(v_spoken),
                "visual_embedding_literal": None,
            },
        ],
    )

    pdf_source_id = uuid4()
    gh_source_id = uuid4()
    now = datetime.now(UTC)
    ws["companions"].extend(
        [
            {
                "id": pdf_source_id,
                "source_type": "pdf",
                "title": "Slides.pdf",
                "source_url": "https://storage.test/slides.pdf",
                "metadata": {},
                "status": "READY",
                "created_at": now,
            },
            {
                "id": gh_source_id,
                "source_type": "github",
                "title": "limiter-repo",
                "source_url": "https://github.com/example/limiter",
                "metadata": {},
                "status": "READY",
                "created_at": now,
            },
        ]
    )

    pdf_chunks = await fake_repo.save_companion_chunks(
        ws_id,
        pdf_source_id,
        [
            {
                "source_type": "pdf",
                "locator": "page:6",
                "title_or_symbol": "Refill Rate Equation",
                "chunk_type": "slide",
                "start_pos": 6,
                "end_pos": 6,
                "content": "Token refill equation R = C / T defines burst capacity.",
                "preview_image_url": "https://storage.test/page_006.webp",
                "metadata": {"page_number": 6},
                "embedding_literal": format_pgvector(v_pdf),
            }
        ],
    )
    gh_chunks = await fake_repo.save_companion_chunks(
        ws_id,
        gh_source_id,
        [
            {
                "source_type": "github",
                "locator": "src/limiter.py",
                "title_or_symbol": "RateLimiter.acquire_token",
                "chunk_type": "method",
                "start_pos": 14,
                "end_pos": 28,
                "content": "def acquire_token(self, cost: int = 1) -> bool:\n    return True",
                "preview_image_url": None,
                "metadata": {"language": "python", "symbol_short": "acquire_token"},
                "embedding_literal": format_pgvector(v_code),
            }
        ],
    )

    await fake_repo.save_cross_modal_links(
        ws_id,
        "github",
        [
            {
                "video_segment_id": seg_id,
                "visual_frame_id": None,
                "companion_chunk_id": gh_chunks[0]["id"],
                "source_type": "github",
                "start_sec": 45.0,
                "end_sec": 80.0,
                "score": 0.91,
                "match_type": "symbol_mention",
                "matched_terms": ["acquire_token"],
                "is_primary_follow_along": True,
            }
        ],
        {"github:src/limiter.py": "#3452d6"},
    )

    # 1. vector_only favors spoken segment (bge_vec == v_spoken).
    vec_res = await client.post(
        "/api/v1/workspaces/dist-limiter/search",
        json={"query": "acquire_token", "mode": "vector_only", "scope": "all"},
    )
    assert vec_res.status_code == 200
    vbody = vec_res.json()
    assert vbody["results"][0]["modality"] == "video"
    assert vbody["results"][0]["citation_label"] == "[video:45]"
    assert vbody["results"][0]["linked_companions"][0]["locator"] == "src/limiter.py"

    # 2. lexical_only promotes exact AST symbol acquire_token to rank #1!
    lex_res = await client.post(
        "/api/v1/workspaces/dist-limiter/search",
        json={"query": "acquire_token", "mode": "lexical_only", "scope": "all"},
    )
    assert lex_res.status_code == 200
    lbody = lex_res.json()
    assert lbody["results"][0]["modality"] == "github"
    assert lbody["results"][0]["citation_label"] == "[code:src/limiter.py:14-28]"
    assert lbody["results"][0]["linked_video_sec"] == 45.0
    assert lbody["results"][0]["xray"]["matched_terms"] == ["acquire_token"]

    # 3. visual_only queries SigLIP and excludes speaker frames (visual_embedding IS NULL).
    vis_res = await client.post(
        "/api/v1/workspaces/dist-limiter/search",
        json={"query": "architecture diagram", "mode": "visual_only", "scope": "all"},
    )
    assert vis_res.status_code == 200
    vis_body = vis_res.json()
    assert vis_body["total"] == 1
    assert vis_body["results"][0]["frame_type"] == "architecture_diagram"
    assert vis_body["results"][0]["citation_label"].startswith("[frame:")

    # 4. hybrid_rrf_rerank boosts acquire_token above its dense rank with positive rank_delta.
    hyb_res = await client.post(
        "/api/v1/workspaces/dist-limiter/search",
        json={"query": "acquire_token", "mode": "hybrid_rrf_rerank", "scope": "all"},
    )
    assert hyb_res.status_code == 200
    hbody = hyb_res.json()
    top = hbody["results"][0]
    assert top["modality"] == "github"
    assert top["xray"]["final_rank"] == 1
    assert top["xray"]["dense_rank"] is not None
    assert top["xray"]["rank_delta_from_vector"] > 0
    assert top["xray"]["rerank_score"] is not None
    assert hbody["telemetry"]["rerank_ms"] > 0.0

    # 5. scope=pdf filters strictly to PDF chunks; include_xray=False omits xray object.
    pdf_res = await client.post(
        "/api/v1/workspaces/dist-limiter/search",
        json={
            "query": "equation",
            "mode": "hybrid_rrf",
            "scope": "pdf",
            "include_xray": False,
        },
    )
    assert pdf_res.status_code == 200
    pbody = pdf_res.json()
    assert pbody["total"] == 1
    assert pbody["results"][0]["id"] == str(pdf_chunks[0]["id"])
    assert pbody["results"][0]["citation_label"] == "[pdf:p6]"
    assert pbody["results"][0]["xray"] is None

    # Unknown workspace returns 404.
    missing = await client.post(
        "/api/v1/workspaces/no-such-ws/search",
        json={"query": "token"},
    )
    assert missing.status_code == 404


def test_hf_401_fallback_strips_invalid_token_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    monkeypatch.setenv("HF_TOKEN", "hf_stale_invalid_token")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_stale_invalid_token")
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    attempts: list[str | bool | None] = []

    def _flaky_loader(token: str | bool | None) -> str:
        attempts.append(token)
        if len(attempts) == 1:
            raise RuntimeError("401 Client Error: Unauthorized for url: https://huggingface.co/...")
        return "loaded-anonymously"

    result = run_with_hf_401_fallback(_flaky_loader, "hf_stale_invalid_token")
    assert result == "loaded-anonymously"
    assert attempts == ["hf_stale_invalid_token", False]
    assert "HF_TOKEN" not in os.environ
    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ
    assert os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1"
