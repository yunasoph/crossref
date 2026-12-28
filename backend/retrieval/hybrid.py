"""Parallel Neon multi-modal hybrid search, weighted RRF (k=60), reranking, and X-Ray."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from backend.config import Settings
from backend.pipeline.embedder import format_pgvector
from backend.retrieval.encoders import QueryEncoderProtocol
from backend.retrieval.reranker import RerankerProtocol
from backend.storage.s3 import S3ObjectStorage

RetrievalMode = Literal[
    "vector_only",
    "lexical_only",
    "visual_only",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
]
SearchScope = Literal["all", "video", "visual", "pdf", "github"]
Modality = Literal["video", "visual", "pdf", "github"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_STOP_QUERY_WORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "what", "when", "where", "which",
        "how", "why", "does", "did", "are", "was", "were", "have", "has", "about",
        "this", "that", "there", "here", "show", "find",
    }
)


def extract_query_terms(query: str) -> list[str]:
    """Extract normalized alphanumeric/identifier search terms for X-Ray term matching."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(query):
        low = raw.lower()
        if low in _STOP_QUERY_WORDS or low in seen:
            continue
        seen.add(low)
        terms.append(raw)
    return terms[:12]


def find_matched_terms(query_terms: Sequence[str], *texts: str | None) -> list[str]:
    """Return query terms that appear inside candidate title/locator/snippet text."""
    haystack = " ".join(t for t in texts if t).lower()
    if not haystack:
        return []
    matched: list[str] = []
    for term in query_terms:
        if term.lower() in haystack:
            matched.append(term)
    return matched


@dataclass
class FusedCandidate:
    key: tuple[Modality, UUID]
    item_id: UUID
    modality: Modality
    raw: dict[str, Any]
    dense_score: float | None = None
    lexical_score: float | None = None
    visual_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    visual_rank: int | None = None
    rrf_score: float = 0.0
    rrf_rank: int | None = None
    rerank_score: float | None = None
    final_rank: int = 1
    channels: list[str] = field(default_factory=list)


def compute_weighted_rrf(
    *,
    dense_hits: Sequence[tuple[Modality, UUID, float, dict[str, Any]]],
    lexical_hits: Sequence[tuple[Modality, UUID, float, dict[str, Any]]],
    visual_hits: Sequence[tuple[Modality, UUID, float, dict[str, Any]]],
    k: int = 60,
    w_dense: float = 1.0,
    w_lexical: float = 0.9,
    w_siglip: float = 1.1,
) -> list[FusedCandidate]:
    """Fuse ranked dense, lexical, and SigLIP visual lists via weighted RRF."""
    pool: dict[tuple[Modality, UUID], FusedCandidate] = {}

    def _get_or_create(
        modality: Modality,
        item_id: UUID,
        raw: dict[str, Any],
    ) -> FusedCandidate:
        key = (modality, item_id)
        existing = pool.get(key)
        if existing is None:
            existing = FusedCandidate(
                key=key,
                item_id=item_id,
                modality=modality,
                raw=dict(raw),
            )
            pool[key] = existing
        return existing

    dense_sorted = sorted(dense_hits, key=lambda x: x[2], reverse=True)
    for rank, (mod, item_id, score, raw) in enumerate(dense_sorted, start=1):
        cand = _get_or_create(mod, item_id, raw)
        if cand.dense_rank is None:
            cand.dense_rank = rank
            cand.dense_score = float(score)
            cand.rrf_score += w_dense / float(k + rank)
            cand.channels.append("dense")

    lex_sorted = sorted(lexical_hits, key=lambda x: x[2], reverse=True)
    for rank, (mod, item_id, score, raw) in enumerate(lex_sorted, start=1):
        cand = _get_or_create(mod, item_id, raw)
        if cand.lexical_rank is None:
            cand.lexical_rank = rank
            cand.lexical_score = float(score)
            cand.rrf_score += w_lexical / float(k + rank)
            cand.channels.append("lexical")

    vis_sorted = sorted(visual_hits, key=lambda x: x[2], reverse=True)
    for rank, (mod, item_id, score, raw) in enumerate(vis_sorted, start=1):
        cand = _get_or_create(mod, item_id, raw)
        if cand.visual_rank is None:
            cand.visual_rank = rank
            cand.visual_score = float(score)
            cand.rrf_score += w_siglip / float(k + rank)
            cand.channels.append("visual")

    fused = sorted(
        pool.values(),
        key=lambda c: (
            -c.rrf_score,
            -(c.dense_score or 0.0),
            -(c.lexical_score or 0.0),
            -(c.visual_score or 0.0),
        ),
    )
    for rank, cand in enumerate(fused, start=1):
        cand.rrf_rank = rank
    return fused


def _format_citation_label(cand: FusedCandidate) -> str:
    raw = cand.raw
    if cand.modality == "video":
        return f"[video:{int(round(float(raw['start_sec'])))}]"
    if cand.modality == "visual":
        return f"[frame:{str(cand.item_id)[:8]}]"
    if cand.modality == "pdf":
        page = int(raw.get("start_pos") or 1)
        return f"[pdf:p{page}]"
    locator = str(raw.get("locator") or "file")
    start_line = int(raw.get("start_pos") or 1)
    end_line = int(raw.get("end_pos") or start_line)
    return f"[code:{locator}:{start_line}-{end_line}]"


def _candidate_passage(cand: FusedCandidate) -> str:
    raw = cand.raw
    if cand.modality == "video":
        return str(raw.get("text") or "")[:1000]
    if cand.modality == "visual":
        parts = [str(raw.get("caption") or ""), str(raw.get("ocr_text") or "")]
        return "\n".join(p for p in parts if p)[:1000]
    parts = [
        str(raw.get("locator") or ""),
        str(raw.get("title_or_symbol") or ""),
        str(raw.get("content") or ""),
    ]
    return "\n".join(p for p in parts if p)[:1200]


def _candidate_snippet(cand: FusedCandidate) -> str:
    text = _candidate_passage(cand)
    compact = " ".join(text.split())
    return compact[:280] + "..." if len(compact) > 283 else compact


def _active_modalities(scope: SearchScope) -> set[Modality]:
    if scope == "all":
        return {"video", "visual", "pdf", "github"}
    return {scope}


async def execute_hybrid_search(
    *,
    workspace_id: UUID,
    workspace_slug: str,
    query: str,
    mode: RetrievalMode,
    scope: SearchScope,
    top_k: int,
    include_xray: bool,
    repository: Any,
    settings: Settings,
    storage: S3ObjectStorage,
    encoder: QueryEncoderProtocol,
    reranker: RerankerProtocol,
    per_channel_limit: int = 30,
    include_full_text: bool = False,
) -> dict[str, Any]:
    """Execute parallel Neon multi-modal search with weighted RRF, reranking, and X-Ray."""
    total_t0 = time.perf_counter()
    active = _active_modalities(scope)

    need_bge = mode in {"vector_only", "hybrid_rrf", "hybrid_rrf_rerank"}
    need_lexical = mode in {"lexical_only", "hybrid_rrf", "hybrid_rrf_rerank"}
    need_siglip = mode in {"visual_only", "hybrid_rrf", "hybrid_rrf_rerank"} and "visual" in active

    # 1. Encode query on CPU ONNX (LRU cached).
    encoded = await asyncio.to_thread(
        encoder.encode,
        query,
        need_bge=need_bge,
        need_siglip=need_siglip,
    )
    bge_literal = format_pgvector(encoded.bge_vector) if encoded.bge_vector is not None else None
    siglip_literal = (
        format_pgvector(encoded.siglip_vector) if encoded.siglip_vector is not None else None
    )

    # 2. Launch all active modality queries against Neon in parallel.
    db_t0 = time.perf_counter()
    tasks: list[tuple[str, Modality, Awaitable[list[dict[str, Any]]]]] = []

    if bge_literal is not None:
        if "video" in active:
            tasks.append(
                (
                    "dense",
                    "video",
                    repository.search_video_segments_dense(
                        workspace_id, bge_literal, per_channel_limit
                    ),
                )
            )
        if "visual" in active:
            tasks.append(
                (
                    "dense",
                    "visual",
                    repository.search_visual_frames_dense(
                        workspace_id, bge_literal, per_channel_limit
                    ),
                )
            )
        if "pdf" in active and "github" in active:
            tasks.append(
                (
                    "dense",
                    "pdf",  # resolved per-row from row["source_type"]
                    repository.search_companion_chunks_dense(
                        workspace_id,
                        bge_literal,
                        source_type=None,
                        limit=per_channel_limit,
                    ),
                )
            )
        elif "pdf" in active:
            tasks.append(
                (
                    "dense",
                    "pdf",
                    repository.search_companion_chunks_dense(
                        workspace_id,
                        bge_literal,
                        source_type="pdf",
                        limit=per_channel_limit,
                    ),
                )
            )
        elif "github" in active:
            tasks.append(
                (
                    "dense",
                    "github",
                    repository.search_companion_chunks_dense(
                        workspace_id,
                        bge_literal,
                        source_type="github",
                        limit=per_channel_limit,
                    ),
                )
            )

    if need_lexical:
        if "video" in active:
            tasks.append(
                (
                    "lexical",
                    "video",
                    repository.search_video_segments_lexical(
                        workspace_id, query, per_channel_limit
                    ),
                )
            )
        if "visual" in active:
            tasks.append(
                (
                    "lexical",
                    "visual",
                    repository.search_visual_frames_lexical(
                        workspace_id, query, per_channel_limit
                    ),
                )
            )
        if "pdf" in active and "github" in active:
            tasks.append(
                (
                    "lexical",
                    "pdf",  # resolved per-row from row["source_type"]
                    repository.search_companion_chunks_lexical(
                        workspace_id,
                        query,
                        source_type=None,
                        limit=per_channel_limit,
                    ),
                )
            )
        elif "pdf" in active:
            tasks.append(
                (
                    "lexical",
                    "pdf",
                    repository.search_companion_chunks_lexical(
                        workspace_id,
                        query,
                        source_type="pdf",
                        limit=per_channel_limit,
                    ),
                )
            )
        elif "github" in active:
            tasks.append(
                (
                    "lexical",
                    "github",
                    repository.search_companion_chunks_lexical(
                        workspace_id,
                        query,
                        source_type="github",
                        limit=per_channel_limit,
                    ),
                )
            )

    if siglip_literal is not None:
        tasks.append(
            (
                "visual",
                "visual",
                repository.search_visual_frames_siglip(
                    workspace_id, siglip_literal, per_channel_limit
                ),
            )
        )

    fetched_lists = (
        await asyncio.gather(*(coro for _, _, coro in tasks)) if tasks else []
    )
    db_ms = round((time.perf_counter() - db_t0) * 1000.0, 2)

    dense_hits: list[tuple[Modality, UUID, float, dict[str, Any]]] = []
    lexical_hits: list[tuple[Modality, UUID, float, dict[str, Any]]] = []
    visual_hits: list[tuple[Modality, UUID, float, dict[str, Any]]] = []

    for (channel, default_mod, _), rows in zip(tasks, fetched_lists, strict=True):
        for row in rows:
            st = row.get("source_type")
            mod: Modality = (
                "pdf"
                if st == "pdf"
                else "github"
                if st == "github"
                else default_mod
            )
            entry = (mod, row["id"], float(row.get("score") or 0.0), row)
            if channel == "dense":
                dense_hits.append(entry)
            elif channel == "lexical":
                lexical_hits.append(entry)
            else:
                visual_hits.append(entry)

    # 3. Weighted Reciprocal Rank Fusion (k=60).
    rrf_t0 = time.perf_counter()
    if mode == "vector_only":
        fused = compute_weighted_rrf(
            dense_hits=dense_hits,
            lexical_hits=[],
            visual_hits=[],
            k=settings.rrf_k,
            w_dense=1.0,
            w_lexical=0.0,
            w_siglip=0.0,
        )
        fused.sort(key=lambda c: -(c.dense_score or 0.0))
        for idx, c in enumerate(fused, start=1):
            c.rrf_rank = idx
    elif mode == "lexical_only":
        fused = compute_weighted_rrf(
            dense_hits=[],
            lexical_hits=lexical_hits,
            visual_hits=[],
            k=settings.rrf_k,
            w_dense=0.0,
            w_lexical=1.0,
            w_siglip=0.0,
        )
        fused.sort(key=lambda c: -(c.lexical_score or 0.0))
        for idx, c in enumerate(fused, start=1):
            c.rrf_rank = idx
    elif mode == "visual_only":
        fused = compute_weighted_rrf(
            dense_hits=[],
            lexical_hits=[],
            visual_hits=visual_hits,
            k=settings.rrf_k,
            w_dense=0.0,
            w_lexical=0.0,
            w_siglip=1.0,
        )
        fused.sort(key=lambda c: -(c.visual_score or 0.0))
        for idx, c in enumerate(fused, start=1):
            c.rrf_rank = idx
    else:
        fused = compute_weighted_rrf(
            dense_hits=dense_hits,
            lexical_hits=lexical_hits,
            visual_hits=visual_hits,
            k=settings.rrf_k,
            w_dense=settings.rrf_weight_dense,
            w_lexical=settings.rrf_weight_lexical,
            w_siglip=settings.rrf_weight_siglip,
        )
    rrf_ms = round((time.perf_counter() - rrf_t0) * 1000.0, 2)

    # 4. Cross-Encoder Reranking (top 15) for hybrid_rrf_rerank.
    rerank_ms = 0.0
    if mode == "hybrid_rrf_rerank" and fused:
        rerank_n = min(len(fused), max(1, int(settings.rerank_top_n)))
        head = fused[:rerank_n]
        tail = fused[rerank_n:]
        passages = [_candidate_passage(c) for c in head]
        scores, rerank_ms = await asyncio.to_thread(reranker.score_pairs, query, passages)
        for cand, rscore in zip(head, scores, strict=True):
            cand.rerank_score = float(rscore)
        head.sort(key=lambda c: (-(c.rerank_score or 0.0), -c.rrf_score))
        fused = head + tail

    for rank, cand in enumerate(fused, start=1):
        cand.final_rank = rank

    top_hits = fused[:top_k]

    # 5. Enrich top hits with cross-modal links (one batched query).
    seg_ids = [c.item_id for c in top_hits if c.modality == "video"]
    chunk_ids = [c.item_id for c in top_hits if c.modality in {"pdf", "github"}]
    seg_links_map, chunk_video_sec_map = await repository.fetch_links_for_search_hits(
        workspace_id,
        segment_ids=seg_ids,
        chunk_ids=chunk_ids,
    )

    query_terms = extract_query_terms(query)
    results_out: list[dict[str, Any]] = []
    for cand in top_hits:
        raw = cand.raw
        if mode == "vector_only":
            display_score = float(cand.dense_score or 0.0)
        elif mode == "lexical_only":
            display_score = float(cand.lexical_score or 0.0)
        elif mode == "visual_only":
            display_score = float(cand.visual_score or 0.0)
        elif cand.rerank_score is not None:
            display_score = float(cand.rerank_score)
        else:
            display_score = float(cand.rrf_score)

        frame_url: str | None = None
        if raw.get("frame_url"):
            frame_url = storage.resolve_read_url(str(raw["frame_url"]))
        preview_url: str | None = None
        if raw.get("preview_image_url"):
            preview_url = storage.resolve_read_url(str(raw["preview_image_url"]))

        linked_briefs: list[dict[str, Any]] = []
        if cand.modality == "video":
            for lnk in seg_links_map.get(cand.item_id, [])[:3]:
                linked_briefs.append(
                    {
                        "companion_chunk_id": lnk["companion_chunk_id"],
                        "source_id": lnk["source_id"],
                        "source_type": lnk["source_type"],
                        "locator": lnk["locator"],
                        "title_or_symbol": lnk.get("title_or_symbol"),
                        "start_pos": int(lnk["start_pos"]),
                        "end_pos": int(lnk["end_pos"]),
                        "score": round(float(lnk["score"]), 4),
                        "matched_terms": list(lnk.get("matched_terms") or []),
                    }
                )

        title: str | None
        if cand.modality == "video":
            title = raw.get("chapter_title")
        elif cand.modality == "visual":
            title = raw.get("caption")
        else:
            title = raw.get("title_or_symbol") or raw.get("locator")

        start_sec: float | None = None
        end_sec: float | None = None
        linked_video_sec: float | None = None
        if cand.modality == "video":
            start_sec = float(raw["start_sec"])
            end_sec = float(raw["end_sec"])
            linked_video_sec = start_sec
        elif cand.modality == "visual":
            start_sec = float(raw["timestamp_sec"])
            end_sec = start_sec
            linked_video_sec = start_sec
        else:
            linked_video_sec = chunk_video_sec_map.get(cand.item_id)

        xray: dict[str, Any] | None = None
        if include_xray:
            rank_delta = (
                cand.dense_rank - cand.final_rank
                if cand.dense_rank is not None
                else None
            )
            matched = find_matched_terms(
                query_terms,
                title,
                raw.get("locator"),
                _candidate_passage(cand),
                " ".join(raw.get("detected_symbols") or []),
                " ".join(raw.get("detected_files") or []),
            )
            xray = {
                "dense_rank": cand.dense_rank,
                "lexical_rank": cand.lexical_rank,
                "visual_rank": cand.visual_rank,
                "rrf_rank": cand.rrf_rank,
                "final_rank": cand.final_rank,
                "rank_delta_from_vector": rank_delta,
                "dense_score": round(cand.dense_score, 4) if cand.dense_score is not None else None,
                "lexical_score": (
                    round(cand.lexical_score, 4) if cand.lexical_score is not None else None
                ),
                "visual_score": (
                    round(cand.visual_score, 4) if cand.visual_score is not None else None
                ),
                "rrf_score": round(cand.rrf_score, 6) if cand.rrf_score > 0.0 else None,
                "rerank_score": (
                    round(cand.rerank_score, 4) if cand.rerank_score is not None else None
                ),
                "matched_terms": matched,
            }

        item_dict: dict[str, Any] = {
            "id": cand.item_id,
            "modality": cand.modality,
            "score": round(display_score, 4),
            "citation_label": _format_citation_label(cand),
            "title": str(title) if title else None,
            "snippet": _candidate_snippet(cand),
            "start_sec": start_sec,
            "end_sec": end_sec,
            "linked_video_sec": linked_video_sec,
            "source_id": raw.get("source_id"),
            "locator": raw.get("locator"),
            "start_pos": raw.get("start_pos"),
            "end_pos": raw.get("end_pos"),
            "frame_type": raw.get("frame_type"),
            "frame_url": frame_url,
            "preview_image_url": preview_url,
            "linked_companions": linked_briefs,
            "xray": xray,
        }
        if include_full_text:
            item_dict["full_text"] = _candidate_passage(cand)
        results_out.append(item_dict)

    total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)
    return {
        "workspace_slug": workspace_slug,
        "query": query,
        "mode": mode,
        "scope": scope,
        "total": len(results_out),
        "results": results_out,
        "telemetry": {
            "mode": mode,
            "scope": scope,
            "cache_hit": encoded.cache_hit,
            "encode_bge_ms": encoded.encode_bge_ms,
            "encode_siglip_ms": encoded.encode_siglip_ms,
            "db_parallel_fetch_ms": db_ms,
            "rrf_fusion_ms": rrf_ms,
            "rerank_ms": rerank_ms,
            "total_ms": total_ms,
            "candidate_pool_size": len(fused),
        },
    }


def merge_workspace_search_row_types(row: Mapping[str, Any]) -> Modality:
    st = row.get("source_type")
    if st == "pdf":
        return "pdf"
    if st == "github":
        return "github"
    if "timestamp_sec" in row:
        return "visual"
    return "video"
