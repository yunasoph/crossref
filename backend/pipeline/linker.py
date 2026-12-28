"""Cross-modal alignment linker with 1-neighbor majority temporal smoothing."""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

import numpy as np

from backend.pipeline.chapters import CHAPTER_PALETTE

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{3,}")
_STOP_HEADING_WORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "page", "slide", "section", "part", "chapter",
        "overview", "introduction", "summary", "conclusion", "notes", "about", "how", "why",
    }
)


def parse_pgvector_literal(raw: str | Sequence[float]) -> np.ndarray:
    """Parse a PostgreSQL vector literal string or float list into a unit numpy vector."""
    if isinstance(raw, str):
        arr = np.asarray(json.loads(raw), dtype=np.float32)
    else:
        arr = np.asarray(raw, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _extract_symbol_tokens(title_or_symbol: str | None) -> list[str]:
    if not title_or_symbol:
        return []
    tokens = [title_or_symbol.strip()]
    if "." in title_or_symbol:
        short = title_or_symbol.rsplit(".", 1)[-1].strip()
        if len(short) >= 3:
            tokens.append(short)
    return [t for t in dict.fromkeys(tokens) if len(t) >= 3]


def _extract_heading_terms(title_or_symbol: str | None) -> list[str]:
    if not title_or_symbol:
        return []
    return [
        tok.lower()
        for tok in _WORD_RE.findall(title_or_symbol)
        if tok.lower() not in _STOP_HEADING_WORDS
    ]


def _contains_identifier(haystack_lower: str, term: str) -> bool:
    escaped = re.escape(term.lower())
    pattern = rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_])"
    return re.search(pattern, haystack_lower) is not None


def _smooth_winners_majority(
    primary_indices: list[int | None],
    score_matrix: np.ndarray,
    *,
    override_margin: float = 0.20,
) -> list[int | None]:
    """Apply 1-neighbor majority smoothing to eliminate single-segment follow-along jitter."""
    smoothed = list(primary_indices)
    n = len(smoothed)
    for t in range(1, n - 1):
        prev_idx = smoothed[t - 1]
        next_idx = smoothed[t + 1]
        cur_idx = smoothed[t]
        if prev_idx is None or prev_idx != next_idx or cur_idx == prev_idx:
            continue
        prev_score = float(score_matrix[t, prev_idx])
        cur_score = float(score_matrix[t, cur_idx]) if cur_idx is not None else 0.0
        if (cur_score - prev_score) <= override_margin:
            smoothed[t] = prev_idx
    return smoothed


def align_modality(
    *,
    source_type: str,
    video_segments: Sequence[Mapping[str, Any]],
    visual_frames: Sequence[Mapping[str, Any]],
    companion_chunks: Sequence[Mapping[str, Any]],
    min_primary_score: float = 0.25,
    min_secondary_score: float = 0.42,
    max_secondary_links: int = 2,
    frame_window_pad_sec: float = 4.0,
) -> list[dict[str, Any]]:
    """Align video segments + visual frames against companion chunks of one modality."""
    if not video_segments or not companion_chunks:
        return []

    ordered_segs = sorted(video_segments, key=lambda s: float(s["start_sec"]))
    ordered_chunks = list(companion_chunks)

    seg_matrix = np.vstack([parse_pgvector_literal(s["embedding"]) for s in ordered_segs])
    comp_matrix = np.vstack([parse_pgvector_literal(c["embedding"]) for c in ordered_chunks])

    # Shape: (num_segments, num_chunks)
    base_sims = seg_matrix @ comp_matrix.T

    non_speaker_frames: list[tuple[Mapping[str, Any], np.ndarray]] = []
    for frame in visual_frames:
        if frame.get("frame_type") == "speaker":
            continue
        emb = frame.get("text_embedding")
        if emb is None:
            continue
        non_speaker_frames.append((frame, parse_pgvector_literal(emb)))

    num_segs = len(ordered_segs)
    num_chunks = len(ordered_chunks)
    score_matrix = np.zeros((num_segs, num_chunks), dtype=np.float32)
    meta_matrix: list[list[tuple[str, list[str], UUID | None]]] = [
        [("semantic", [], None) for _ in range(num_chunks)] for _ in range(num_segs)
    ]

    for s_idx, seg in enumerate(ordered_segs):
        s_start = float(seg["start_sec"])
        s_end = float(seg["end_sec"])
        seg_text_low = str(seg.get("text") or "").lower()

        active_frames: list[tuple[Mapping[str, Any], np.ndarray]] = [
            pair
            for pair in non_speaker_frames
            if (s_start - frame_window_pad_sec)
            <= float(pair[0]["timestamp_sec"])
            <= (s_end + frame_window_pad_sec)
        ]
        active_ocr_low = " ".join(
            str(pair[0].get("ocr_text") or "") for pair in active_frames
        ).lower()
        active_symbols_low = {
            str(sym).lower()
            for pair in active_frames
            for sym in (pair[0].get("detected_symbols") or [])
        }
        active_files_low = {
            str(fname).lower()
            for pair in active_frames
            for fname in (pair[0].get("detected_files") or [])
        }
        best_frame_id: UUID | None = active_frames[0][0]["id"] if active_frames else None

        frame_sims_per_chunk: np.ndarray | None = None
        if active_frames:
            f_mat = np.vstack([pair[1] for pair in active_frames])
            f_sim_mat = f_mat @ comp_matrix.T  # (num_active_frames, num_chunks)
            frame_sims_per_chunk = f_sim_mat.max(axis=0)
            best_frame_indices = f_sim_mat.argmax(axis=0)
        else:
            best_frame_indices = np.zeros(num_chunks, dtype=np.int64)

        for c_idx, chunk in enumerate(ordered_chunks):
            semantic_score = float(base_sims[s_idx, c_idx])
            if frame_sims_per_chunk is not None:
                semantic_score = max(semantic_score, 0.70 * semantic_score + 0.30 * float(
                    frame_sims_per_chunk[c_idx]
                ))

            locator = str(chunk.get("locator") or "")
            title_or_symbol = chunk.get("title_or_symbol")
            title_str = str(title_or_symbol) if title_or_symbol else None
            basename = posixpath.basename(locator).lower()

            signals: list[str] = []
            matched_terms: list[str] = []
            boost = 0.0

            # Symbol / filename mention in spoken transcript.
            sym_tokens = _extract_symbol_tokens(title_str)
            if source_type == "github":
                for tok in sym_tokens:
                    if _contains_identifier(seg_text_low, tok):
                        boost += 0.24
                        signals.append("symbol_mention")
                        matched_terms.append(tok)
                        break
                else:
                    if basename and len(basename) >= 5 and basename in seg_text_low:
                        boost += 0.20
                        signals.append("symbol_mention")
                        matched_terms.append(basename)

            # Visual OCR / detected symbol / detected file match.
            ocr_hit = False
            if source_type == "github" and active_frames:
                for tok in sym_tokens:
                    tok_low = tok.lower()
                    if tok_low in active_symbols_low or _contains_identifier(active_ocr_low, tok):
                        ocr_hit = True
                        matched_terms.append(tok)
                        break
                if not ocr_hit and basename:
                    if any(basename in f for f in active_files_low) or basename in active_ocr_low:
                        ocr_hit = True
                        matched_terms.append(basename)
            if ocr_hit:
                boost += 0.28
                signals.append("visual_ocr")

            # PDF or Markdown heading token match.
            if source_type == "pdf" or chunk.get("chunk_type") == "doc_section":
                h_terms = _extract_heading_terms(title_str)
                if h_terms:
                    hits = [
                        t
                        for t in h_terms
                        if _contains_identifier(seg_text_low, t)
                        or (active_ocr_low and _contains_identifier(active_ocr_low, t))
                    ]
                    if hits and (len(hits) >= 2 or len(hits) / len(h_terms) >= 0.5):
                        boost += 0.20
                        signals.append("heading_match")
                        matched_terms.extend(hits[:3])

            total_score = max(0.0, min(1.0, semantic_score + boost))
            score_matrix[s_idx, c_idx] = total_score

            unique_signals = list(dict.fromkeys(signals))
            if len(unique_signals) > 1:
                match_type = "hybrid"
            elif len(unique_signals) == 1:
                match_type = unique_signals[0]
            else:
                match_type = "semantic"

            chosen_frame_id = (
                active_frames[int(best_frame_indices[c_idx])][0]["id"]
                if active_frames
                else best_frame_id
            )
            meta_matrix[s_idx][c_idx] = (
                match_type,
                list(dict.fromkeys(matched_terms))[:8],
                chosen_frame_id,
            )

    raw_winners: list[int | None] = []
    for s_idx in range(num_segs):
        best_c = int(np.argmax(score_matrix[s_idx]))
        if float(score_matrix[s_idx, best_c]) >= min_primary_score:
            raw_winners.append(best_c)
        else:
            raw_winners.append(None)

    smoothed_winners = _smooth_winners_majority(raw_winners, score_matrix)

    links: list[dict[str, Any]] = []
    for s_idx, seg in enumerate(ordered_segs):
        primary_c = smoothed_winners[s_idx]
        if primary_c is not None:
            match_type, terms, frame_id = meta_matrix[s_idx][primary_c]
            links.append(
                {
                    "video_segment_id": seg["id"],
                    "visual_frame_id": frame_id,
                    "companion_chunk_id": ordered_chunks[primary_c]["id"],
                    "source_type": source_type,
                    "start_sec": float(seg["start_sec"]),
                    "end_sec": float(seg["end_sec"]),
                    "score": round(float(score_matrix[s_idx, primary_c]), 4),
                    "match_type": match_type,
                    "matched_terms": terms,
                    "is_primary_follow_along": True,
                }
            )

        # Secondary high-confidence links for cross-modal search / citations.
        ranked = np.argsort(-score_matrix[s_idx])
        added_secondary = 0
        for cand_c in ranked:
            c_idx = int(cand_c)
            if c_idx == primary_c:
                continue
            cand_score = float(score_matrix[s_idx, c_idx])
            if cand_score < min_secondary_score:
                break
            match_type, terms, frame_id = meta_matrix[s_idx][c_idx]
            links.append(
                {
                    "video_segment_id": seg["id"],
                    "visual_frame_id": frame_id,
                    "companion_chunk_id": ordered_chunks[c_idx]["id"],
                    "source_type": source_type,
                    "start_sec": float(seg["start_sec"]),
                    "end_sec": float(seg["end_sec"]),
                    "score": round(cand_score, 4),
                    "match_type": match_type,
                    "matched_terms": terms,
                    "is_primary_follow_along": False,
                }
            )
            added_secondary += 1
            if added_secondary >= max_secondary_links:
                break

    return links


def build_companion_heatmap_colors(
    source_type: str,
    links: Sequence[Mapping[str, Any]],
    chunk_by_id: Mapping[UUID, Mapping[str, Any]],
) -> dict[str, str]:
    """Assign deterministic studio hex colors per linked PDF page or GitHub file."""
    locators: list[str] = []
    seen: set[str] = set()
    for link in links:
        if not link.get("is_primary_follow_along"):
            continue
        chunk = chunk_by_id.get(link["companion_chunk_id"])
        if chunk is None:
            continue
        loc = str(chunk["locator"])
        if loc not in seen:
            seen.add(loc)
            locators.append(loc)

    colors: dict[str, str] = {}
    offset = 2 if source_type == "pdf" else 0
    for idx, loc in enumerate(sorted(locators)):
        colors[f"{source_type}:{loc}"] = CHAPTER_PALETTE[(idx + offset) % len(CHAPTER_PALETTE)]
    return colors
