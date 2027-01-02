"""Zero-GPU structured slide deck synthesis from indexed video features."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal
from uuid import UUID

import numpy as np

from backend.db.repository import WorkspaceRepository
from backend.pipeline.embedder import format_pgvector
from backend.pipeline.linker import (
    align_modality,
    build_companion_heatmap_colors,
    parse_pgvector_literal,
)
from backend.retrieval.encoders import QueryEncoderProtocol

GENERATED_SLIDES_URL = "generated://video-slides"

SlideLayout = Literal["key_concept", "diagram_focus", "code_or_math", "takeaway"]
CalloutKind = Literal["equation", "code", "metric"]

_VALID_LAYOUTS = frozenset({"key_concept", "diagram_focus", "code_or_math", "takeaway"})
_VALID_CALLOUT_KINDS = frozenset({"equation", "code", "metric"})

_FRAME_PRIORITY: dict[str, int] = {
    "architecture_diagram": 5,
    "equation": 4,
    "code_editor": 3,
    "terminal": 2,
    "slide": 1,
}

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|kb|mb|gb|tb|tb/s|gb/s|ops/s|x|%|hz)\b",
    re.IGNORECASE,
)


def is_generated_slide_source(comp: Mapping[str, Any]) -> bool:
    """Return True if a companion_sources row represents an auto-generated slide deck."""
    if str(comp.get("source_type") or "") != "pdf":
        return False
    source_url = str(comp.get("source_url") or "")
    meta = comp.get("metadata") or {}
    return source_url == GENERATED_SLIDES_URL or meta.get("origin") == "ai_generated"


def _pick_best_frame(
    frames: Sequence[Mapping[str, Any]],
    start_sec: float,
    end_sec: float,
    used_frame_ids: set[UUID],
) -> Mapping[str, Any] | None:
    """Select the highest-value non-speaker frame inside [start_sec - 8, end_sec + 8]."""
    pad = 8.0
    mid = 0.5 * (start_sec + end_sec)
    candidates: list[tuple[int, int, float, Mapping[str, Any]]] = []
    for frame in frames:
        ftype = str(frame.get("frame_type") or "")
        if ftype == "speaker" or not frame.get("frame_url"):
            continue
        ts = float(frame.get("timestamp_sec") or 0.0)
        if not (start_sec - pad <= ts <= end_sec + pad):
            continue
        fid = frame.get("id")
        is_fresh = 1 if (fid is not None and fid not in used_frame_ids) else 0
        priority = _FRAME_PRIORITY.get(ftype, 0)
        dist = abs(ts - mid)
        candidates.append((is_fresh, priority, -dist, frame))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0][3]
    best_id = best.get("id")
    if isinstance(best_id, UUID):
        used_frame_ids.add(best_id)
    return best


def _find_chapter_for_span(
    chapters: Sequence[Mapping[str, Any]],
    start_sec: float,
    end_sec: float,
) -> Mapping[str, Any] | None:
    if not chapters:
        return None
    mid = 0.5 * (start_sec + end_sec)
    for ch in chapters:
        if float(ch.get("start_sec") or 0.0) <= mid <= float(ch.get("end_sec") or 0.0):
            return ch
    return min(
        chapters,
        key=lambda ch: abs(
            0.5 * (float(ch.get("start_sec") or 0.0) + float(ch.get("end_sec") or 0.0)) - mid
        ),
    )


def _build_topic_windows(
    chapters: Sequence[Mapping[str, Any]],
    segments: Sequence[Mapping[str, Any]],
    frames: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Partition the video timeline into 6-10 balanced topic windows (or fewer for short inputs)."""
    ordered_segs = sorted(segments, key=lambda s: float(s.get("start_sec") or 0.0))
    ordered_chapters = sorted(chapters, key=lambda c: float(c.get("start_sec") or 0.0))
    used_frames: set[UUID] = set()
    windows: list[dict[str, Any]] = []

    if ordered_segs:
        n_segs = len(ordered_segs)
        if n_segs < 6:
            target = n_segs
        else:
            target = min(10, max(6, len(ordered_chapters) * 2), n_segs)

        groups: list[list[Mapping[str, Any]]] = []
        base_size = n_segs // target
        remainder = n_segs % target
        cursor = 0
        for idx in range(target):
            size = base_size + (1 if idx < remainder else 0)
            if size <= 0:
                continue
            groups.append(list(ordered_segs[cursor : cursor + size]))
            cursor += size

        for idx, grp in enumerate(groups, start=1):
            start_sec = float(grp[0].get("start_sec") or 0.0)
            end_sec = float(grp[-1].get("end_sec") or start_sec + 1.0)
            ch = _find_chapter_for_span(ordered_chapters, start_sec, end_sec)
            matched_frame = _pick_best_frame(frames, start_sec, end_sec, used_frames)
            windows.append(
                {
                    "window_index": idx,
                    "start_sec": round(start_sec, 2),
                    "end_sec": round(max(end_sec, start_sec + 1.0), 2),
                    "chapter_title": (
                        str(ch.get("title") or f"Section {idx}") if ch else f"Section {idx}"
                    ),
                    "chapter_summary": str(ch.get("summary") or "") if ch else "",
                    "key_concepts": [str(k) for k in (ch.get("key_concepts") or [])] if ch else [],
                    "segments": grp,
                    "matched_frame": matched_frame,
                }
            )
        return windows

    # Chapter-only fallback if a workspace has chapters but no segment rows.
    for idx, ch in enumerate(ordered_chapters[:10], start=1):
        start_sec = float(ch.get("start_sec") or 0.0)
        end_sec = float(ch.get("end_sec") or start_sec + 30.0)
        matched_frame = _pick_best_frame(frames, start_sec, end_sec, used_frames)
        windows.append(
            {
                "window_index": idx,
                "start_sec": round(start_sec, 2),
                "end_sec": round(max(end_sec, start_sec + 1.0), 2),
                "chapter_title": str(ch.get("title") or f"Section {idx}"),
                "chapter_summary": str(ch.get("summary") or ""),
                "key_concepts": [str(k) for k in (ch.get("key_concepts") or [])],
                "segments": [],
                "matched_frame": matched_frame,
            }
        )
    return windows


def _compact_clause(text: str, limit: int = 128) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}…"


def _extract_candidate_sentences(window: Mapping[str, Any]) -> list[str]:
    raw_texts: list[str] = []
    for seg in window.get("segments") or []:
        t = str(seg.get("text") or "").strip()
        if t:
            raw_texts.append(t)
    joined = " ".join(raw_texts)
    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(joined) if len(s.strip()) >= 18]
    if not sentences and window.get("chapter_summary"):
        sentences = [
            s.strip()
            for s in _SENT_SPLIT_RE.split(str(window["chapter_summary"]))
            if len(s.strip()) >= 12
        ]
    return sentences


def _infer_layout(
    frame: Mapping[str, Any] | None,
    callout_kind: str | None,
    window_index: int,
    total_windows: int,
) -> SlideLayout:
    if window_index == total_windows and total_windows >= 4:
        return "takeaway"
    if frame is not None:
        ftype = str(frame.get("frame_type") or "")
        if ftype == "architecture_diagram":
            return "diagram_focus"
        if ftype in {"equation", "code_editor", "terminal"}:
            return "code_or_math"
    if callout_kind in {"equation", "code"}:
        return "code_or_math"
    return "key_concept"


def _synthesize_slides_deterministic(
    workspace_title: str,
    windows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Synthesize clean structured slides deterministically from chapters, transcript, and OCR."""
    total = len(windows)
    chapter_seen: dict[str, int] = {}
    slides: list[dict[str, Any]] = []

    for win in windows:
        idx = int(win["window_index"])
        ch_title = str(win["chapter_title"]).strip() or f"Part {idx}"
        chapter_seen[ch_title] = chapter_seen.get(ch_title, 0) + 1
        part_num = chapter_seen[ch_title]
        frame = win.get("matched_frame")
        concepts = [c.strip() for c in (win.get("key_concepts") or []) if c.strip()]
        sentences = _extract_candidate_sentences(win)

        # Build punchy title & subtitle.
        if part_num == 1:
            title = _compact_clause(ch_title, 62)
        elif frame is not None and frame.get("caption"):
            title = _compact_clause(str(frame["caption"]).split(".")[0], 62)
        elif concepts:
            title = _compact_clause(f"{ch_title}: {concepts[0]}", 62)
        else:
            title = _compact_clause(f"{ch_title} (Part {part_num})", 62)

        subtitle = _compact_clause(
            str(win.get("chapter_summary") or "")
            or (sentences[0] if sentences else f"Key ideas from {workspace_title}."),
            118,
        )

        # Select 3-4 crisp bullets without repeating the subtitle verbatim.
        bullets: list[str] = []
        seen_low: set[str] = set()
        for sent in sentences:
            clause = _compact_clause(sent, 132)
            low = clause.lower()
            if low in seen_low or (bullets and low == subtitle.lower()):
                continue
            seen_low.add(low)
            bullets.append(clause)
            if len(bullets) >= 3:
                break

        if frame is not None and frame.get("caption") and len(bullets) < 4:
            cap = _compact_clause(str(frame["caption"]), 132)
            if cap.lower() not in seen_low:
                bullets.append(cap)
                seen_low.add(cap.lower())

        if not bullets and concepts:
            bullets = [f"Core concept: {c}" for c in concepts[:3]]
        if not bullets:
            bullets = [f"Explores {ch_title} within {workspace_title}."]

        # Extract equation / code / metric callout if grounded in OCR or transcript.
        callout_kind: CalloutKind | None = None
        callout_label: str | None = None
        callout_text: str | None = None
        if frame is not None:
            ftype = str(frame.get("frame_type") or "")
            ocr = " ".join(str(frame.get("ocr_text") or "").strip().split())
            if ocr:
                if ftype == "equation":
                    callout_kind = "equation"
                    callout_label = "Formula / Rule"
                    callout_text = ocr[:220]
                elif ftype in {"code_editor", "terminal"}:
                    callout_kind = "code"
                    callout_label = (
                        "On-Screen Spec" if ftype == "code_editor" else "Benchmark / Output"
                    )
                    callout_text = ocr[:220]
                elif _METRIC_RE.search(ocr):
                    callout_kind = "metric"
                    callout_label = "Observed Numbers"
                    callout_text = ocr[:200]
        if callout_text is None:
            joined = " ".join(sentences)
            metrics = _METRIC_RE.findall(joined)
            if metrics:
                unique_metrics = list(dict.fromkeys(metrics))[:4]
                callout_kind = "metric"
                callout_label = "Key Metrics"
                callout_text = " · ".join(unique_metrics)

        layout = _infer_layout(frame, callout_kind, idx, total)
        takeaway_src = (
            f"Connects {', '.join(concepts[:3])} in the context of {ch_title}."
            if concepts
            else (sentences[-1] if sentences else subtitle)
        )
        key_takeaway = _compact_clause(takeaway_src, 120)
        notes_parts = [f"Slide {idx} covers {ch_title}."]
        if sentences:
            notes_parts.append(_compact_clause(sentences[0], 180))
        if frame is not None and frame.get("caption"):
            notes_parts.append(f"Visual reference: {_compact_clause(str(frame['caption']), 140)}")

        slides.append(
            {
                "slide_number": idx,
                "kicker": _compact_clause(ch_title, 28).upper(),
                "title": title,
                "subtitle": subtitle,
                "layout": layout,
                "bullets": bullets[:4],
                "callout_kind": callout_kind,
                "callout_label": callout_label,
                "callout_text": callout_text,
                "key_takeaway": key_takeaway,
                "speaker_notes": " ".join(notes_parts),
                "start_sec": float(win["start_sec"]),
                "end_sec": float(win["end_sec"]),
                "preview_image_url": (
                    str(frame["frame_url"]) if frame and frame.get("frame_url") else None
                ),
                "keyframe_timestamp_sec": float(frame["timestamp_sec"]) if frame else None,
            }
        )
    return slides


def _parse_llm_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _build_llm_messages(
    workspace_title: str,
    windows: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    window_briefs: list[dict[str, Any]] = []
    for win in windows:
        transcript_text = " ".join(
            str(s.get("text") or "").strip() for s in (win.get("segments") or [])
        )
        frame = win.get("matched_frame")
        frame_info: dict[str, Any] | None = None
        if frame is not None:
            frame_info = {
                "frame_type": str(frame.get("frame_type") or ""),
                "caption": _compact_clause(str(frame.get("caption") or ""), 180),
                "ocr_text": _compact_clause(str(frame.get("ocr_text") or ""), 220),
                "symbols": list(frame.get("detected_symbols") or [])[:6],
            }
        window_briefs.append(
            {
                "slide_number": int(win["window_index"]),
                "time_range_sec": [float(win["start_sec"]), float(win["end_sec"])],
                "chapter": str(win["chapter_title"]),
                "key_concepts": list(win.get("key_concepts") or [])[:6],
                "transcript_excerpt": _compact_clause(transcript_text, 620),
                "on_screen_visual": frame_info,
            }
        )

    system_prompt = (
        "You are an expert technical presentation designer. Given segmented lecture transcripts "
        "and on-screen visual OCR excerpts, produce crisp, study-ready, keynote-grade slides. "
        "Stay 100% faithful to the provided facts, numbers, formulas, and identifiers—never invent "
        "unsupported metrics. Return ONLY valid JSON matching the exact schema without fences."
    )
    user_payload = {
        "deck_title": workspace_title,
        "required_slide_count": len(windows),
        "output_schema": {
            "slides": [
                {
                    "slide_number": "int (1..N)",
                    "kicker": "short 2-3 word section label",
                    "title": "punchy technical headline (max 9 words)",
                    "subtitle": "single crisp framing sentence (max 16 words)",
                    "layout": "one of: key_concept | diagram_focus | code_or_math | takeaway",
                    "bullets": ["3 to 4 crisp takeaways preserving exact numbers and symbols"],
                    "callout_kind": "null or one of: equation | code | metric",
                    "callout_label": "short label or null",
                    "callout_text": "exact formula/schema/metric snippet from source or null",
                    "key_takeaway": "one memorable synthesis sentence (max 18 words)",
                    "speaker_notes": "2 concise sentences explaining this slide clearly",
                }
            ]
        },
        "windows": window_briefs,
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def _sanitize_llm_slides(
    raw_slides: Sequence[Any],
    windows: Sequence[Mapping[str, Any]],
    fallback_slides: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]] | None:
    if len(raw_slides) != len(windows):
        return None
    sanitized: list[dict[str, Any]] = []
    for raw, win, fb in zip(raw_slides, windows, fallback_slides, strict=True):
        if not isinstance(raw, Mapping):
            return None
        title = _compact_clause(str(raw.get("title") or fb["title"]), 72)
        subtitle = _compact_clause(str(raw.get("subtitle") or fb["subtitle"]), 140)
        kicker = _compact_clause(str(raw.get("kicker") or fb["kicker"]), 30).upper()
        raw_bullets = raw.get("bullets")
        bullets: list[str] = []
        if isinstance(raw_bullets, list):
            bullets = [
                _compact_clause(str(b), 145)
                for b in raw_bullets
                if isinstance(b, str) and b.strip()
            ][:4]
        if len(bullets) < 2:
            bullets = list(fb["bullets"])

        raw_layout = str(raw.get("layout") or "").strip().lower()
        layout = raw_layout if raw_layout in _VALID_LAYOUTS else fb["layout"]

        raw_ckind = str(raw.get("callout_kind") or "").strip().lower()
        raw_ctext = raw.get("callout_text")
        callout_kind: str | None = None
        callout_label: str | None = None
        callout_text: str | None = None
        if raw_ckind in _VALID_CALLOUT_KINDS and isinstance(raw_ctext, str) and raw_ctext.strip():
            callout_kind = raw_ckind
            callout_label = _compact_clause(
                str(raw.get("callout_label") or fb["callout_label"] or raw_ckind.title()),
                28,
            )
            callout_text = raw_ctext.strip()[:260]
        elif fb.get("callout_text"):
            callout_kind = fb["callout_kind"]
            callout_label = fb["callout_label"]
            callout_text = fb["callout_text"]

        key_takeaway = _compact_clause(str(raw.get("key_takeaway") or fb["key_takeaway"]), 150)
        speaker_notes = _compact_clause(str(raw.get("speaker_notes") or fb["speaker_notes"]), 320)

        sanitized.append(
            {
                "slide_number": int(win["window_index"]),
                "kicker": kicker or fb["kicker"],
                "title": title,
                "subtitle": subtitle,
                "layout": layout,
                "bullets": bullets,
                "callout_kind": callout_kind,
                "callout_label": callout_label,
                "callout_text": callout_text,
                "key_takeaway": key_takeaway,
                "speaker_notes": speaker_notes,
                "start_sec": float(win["start_sec"]),
                "end_sec": float(win["end_sec"]),
                "preview_image_url": fb.get("preview_image_url"),
                "keyframe_timestamp_sec": fb.get("keyframe_timestamp_sec"),
            }
        )
    return sanitized


async def _synthesize_slides_with_llm(
    workspace_title: str,
    windows: Sequence[Mapping[str, Any]],
    fallback_slides: Sequence[Mapping[str, Any]],
    llm: Any,
) -> tuple[list[dict[str, Any]], Literal["groq_llm", "deterministic"]]:
    if llm is None or not bool(getattr(llm, "is_configured", False)):
        return [dict(s) for s in fallback_slides], "deterministic"

    messages = _build_llm_messages(workspace_title, windows)
    chunks: list[str] = []
    try:
        async for tok in llm.stream_chat(messages, max_tokens=2800, temperature=0.2):
            if isinstance(tok, str):
                chunks.append(tok)
    except Exception:
        return [dict(s) for s in fallback_slides], "deterministic"

    parsed = _parse_llm_json_object("".join(chunks))
    if parsed is None:
        return [dict(s) for s in fallback_slides], "deterministic"
    raw_slides = parsed.get("slides")
    if not isinstance(raw_slides, list):
        return [dict(s) for s in fallback_slides], "deterministic"
    sanitized = _sanitize_llm_slides(raw_slides, windows, fallback_slides)
    if sanitized is None:
        return [dict(s) for s in fallback_slides], "deterministic"
    return sanitized, "groq_llm"


def format_slide_content_for_indexing(slide: Mapping[str, Any]) -> str:
    """Render a structured slide dict into readable plain text for FTS, embeddings, and NLI."""
    parts = [
        f"{slide['kicker']}: {slide['title']}",
        str(slide["subtitle"]),
    ]
    for bullet in slide["bullets"]:
        parts.append(f"- {bullet}")
    if slide.get("callout_text"):
        label = str(slide.get("callout_label") or "Detail")
        parts.append(f"{label}: {slide['callout_text']}")
    if slide.get("key_takeaway"):
        parts.append(f"Key takeaway: {slide['key_takeaway']}")
    return "\n".join(parts)


def _build_direct_slide_links(
    *,
    video_segments: Sequence[Mapping[str, Any]],
    visual_frames: Sequence[Mapping[str, Any]],
    saved_chunks: Sequence[Mapping[str, Any]],
    slides: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map every video segment directly to its containing AI-generated slide window."""
    if not video_segments or not saved_chunks:
        return []

    chunk_by_page: dict[int, Mapping[str, Any]] = {
        int(ch["start_pos"]): ch for ch in saved_chunks
    }
    chunk_vecs: dict[int, np.ndarray] = {
        int(ch["start_pos"]): parse_pgvector_literal(ch["embedding"]) for ch in saved_chunks
    }
    frame_by_url: dict[str, UUID] = {
        str(f["frame_url"]): f["id"]
        for f in visual_frames
        if f.get("frame_url") and f.get("id") is not None
    }

    links: list[dict[str, Any]] = []
    for seg in sorted(video_segments, key=lambda s: float(s.get("start_sec") or 0.0)):
        seg_start = float(seg.get("start_sec") or 0.0)
        seg_end = float(seg.get("end_sec") or seg_start + 1.0)
        mid = 0.5 * (seg_start + seg_end)

        chosen = next(
            (sl for sl in slides if float(sl["start_sec"]) <= mid <= float(sl["end_sec"])),
            None,
        )
        if chosen is None:
            chosen = min(
                slides,
                key=lambda sl: abs(0.5 * (float(sl["start_sec"]) + float(sl["end_sec"])) - mid),
            )
        page_num = int(chosen["slide_number"])
        chunk = chunk_by_page.get(page_num)
        if chunk is None:
            continue

        seg_vec = parse_pgvector_literal(seg["embedding"])
        sim = float(seg_vec @ chunk_vecs[page_num])
        score = round(max(0.72, min(0.99, 0.78 + 0.20 * max(0.0, sim))), 4)
        preview_url = chosen.get("preview_image_url")
        frame_id = frame_by_url.get(str(preview_url)) if preview_url else None
        seg_low = str(seg.get("text") or "").lower()
        terms = [
            tok
            for tok in dict.fromkeys(re.findall(r"[a-zA-Z0-9_]{4,}", str(chosen["title"]).lower()))
            if tok in seg_low
        ][:5]
        links.append(
            {
                "video_segment_id": seg["id"],
                "visual_frame_id": frame_id,
                "companion_chunk_id": chunk["id"],
                "source_type": "pdf",
                "start_sec": seg_start,
                "end_sec": seg_end,
                "score": score,
                "match_type": "heading_match" if terms else "semantic",
                "matched_terms": terms,
                "is_primary_follow_along": True,
            }
        )
    return links


async def generate_slides_for_workspace(
    *,
    slug: str,
    repo: WorkspaceRepository,
    encoder: QueryEncoderProtocol,
    llm: Any,
    regenerate: bool = False,
) -> dict[str, Any]:
    """Generate (or return cached) structured AI slides for a READY workspace."""
    t0 = time.perf_counter()
    ws = await repo.get_workspace_by_slug(slug)
    if ws is None:
        raise LookupError(f"Workspace '{slug}' was not found.")
    if str(ws["status"]) != "READY":
        raise ValueError(f"Workspace '{slug}' must finish indexing before generating slides.")

    ws_id: UUID = ws["id"]
    existing_ai = [c for c in ws["companions"] if is_generated_slide_source(c)]
    if existing_ai and not regenerate:
        existing = existing_ai[0]
        count = int((existing.get("metadata") or {}).get("slide_count") or 0)
        return {
            "workspace_slug": slug,
            "companion": existing,
            "slide_count": count,
            "already_existed": True,
            "synthesis_mode": "cached",
            "generated_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    segments, frames = await repo.load_video_features_for_linking(ws_id)
    chapters = list(ws.get("chapters") or [])
    if not segments and not chapters:
        raise ValueError(f"Workspace '{slug}' has no indexed transcript or chapters yet.")

    if existing_ai and regenerate:
        for old in existing_ai:
            await repo.delete_companion_source(ws_id, old["id"])

    windows = _build_topic_windows(chapters, segments, frames)
    fallback_slides = _synthesize_slides_deterministic(str(ws["title"]), windows)
    slides, synthesis_mode = await _synthesize_slides_with_llm(
        str(ws["title"]),
        windows,
        fallback_slides,
        llm,
    )

    total_slides = len(slides)
    chunk_payloads: list[dict[str, Any]] = []
    for sl in slides:
        content = format_slide_content_for_indexing(sl)
        encoded = await asyncio.to_thread(
            encoder.encode,
            content,
            need_bge=True,
            need_siglip=False,
        )
        bge_vec = encoded.bge_vector
        if not bge_vec:
            raise RuntimeError("Failed to compute BGE embedding for generated slide.")
        page_num = int(sl["slide_number"])
        chunk_payloads.append(
            {
                "source_type": "pdf",
                "locator": f"page:{page_num}",
                "title_or_symbol": sl["title"],
                "chunk_type": "slide_card",
                "start_pos": page_num,
                "end_pos": page_num,
                "content": content,
                "preview_image_url": sl.get("preview_image_url"),
                "metadata": {
                    "origin": "ai_generated",
                    "page_number": page_num,
                    "total_slides": total_slides,
                    "kicker": sl["kicker"],
                    "subtitle": sl["subtitle"],
                    "layout": sl["layout"],
                    "bullets": sl["bullets"],
                    "callout_kind": sl.get("callout_kind"),
                    "callout_label": sl.get("callout_label"),
                    "callout_text": sl.get("callout_text"),
                    "key_takeaway": sl.get("key_takeaway"),
                    "speaker_notes": sl.get("speaker_notes"),
                    "start_sec": sl["start_sec"],
                    "end_sec": sl["end_sec"],
                    "keyframe_timestamp_sec": sl.get("keyframe_timestamp_sec"),
                },
                "embedding_literal": format_pgvector(bge_vec),
            }
        )

    companion = await repo.create_ready_companion_source(
        ws_id,
        source_type="pdf",
        title=f"{ws['title']} — AI Slides",
        source_url=GENERATED_SLIDES_URL,
        metadata={
            "origin": "ai_generated",
            "slide_count": total_slides,
            "synthesis_mode": synthesis_mode,
        },
    )
    saved_chunks = await repo.save_companion_chunks(ws_id, companion["id"], chunk_payloads)

    all_pdf_chunks = await repo.load_companion_chunks_for_linking(ws_id, source_type="pdf")
    has_other_pdf = any(c["source_id"] != companion["id"] for c in all_pdf_chunks)
    if segments:
        if not has_other_pdf:
            links = _build_direct_slide_links(
                video_segments=segments,
                visual_frames=frames,
                saved_chunks=saved_chunks,
                slides=slides,
            )
        else:
            links = align_modality(
                source_type="pdf",
                video_segments=segments,
                visual_frames=frames,
                companion_chunks=all_pdf_chunks,
            )
        chunk_by_id = {c["id"]: c for c in all_pdf_chunks}
        heatmap_updates = build_companion_heatmap_colors("pdf", links, chunk_by_id)
        await repo.save_cross_modal_links(ws_id, "pdf", links, heatmap_updates)

    return {
        "workspace_slug": slug,
        "companion": companion,
        "slide_count": total_slides,
        "already_existed": False,
        "synthesis_mode": synthesis_mode,
        "generated_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


async def delete_generated_slides_for_workspace(
    *,
    slug: str,
    repo: WorkspaceRepository,
) -> bool:
    """Delete any AI-generated slide deck from a workspace and rebuild remaining PDF links."""
    ws = await repo.get_workspace_by_slug(slug)
    if ws is None:
        raise LookupError(f"Workspace '{slug}' was not found.")
    ws_id: UUID = ws["id"]
    ai_sources = [c for c in ws["companions"] if is_generated_slide_source(c)]
    if not ai_sources:
        return False

    for src in ai_sources:
        await repo.delete_companion_source(ws_id, src["id"])

    remaining_pdf_chunks = await repo.load_companion_chunks_for_linking(ws_id, source_type="pdf")
    if not remaining_pdf_chunks:
        await repo.save_cross_modal_links(ws_id, "pdf", [], {})
    else:
        segments, frames = await repo.load_video_features_for_linking(ws_id)
        if segments:
            links = align_modality(
                source_type="pdf",
                video_segments=segments,
                visual_frames=frames,
                companion_chunks=remaining_pdf_chunks,
            )
            chunk_by_id = {c["id"]: c for c in remaining_pdf_chunks}
            heatmap_updates = build_companion_heatmap_colors("pdf", links, chunk_by_id)
            await repo.save_cross_modal_links(ws_id, "pdf", links, heatmap_updates)
    return True
