"""Visual frame extraction, pHash deduplication, WebP compression, and VLM JSON parsing."""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import UUID

from backend.config import Settings
from backend.pipeline.audio import resolve_ffmpeg_binary
from backend.storage.r2 import R2Presigner

SIGLIP_EMBEDDING_DIM = 768

FrameType = Literal[
    "code_editor",
    "terminal",
    "architecture_diagram",
    "equation",
    "slide",
    "speaker",
]

VALID_FRAME_TYPES: tuple[FrameType, ...] = (
    "code_editor",
    "terminal",
    "architecture_diagram",
    "equation",
    "slide",
    "speaker",
)

_FRAME_TYPE_ALIASES: dict[str, FrameType] = {
    "code": "code_editor",
    "code_editor": "code_editor",
    "ide": "code_editor",
    "editor": "code_editor",
    "source_code": "code_editor",
    "terminal": "terminal",
    "shell": "terminal",
    "console": "terminal",
    "cli": "terminal",
    "command_line": "terminal",
    "architecture_diagram": "architecture_diagram",
    "architecture": "architecture_diagram",
    "diagram": "architecture_diagram",
    "flowchart": "architecture_diagram",
    "whiteboard": "architecture_diagram",
    "system_diagram": "architecture_diagram",
    "equation": "equation",
    "math": "equation",
    "formula": "equation",
    "slide": "slide",
    "slides": "slide",
    "presentation": "slide",
    "text_slide": "slide",
    "speaker": "speaker",
    "presenter": "speaker",
    "talking_head": "speaker",
    "person": "speaker",
    "webcam": "speaker",
    "face": "speaker",
}

_PTS_TIME_RE = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class CandidateFrame:
    timestamp_sec: float
    image_path: Path


@dataclass(frozen=True)
class ExtractedKeyframe:
    frame_index: int
    timestamp_sec: float
    webp_path: Path
    r2_key: str
    frame_url: str
    phash_hex: str


@dataclass(frozen=True)
class VLMFrameAnalysis:
    frame_type: FrameType
    caption: str
    ocr_text: str = ""
    detected_symbols: list[str] = field(default_factory=list)
    detected_files: list[str] = field(default_factory=list)
    visual_embedding: list[float] | None = None


def normalize_frame_type(raw: object) -> FrameType:
    """Normalize arbitrary VLM frame_type strings into the 6 allowed DB enum values."""
    if not isinstance(raw, str):
        return "slide"
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return _FRAME_TYPE_ALIASES.get(key, "slide")


def _dedupe_strings(values: object, limit: int = 40) -> list[str]:
    if not isinstance(values, list):
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in values:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text:
            continue
        low = text.lower()
        if low in seen:
            continue
        seen.add(low)
        cleaned.append(text[:120])
        if len(cleaned) >= limit:
            break
    return cleaned


def build_vlm_prompt() -> str:
    """Return the structured JSON instruction prompt for Qwen2.5-VL-7B-Instruct."""
    return (
        "Analyze this frame from a technical video and respond with ONLY a valid JSON object "
        "(no markdown, no explanation) matching this exact schema:\n"
        "{\n"
        '  "frame_type": "code_editor" | "terminal" | "architecture_diagram" | '
        '"equation" | "slide" | "speaker",\n'
        '  "caption": "1-2 concise sentences describing what is visually shown.",\n'
        '  "ocr_text": "Exact readable text, code snippets, commands, slide titles, '
        'or equations visible on screen. Empty string if none.",\n'
        '  "detected_symbols": ["function/class/method/API/type names visible on screen"],\n'
        '  "detected_files": ["file names or paths visible in tabs, imports, or terminals"]\n'
        "}\n"
        "Use frame_type 'speaker' only when the frame primarily shows a presenter without "
        "meaningful slides, code, terminal output, equations, or diagrams."
    )


def parse_vlm_structured_json(raw_text: str) -> VLMFrameAnalysis:
    """Safely parse structured JSON from Qwen2.5-VL output with resilient fallbacks."""
    cleaned = raw_text.strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    parsed: object = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                parsed = None

    if not isinstance(parsed, dict):
        fallback_caption = " ".join(cleaned.split())[:240] or "Technical video keyframe."
        return VLMFrameAnalysis(
            frame_type="slide",
            caption=fallback_caption,
            ocr_text="",
            detected_symbols=[],
            detected_files=[],
        )

    frame_type = normalize_frame_type(parsed.get("frame_type"))
    caption_raw = parsed.get("caption")
    caption = (
        " ".join(str(caption_raw).split())[:400]
        if caption_raw is not None and str(caption_raw).strip()
        else f"Video frame classified as {frame_type.replace('_', ' ')}."
    )
    ocr_raw = parsed.get("ocr_text")
    ocr_text = str(ocr_raw).strip()[:4000] if ocr_raw is not None else ""
    symbols = _dedupe_strings(parsed.get("detected_symbols"))
    files = _dedupe_strings(parsed.get("detected_files"))

    return VLMFrameAnalysis(
        frame_type=frame_type,
        caption=caption,
        ocr_text=ocr_text,
        detected_symbols=symbols,
        detected_files=files,
    )


def compose_frame_embedding_text(analysis: VLMFrameAnalysis) -> str:
    """Compose combined VLM caption + OCR + symbol/file text for BGE-base text_embedding."""
    parts: list[str] = [analysis.caption.strip()]
    if analysis.ocr_text.strip():
        parts.append(analysis.ocr_text.strip())

    ocr_low = analysis.ocr_text.lower()
    extra_files = [f for f in analysis.detected_files if f.lower() not in ocr_low]
    extra_symbols = [s for s in analysis.detected_symbols if s.lower() not in ocr_low]
    if extra_files:
        parts.append("Files: " + ", ".join(extra_files))
    if extra_symbols:
        parts.append("Symbols: " + ", ".join(extra_symbols))

    return "\n".join(p for p in parts if p)


def _extract_interval_candidates(
    video_path: Path,
    out_dir: Path,
    duration_sec: float,
    *,
    max_width: int,
    min_spacing_sec: float,
) -> list[CandidateFrame]:
    """Coarse interval fallback for gradual live-coding videos with few scene cuts."""
    step = max(15.0, min_spacing_sec, duration_sec / 12.0)
    fps_expr = f"1/{step:.3f}"
    ffmpeg = resolve_ffmpeg_binary()
    pattern = str(out_dir / "interval_%04d.jpg")

    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps_expr},scale='min({max_width},iw)':-2,showinfo",
            "-q:v",
            "3",
            pattern,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    timestamps = [float(m.group(1)) for m in _PTS_TIME_RE.finditer(proc.stderr or "")]
    paths = sorted(out_dir.glob("interval_*.jpg"))
    candidates: list[CandidateFrame] = []
    for idx, path in enumerate(paths):
        ts = timestamps[idx] if idx < len(timestamps) else idx * step
        candidates.append(CandidateFrame(timestamp_sec=round(ts, 3), image_path=path))
    return candidates


def extract_scene_candidates(
    video_path: Path,
    out_dir: Path,
    duration_sec: float,
    *,
    scene_threshold: float = 0.28,
    min_spacing_sec: float = 4.0,
    max_width: int = 1280,
) -> list[CandidateFrame]:
    """Extract scene-change candidate keyframes using ffmpeg gt(scene, threshold)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()
    pattern = str(out_dir / "cand_%04d.jpg")
    vf = (
        f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{min_spacing_sec:.2f})"
        f"*gt(scene,{scene_threshold:.2f})',"
        f"scale='min({max_width},iw)':-2,showinfo"
    )
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-vsync",
            "vfr",
            "-q:v",
            "3",
            pattern,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    timestamps = [float(m.group(1)) for m in _PTS_TIME_RE.finditer(proc.stderr or "")]
    paths = sorted(out_dir.glob("cand_*.jpg"))

    candidates: list[CandidateFrame] = []
    last_ts = -min_spacing_sec
    for idx, path in enumerate(paths):
        ts = timestamps[idx] if idx < len(timestamps) else max(0.0, last_ts + min_spacing_sec)
        if candidates and (ts - last_ts) < min_spacing_sec:
            continue
        candidates.append(CandidateFrame(timestamp_sec=round(ts, 3), image_path=path))
        last_ts = ts

    if len(candidates) < 2 and duration_sec >= 12.0:
        fallback = _extract_interval_candidates(
            video_path,
            out_dir,
            duration_sec,
            max_width=max_width,
            min_spacing_sec=min_spacing_sec,
        )
        if len(fallback) > len(candidates):
            return fallback

    return candidates


def compute_keyframe_cap(
    duration_sec: float,
    *,
    max_per_hour: int = 60,
    max_per_video: int = 60,
) -> int:
    """Compute effective keyframe cap honoring Section 6's 60-keyframe ceiling."""
    scaled = math.ceil((max(duration_sec, 60.0) / 3600.0) * max_per_hour)
    # Allow short demo talks (5-20 min) to preserve up to 20 unique slides while capping at 60.
    return max(1, min(max_per_video, max(20, scaled)))


def deduplicate_and_cap_keyframes(
    candidates: Sequence[CandidateFrame],
    *,
    duration_sec: float,
    max_hamming_distance: int = 5,
    max_keyframes_per_hour: int = 60,
    max_keyframes_per_video: int = 60,
    lookback_window: int = 5,
) -> list[tuple[CandidateFrame, str]]:
    """Deduplicate near-identical frames with perceptual hashing and enforce cap."""
    if not candidates:
        return []

    ordered = sorted(candidates, key=lambda c: c.timestamp_sec)
    import imagehash
    from PIL import Image

    unique: list[tuple[CandidateFrame, imagehash.ImageHash]] = []

    for cand in ordered:
        with Image.open(cand.image_path) as img:
            phash = imagehash.phash(img.convert("RGB"))
        recent = unique[-lookback_window:]
        if any((phash - prev_hash) <= max_hamming_distance for _, prev_hash in recent):
            continue
        unique.append((cand, phash))

    cap = compute_keyframe_cap(
        duration_sec,
        max_per_hour=max_keyframes_per_hour,
        max_per_video=max_keyframes_per_video,
    )
    if len(unique) <= cap:
        return [(cand, str(h)) for cand, h in unique]

    # Uniformly downsample while preserving the first and last frames.
    selected: list[tuple[CandidateFrame, str]] = []
    if cap == 1:
        cand, h = unique[0]
        return [(cand, str(h))]
    step = (len(unique) - 1) / float(cap - 1)
    seen_indices: set[int] = set()
    for i in range(cap):
        idx = min(len(unique) - 1, round(i * step))
        if idx in seen_indices:
            continue
        seen_indices.add(idx)
        cand, h = unique[idx]
        selected.append((cand, str(h)))
    return selected


def compress_keyframe_webp(
    source_path: Path,
    dest_path: Path,
    *,
    max_width: int = 1280,
    quality: int = 80,
) -> Path:
    """Convert and downscale a candidate image into a compact WebP keyframe."""
    from PIL import Image

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as img:
        rgb = img.convert("RGB")
        if rgb.width > max_width:
            ratio = max_width / float(rgb.width)
            new_height = max(1, int(round(rgb.height * ratio)))
            rgb = rgb.resize((max_width, new_height), Image.Resampling.LANCZOS)
        rgb.save(dest_path, format="WEBP", quality=quality, method=4)
    return dest_path


def extract_and_upload_keyframes(
    *,
    video_path: Path,
    duration_sec: float,
    workspace_id: UUID,
    work_dir: Path,
    settings: Settings,
    storage: R2Presigner,
) -> list[ExtractedKeyframe]:
    """Run scene detection, pHash dedup, WebP compression, and R2 upload."""
    cand_dir = work_dir / "candidates"
    webp_dir = work_dir / "keyframes_webp"

    candidates = extract_scene_candidates(
        video_path,
        cand_dir,
        duration_sec,
        scene_threshold=settings.scene_change_threshold,
        min_spacing_sec=settings.min_keyframe_spacing_sec,
        max_width=settings.webp_max_width,
    )
    kept = deduplicate_and_cap_keyframes(
        candidates,
        duration_sec=duration_sec,
        max_hamming_distance=settings.phash_dedup_max_distance,
        max_keyframes_per_hour=settings.max_keyframes_per_hour,
        max_keyframes_per_video=settings.max_keyframes_per_video,
    )

    keyframes: list[ExtractedKeyframe] = []
    for idx, (cand, phash_hex) in enumerate(kept):
        ts_ms = int(round(cand.timestamp_sec * 1000.0))
        filename = f"frame_{idx:03d}_{ts_ms:07d}ms.webp"
        webp_path = webp_dir / filename
        compress_keyframe_webp(
            cand.image_path,
            webp_path,
            max_width=settings.webp_max_width,
            quality=settings.webp_quality,
        )
        r2_key = f"workspaces/{workspace_id}/frames/{filename}"
        if settings.r2_configured:
            storage.upload_file(webp_path, r2_key, content_type="image/webp")
            frame_url = storage.public_url_for_key(r2_key)
        else:
            frame_url = f"file://{webp_path.as_posix()}"

        keyframes.append(
            ExtractedKeyframe(
                frame_index=idx,
                timestamp_sec=cand.timestamp_sec,
                webp_path=webp_path,
                r2_key=r2_key,
                frame_url=frame_url,
                phash_hex=phash_hex,
            )
        )
    return keyframes
