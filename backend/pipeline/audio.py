"""3-tier media acquisition, ffmpeg chunking, overlap deduplication, and segmentation."""

from __future__ import annotations

import base64
import math
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlparse

from backend.config import Settings
from backend.storage.r2 import R2Presigner

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_NORM_TOKEN_RE = re.compile(r"[^a-z0-9']+")
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*$")


class MediaAcquisitionError(RuntimeError):
    """Raised when all available media acquisition tiers fail."""


class MediaDurationLimitError(ValueError):
    """Raised when a video exceeds the Section 6 maximum duration cap."""


@dataclass(frozen=True)
class TimedWord:
    word: str
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class AudioChunkSpec:
    chunk_index: int
    start_sec: float
    end_sec: float
    core_end_sec: float


@dataclass(frozen=True)
class ChunkTranscriptResult:
    chunk_index: int
    start_sec: float
    end_sec: float
    core_end_sec: float
    words: list[TimedWord] = field(default_factory=list)
    worker_id: str = "local"
    cold_start_ms: int = 0


@dataclass(frozen=True)
class TranscriptSegmentDraft:
    segment_index: int
    start_sec: float
    end_sec: float
    text: str


@dataclass(frozen=True)
class AcquiredMedia:
    tier: Literal["r2_upload", "ytdlp", "youtube_captions"]
    duration_sec: float
    audio_path: Path | None = None
    video_path: Path | None = None
    fallback_words: list[TimedWord] = field(default_factory=list)


def has_video_stream(media_path: Path) -> bool:
    """Return True if media_path contains a primary video stream (ignoring cover art)."""
    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(media_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in (proc.stderr or "").splitlines():
        if "Video:" in line and "(attached pic)" not in line.lower():
            return True
    return False


def resolve_ffmpeg_binary() -> str:
    """Locate ffmpeg on PATH or fall back to imageio-ffmpeg bundled binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    import imageio_ffmpeg

    exe: str = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def probe_duration_sec(media_path: Path) -> float:
    """Measure media duration using ffprobe if present, else ffmpeg stderr."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                return max(0.0, float(proc.stdout.strip()))
            except ValueError:
                pass

    ffmpeg = resolve_ffmpeg_binary()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(media_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    match = _DURATION_RE.search(proc.stderr or "")
    if match:
        hours, minutes, seconds = match.groups()
        return int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)

    raise MediaAcquisitionError(f"Could not determine media duration for '{media_path.name}'.")


def extract_youtube_video_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from common YouTube URL shapes."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("m."):
        host = host[2:]

    candidate: str | None = None
    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/", 1)[0]
    elif host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"}:
                candidate = parts[1]

    if candidate and _YT_ID_RE.match(candidate):
        return candidate
    return None


def _write_cookies_if_present(settings: Settings, work_dir: Path) -> Path | None:
    raw = settings.ytdlp_cookies_b64.strip()
    if not raw:
        return None
    cookie_path = work_dir / "yt_cookies.txt"
    cookie_path.write_bytes(base64.b64decode(raw))
    return cookie_path


def _acquire_via_ytdlp(video_url: str, work_dir: Path, settings: Settings) -> AcquiredMedia:
    import yt_dlp

    common_opts: dict[str, object] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    if settings.ytdlp_proxy.strip():
        common_opts["proxy"] = settings.ytdlp_proxy.strip()
    cookie_file = _write_cookies_if_present(settings, work_dir)
    if cookie_file is not None:
        common_opts["cookiefile"] = str(cookie_file)

    with yt_dlp.YoutubeDL(common_opts) as ydl:
        info = ydl.extract_info(video_url, download=False)
        duration = float(info.get("duration") or 0.0) if isinstance(info, dict) else 0.0
        if duration > settings.max_video_duration_sec:
            raise MediaDurationLimitError(
                f"Video duration ({int(duration)}s) exceeds the "
                f"{settings.max_video_duration_sec}s limit."
            )

    download_opts: dict[str, object] = {
        **common_opts,
        "format": (
            "best[height<=720][ext=mp4]/"
            "bestvideo[height<=720]+bestaudio/"
            "best[height<=720]/best"
        ),
        "ffmpeg_location": resolve_ffmpeg_binary(),
        "merge_output_format": "mp4",
        "outtmpl": str(work_dir / "source_media.%(ext)s"),
    }
    with yt_dlp.YoutubeDL(download_opts) as ydl:
        ydl.download([video_url])

    candidates = sorted(work_dir.glob("source_media.*"))
    if not candidates:
        raise MediaAcquisitionError("yt-dlp completed without producing a media file.")
    media_path = candidates[0]
    probed = probe_duration_sec(media_path)
    if probed > settings.max_video_duration_sec:
        raise MediaDurationLimitError(
            f"Video duration ({int(probed)}s) exceeds the {settings.max_video_duration_sec}s limit."
        )
    video_path = media_path if has_video_stream(media_path) else None
    return AcquiredMedia(
        tier="ytdlp",
        duration_sec=probed,
        audio_path=media_path,
        video_path=video_path,
    )


def _captions_to_words(entries: Sequence[object]) -> tuple[list[TimedWord], float]:
    words: list[TimedWord] = []
    max_end = 0.0

    for entry in entries:
        if isinstance(entry, dict):
            text = str(entry.get("text", ""))
            start = float(entry.get("start", 0.0))
            duration = float(entry.get("duration", 0.0))
        else:
            text = str(getattr(entry, "text", ""))
            start = float(getattr(entry, "start", 0.0))
            duration = float(getattr(entry, "duration", 0.0))

        cleaned = " ".join(text.replace("\n", " ").split())
        if not cleaned:
            continue
        tokens = cleaned.split(" ")
        cue_dur = max(duration, 0.2 * len(tokens))
        step = cue_dur / len(tokens)
        for idx, token in enumerate(tokens):
            w_start = max(0.0, start + idx * step)
            w_end = max(w_start, start + (idx + 1) * step)
            words.append(TimedWord(word=token, start_sec=w_start, end_sec=w_end))
            if w_end > max_end:
                max_end = w_end

    return words, max_end


def _acquire_via_youtube_captions(video_url: str, settings: Settings) -> AcquiredMedia:
    video_id = extract_youtube_video_id(video_url)
    if not video_id:
        raise MediaAcquisitionError(f"Could not extract YouTube video ID from '{video_url}'.")

    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    if hasattr(api, "fetch"):
        transcript = api.fetch(video_id)
        entries = list(transcript)
    else:
        entries = list(YouTubeTranscriptApi.get_transcript(video_id))  # type: ignore[attr-defined]

    words, duration = _captions_to_words(entries)
    if not words:
        raise MediaAcquisitionError(f"No captions returned for YouTube video '{video_id}'.")
    if duration > settings.max_video_duration_sec:
        raise MediaDurationLimitError(
            f"Video duration ({int(duration)}s) exceeds the "
            f"{settings.max_video_duration_sec}s limit."
        )
    return AcquiredMedia(
        tier="youtube_captions",
        duration_sec=duration,
        audio_path=None,
        fallback_words=words,
    )


def acquire_media(
    *,
    video_source_type: str,
    video_url: str,
    work_dir: Path,
    settings: Settings,
    storage: R2Presigner,
) -> AcquiredMedia:
    """Acquire audio via Tier 1 (R2/direct), Tier 2 (yt-dlp), or Tier 3 (YouTube captions)."""
    work_dir.mkdir(parents=True, exist_ok=True)

    if video_source_type == "r2_upload":
        ext = Path(urlparse(video_url).path).suffix or ".mp4"
        dest = work_dir / f"source_media{ext}"
        storage.download_to_path(video_url, dest)
        duration = probe_duration_sec(dest)
        if duration > settings.max_video_duration_sec:
            raise MediaDurationLimitError(
                f"Video duration ({int(duration)}s) exceeds the "
                f"{settings.max_video_duration_sec}s limit."
            )
        video_path = dest if has_video_stream(dest) else None
        return AcquiredMedia(
            tier="r2_upload",
            duration_sec=duration,
            audio_path=dest,
            video_path=video_path,
        )

    # YouTube: try Tier 2 (yt-dlp) first, then Tier 3 (caption-only fallback).
    try:
        return _acquire_via_ytdlp(video_url, work_dir, settings)
    except MediaDurationLimitError:
        raise
    except Exception as ytdlp_exc:
        try:
            return _acquire_via_youtube_captions(video_url, settings)
        except MediaDurationLimitError:
            raise
        except Exception as caption_exc:
            raise MediaAcquisitionError(
                f"yt-dlp failed ({ytdlp_exc}) and caption fallback failed ({caption_exc})."
            ) from caption_exc


def plan_audio_chunks(
    duration_sec: float,
    *,
    chunk_sec: float = 300.0,
    overlap_sec: float = 5.0,
) -> list[AudioChunkSpec]:
    """Plan overlapping fixed-length audio chunks (default: 5-min with 5-sec overlap)."""
    total = max(0.0, float(duration_sec))
    if total == 0.0:
        return []
    if total <= chunk_sec + overlap_sec:
        return [
            AudioChunkSpec(
                chunk_index=0,
                start_sec=0.0,
                end_sec=total,
                core_end_sec=total,
            )
        ]

    specs: list[AudioChunkSpec] = []
    start = 0.0
    idx = 0
    while start < total:
        core_end = min(total, start + chunk_sec)
        remaining_after_core = total - core_end
        if 0.0 < remaining_after_core <= overlap_sec:
            # Absorb tiny trailing sliver into the current chunk.
            specs.append(
                AudioChunkSpec(
                    chunk_index=idx,
                    start_sec=round(start, 3),
                    end_sec=round(total, 3),
                    core_end_sec=round(total, 3),
                )
            )
            break
        end = min(total, core_end + overlap_sec)
        specs.append(
            AudioChunkSpec(
                chunk_index=idx,
                start_sec=round(start, 3),
                end_sec=round(end, 3),
                core_end_sec=round(core_end, 3),
            )
        )
        if core_end >= total:
            break
        start += chunk_sec
        idx += 1
    return specs


def slice_audio_chunks(
    audio_path: Path,
    specs: Sequence[AudioChunkSpec],
    out_dir: Path,
) -> list[Path]:
    """Slice source audio/video into 16 kHz mono 64 kbps MP3 chunks via ffmpeg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_binary()
    paths: list[Path] = []

    for spec in specs:
        chunk_path = out_dir / f"chunk_{spec.chunk_index:03d}.mp3"
        length = max(0.1, spec.end_sec - spec.start_sec)
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{spec.start_sec:.3f}",
                "-t",
                f"{length:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "64k",
                str(chunk_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not chunk_path.exists():
            raise MediaAcquisitionError(
                f"ffmpeg failed on chunk {spec.chunk_index}: {proc.stderr.strip()[-300:]}"
            )
        paths.append(chunk_path)
    return paths


def _norm_word(token: str) -> str:
    return _NORM_TOKEN_RE.sub("", token.lower())


def deduplicate_chunk_overlaps(
    results: Sequence[ChunkTranscriptResult],
    *,
    overlap_sec: float = 5.0,
) -> list[TimedWord]:
    """Stitch parallel chunk transcripts while removing duplicate words across 5s seams."""
    ordered = sorted(results, key=lambda r: r.chunk_index)
    if not ordered:
        return []

    stitched: list[TimedWord] = []
    for idx, chunk in enumerate(ordered):
        chunk_words = sorted(chunk.words, key=lambda w: (w.start_sec, w.end_sec))
        if idx == 0:
            stitched.extend(chunk_words)
            continue

        prev_chunk = ordered[idx - 1]
        seam_sec = prev_chunk.core_end_sec + (overlap_sec / 2.0)

        # Keep previous words that finish strictly before the seam (or near-seam kept for match).
        trimmed_prev: list[TimedWord] = [w for w in stitched if w.start_sec < seam_sec]
        next_words: list[TimedWord] = [w for w in chunk_words if w.start_sec >= seam_sec - 1.5]

        # Try exact n-gram overlap alignment across the boundary window.
        tail_window = [w for w in trimmed_prev[-12:] if w.end_sec >= seam_sec - 2.5]
        head_window = [w for w in next_words[:12] if w.start_sec <= seam_sec + 2.5]

        best_overlap = 0
        tail_norm = [_norm_word(w.word) for w in tail_window]
        head_norm = [_norm_word(w.word) for w in head_window]
        max_k = min(len(tail_norm), len(head_norm), 6)
        for k in range(max_k, 0, -1):
            if tail_norm[-k:] == head_norm[:k] and all(tail_norm[-k:]):
                best_overlap = k
                break

        if best_overlap > 0:
            # Drop duplicated leading words from the next chunk.
            first_head_word = head_window[0]
            head_start_idx = next_words.index(first_head_word)
            next_to_add = next_words[head_start_idx + best_overlap :]
            stitched = trimmed_prev + next_to_add
        else:
            # Fallback: pure midpoint cut at seam_sec.
            last_end = trimmed_prev[-1].end_sec if trimmed_prev else seam_sec
            next_to_add = [w for w in chunk_words if w.start_sec >= max(seam_sec, last_end - 0.15)]
            stitched = trimmed_prev + next_to_add

    return stitched


def build_sentence_snapped_segments(
    words: Sequence[TimedWord],
    *,
    min_sec: float = 25.0,
    target_sec: float = 35.0,
    max_sec: float = 45.0,
) -> list[TranscriptSegmentDraft]:
    """Group timed words into 25-45s sentence-snapped video segments."""
    if not words:
        return []

    ordered = sorted(words, key=lambda w: (w.start_sec, w.end_sec))
    segments: list[TranscriptSegmentDraft] = []
    n = len(ordered)
    start_idx = 0

    while start_idx < n:
        seg_start = ordered[start_idx].start_sec
        candidate_sentences: list[int] = []
        candidate_clauses: list[int] = []
        hard_end_idx = start_idx

        for j in range(start_idx, n):
            dur = ordered[j].end_sec - seg_start
            token = ordered[j].word
            if dur <= max_sec:
                hard_end_idx = j
                if min_sec <= dur <= max_sec:
                    if _SENTENCE_END_RE.search(token):
                        candidate_sentences.append(j)
                    elif token.endswith((",", ";", ":")):
                        candidate_clauses.append(j)
            else:
                break

        if ordered[n - 1].end_sec - seg_start <= max_sec:
            end_idx = n - 1
        elif candidate_sentences:
            end_idx = min(
                candidate_sentences,
                key=lambda k: abs((ordered[k].end_sec - seg_start) - target_sec),
            )
        elif candidate_clauses:
            end_idx = min(
                candidate_clauses,
                key=lambda k: abs((ordered[k].end_sec - seg_start) - target_sec),
            )
        else:
            # Prefer a natural pause gap >= 0.4s near target_sec if unpunctuated.
            pause_candidates: list[int] = []
            for k in range(start_idx, hard_end_idx):
                dur = ordered[k].end_sec - seg_start
                gap = ordered[k + 1].start_sec - ordered[k].end_sec
                if min_sec <= dur <= max_sec and gap >= 0.4:
                    pause_candidates.append(k)
            if pause_candidates:
                end_idx = min(
                    pause_candidates,
                    key=lambda k: abs((ordered[k].end_sec - seg_start) - target_sec),
                )
            else:
                end_idx = hard_end_idx

        slice_words = ordered[start_idx : end_idx + 1]
        text = " ".join(w.word.strip() for w in slice_words if w.word.strip())
        if text:
            segments.append(
                TranscriptSegmentDraft(
                    segment_index=len(segments),
                    start_sec=round(slice_words[0].start_sec, 3),
                    end_sec=round(slice_words[-1].end_sec, 3),
                    text=text,
                )
            )
        start_idx = end_idx + 1

    # Merge a very short trailing segment into the previous one if it stays reasonably compact.
    if len(segments) >= 2:
        last = segments[-1]
        prev = segments[-2]
        last_dur = last.end_sec - last.start_sec
        combined_dur = last.end_sec - prev.start_sec
        if last_dur < 10.0 and combined_dur <= max_sec + 7.0:
            segments[-2] = TranscriptSegmentDraft(
                segment_index=prev.segment_index,
                start_sec=prev.start_sec,
                end_sec=last.end_sec,
                text=f"{prev.text} {last.text}".strip(),
            )
            segments.pop()

    # Guard against degenerate zero/negative durations.
    normalized: list[TranscriptSegmentDraft] = []
    for idx, seg in enumerate(segments):
        safe_end = seg.end_sec if seg.end_sec > seg.start_sec else seg.start_sec + 0.1
        if math.isfinite(seg.start_sec) and math.isfinite(safe_end):
            normalized.append(
                TranscriptSegmentDraft(
                    segment_index=idx,
                    start_sec=seg.start_sec,
                    end_sec=round(safe_end, 3),
                    text=seg.text,
                )
            )
    return normalized
