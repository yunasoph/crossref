"""Code Drift Detector comparing video symbols/OCR against GitHub AST & git log -S."""

from __future__ import annotations

import os
import posixpath
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

DriftStatus = Literal["EXACT_MATCH", "RENAMED_OR_MOVED", "SIGNATURE_CHANGED", "REMOVED"]

_DEF_LINE_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:def|class|function|fn|func|interface|type|struct|trait)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?",
    re.MULTILINE,
)
_DIFF_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:def|class|function|fn|func|interface|type|struct|trait)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
_CODE_TOKEN_RE = re.compile(
    r"\b(?:[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*|"  # camelCase
    r"[A-Z][a-z]+[A-Z][a-zA-Z0-9]*|"  # PascalCase
    r"[a-z]+_[a-z0-9_]+)\b"  # snake_case
)
_BACKTICK_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]*)`")
_PARAM_BLOCK_RE = re.compile(r"\(([^)]*)\)")


@dataclass(frozen=True)
class SymbolMention:
    video_symbol: str
    video_file_hint: str | None
    timestamp_sec: float
    source_channel: Literal["transcript", "visual_ocr"]
    observed_signature: str | None = None


@dataclass(frozen=True)
class GitDiffHunk:
    deleted_defs: list[str]
    added_defs: list[str]


@dataclass(frozen=True)
class GitHistoryEvent:
    commit_sha: str
    commit_date: datetime | None
    subject: str
    deleted_defs: list[str]
    added_defs: list[str]
    hunks: list[GitDiffHunk]


def _normalize_symbol(symbol: str) -> str:
    return symbol.rsplit(".", 1)[-1].strip().lower()


def _parse_params(sig: str | None) -> list[str] | None:
    if not sig:
        return None
    match = _PARAM_BLOCK_RE.search(sig)
    if not match:
        return None
    raw = match.group(1).strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    normalized: list[str] = []
    for part in parts:
        # Strip default values and TS/Python/Go type annotations to compare parameter names/count.
        no_default = part.split("=", 1)[0].strip()
        name = no_default.split(":", 1)[0].strip().lstrip("*")
        if not name or name in {"self", "cls"}:
            continue
        # Handle Go/Java/C-style "Type name" by grabbing trailing identifier.
        tokens = name.split()
        normalized.append(tokens[-1].lower())
    return normalized


def _signatures_differ(observed_sig: str | None, head_sig: str | None) -> bool:
    obs_params = _parse_params(observed_sig)
    head_params = _parse_params(head_sig)
    if obs_params is None or head_params is None:
        return False
    return obs_params != head_params


def _extract_mentions_from_media(
    video_segments: Sequence[Mapping[str, Any]],
    visual_frames: Sequence[Mapping[str, Any]],
) -> list[SymbolMention]:
    """Collect deduplicated symbol mentions prioritizing visual_ocr over transcript."""
    best: dict[str, SymbolMention] = {}

    def _record(mention: SymbolMention) -> None:
        sym = mention.video_symbol.strip()
        if len(sym) < 3:
            return
        key = _normalize_symbol(sym)
        if not key or len(key) < 3:
            return
        existing = best.get(key)
        if existing is None:
            best[key] = mention
            return
        # Prefer visual_ocr (especially when carrying an observed signature or file hint).
        if existing.source_channel == "transcript" and mention.source_channel == "visual_ocr":
            best[key] = mention
        elif existing.source_channel == mention.source_channel:
            if mention.observed_signature and not existing.observed_signature:
                best[key] = mention
            elif mention.video_file_hint and not existing.video_file_hint:
                best[key] = mention

    for frame in sorted(visual_frames, key=lambda f: float(f["timestamp_sec"])):
        ts = float(frame["timestamp_sec"])
        files = [str(f).strip() for f in (frame.get("detected_files") or []) if str(f).strip()]
        file_hint = files[0] if files else None
        ocr_text = str(frame.get("ocr_text") or "")

        # Parse full definitions with parameter lists first.
        for match in _DEF_LINE_RE.finditer(ocr_text):
            sym_name = match.group(1)
            params = match.group(2)
            obs_sig = f"{sym_name}{params}" if params is not None else None
            _record(
                SymbolMention(
                    video_symbol=sym_name,
                    video_file_hint=file_hint,
                    timestamp_sec=ts,
                    source_channel="visual_ocr",
                    observed_signature=obs_sig,
                )
            )

        for sym in frame.get("detected_symbols") or []:
            sym_str = str(sym).strip()
            if sym_str:
                _record(
                    SymbolMention(
                        video_symbol=sym_str,
                        video_file_hint=file_hint,
                        timestamp_sec=ts,
                        source_channel="visual_ocr",
                        observed_signature=None,
                    )
                )

    for seg in sorted(video_segments, key=lambda s: float(s["start_sec"])):
        ts = float(seg["start_sec"])
        text = str(seg.get("text") or "")
        for match in _BACKTICK_RE.finditer(text):
            token = match.group(1)
            if "/" in token or "." in token:
                short = token.rsplit(".", 1)[-1]
                if "/" not in short:
                    _record(
                        SymbolMention(
                            video_symbol=short,
                            video_file_hint=None,
                            timestamp_sec=ts,
                            source_channel="transcript",
                        )
                    )
            else:
                _record(
                    SymbolMention(
                        video_symbol=token,
                        video_file_hint=None,
                        timestamp_sec=ts,
                        source_channel="transcript",
                    )
                )
        for match in _CODE_TOKEN_RE.finditer(text):
            token = match.group(0)
            _record(
                SymbolMention(
                    video_symbol=token,
                    video_file_hint=None,
                    timestamp_sec=ts,
                    source_channel="transcript",
                )
            )

    return sorted(best.values(), key=lambda m: m.timestamp_sec)


def _lookup_git_history_for_symbol(
    repo_dir: Path,
    symbol: str,
    *,
    max_commits: int = 150,
) -> list[GitHistoryEvent]:
    """Run git log -S <symbol> -p and parse deleted/added symbol definitions per commit."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "log",
            f"-n{max_commits}",
            "-S",
            symbol,
            "--format=COMMIT|%H|%cI|%s",
            "-p",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    events: list[GitHistoryEvent] = []
    cur_sha: str | None = None
    cur_date: datetime | None = None
    cur_subject = ""
    deleted_defs: list[str] = []
    added_defs: list[str] = []
    hunks: list[GitDiffHunk] = []
    hunk_del: list[str] = []
    hunk_add: list[str] = []

    def _flush_hunk() -> None:
        if hunk_del or hunk_add:
            hunks.append(
                GitDiffHunk(
                    deleted_defs=list(dict.fromkeys(hunk_del)),
                    added_defs=list(dict.fromkeys(hunk_add)),
                )
            )
            hunk_del.clear()
            hunk_add.clear()

    def _flush() -> None:
        _flush_hunk()
        if cur_sha is not None:
            events.append(
                GitHistoryEvent(
                    commit_sha=cur_sha,
                    commit_date=cur_date,
                    subject=cur_subject,
                    deleted_defs=list(dict.fromkeys(deleted_defs)),
                    added_defs=list(dict.fromkeys(added_defs)),
                    hunks=list(hunks),
                )
            )

    for line in proc.stdout.splitlines():
        if line.startswith("COMMIT|"):
            _flush()
            parts = line.split("|", 3)
            cur_sha = parts[1].strip() if len(parts) > 1 else ""
            raw_date = parts[2].strip() if len(parts) > 2 else ""
            cur_subject = parts[3].strip() if len(parts) > 3 else ""
            try:
                cur_date = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            except ValueError:
                cur_date = None
            deleted_defs = []
            added_defs = []
            hunks = []
            continue

        if cur_sha is None:
            continue
        if line.startswith("@@ ") or line.startswith("diff --git "):
            _flush_hunk()
            continue
        if line.startswith("-") and not line.startswith("---"):
            match = _DIFF_DEF_RE.match(line[1:])
            if match:
                sym_d = match.group(1)
                deleted_defs.append(sym_d)
                hunk_del.append(sym_d)
        elif line.startswith("+") and not line.startswith("+++"):
            match = _DIFF_DEF_RE.match(line[1:])
            if match:
                sym_a = match.group(1)
                added_defs.append(sym_a)
                hunk_add.append(sym_a)

    _flush()
    return events


def _split_ident_tokens(symbol: str) -> set[str]:
    parts = re.split(r"[_.]|(?<=[a-z0-9])(?=[A-Z])", symbol)
    return {p.lower() for p in parts if len(p) >= 3}


def _pick_rename_target(
    raw_sym: str,
    hist: GitHistoryEvent,
    symbol_index: Mapping[str, list[Mapping[str, Any]]],
) -> tuple[str, Mapping[str, Any]] | None:
    """Find a high-confidence rename target inside the same diff hunk or a 1-to-1 commit."""
    norm_sym = raw_sym.lower()
    old_parts = _split_ident_tokens(raw_sym)

    # Prefer replacements inside the exact same diff hunk (strongest rename signal).
    for hunk in hist.hunks:
        if norm_sym not in {d.lower() for d in hunk.deleted_defs}:
            continue
        if len(hunk.deleted_defs) == 1 and hunk.added_defs:
            for added in hunk.added_defs:
                added_norm = added.lower()
                if added_norm != norm_sym and added_norm in symbol_index:
                    return added, symbol_index[added_norm][0]
        # Multi-symbol hunk: require token overlap between old and new symbol names.
        for added in hunk.added_defs:
            added_norm = added.lower()
            if added_norm == norm_sym or added_norm not in symbol_index:
                continue
            new_parts = _split_ident_tokens(added)
            if old_parts and new_parts and (old_parts & new_parts):
                return added, symbol_index[added_norm][0]

    # Fallback: clean 1-delete / 1-add commit (e.g., moved/renamed across files).
    if len(hist.deleted_defs) == 1 and len(hist.added_defs) == 1:
        added = hist.added_defs[0]
        added_norm = added.lower()
        if added_norm != norm_sym and added_norm in symbol_index:
            return added, symbol_index[added_norm][0]

    return None


def _file_hint_matches(hint: str | None, locator: str) -> bool:
    if not hint:
        return True
    hint_norm = hint.replace("\\", "/").strip().lower().lstrip("./")
    loc_norm = locator.replace("\\", "/").strip().lower().lstrip("./")
    if hint_norm == loc_norm or loc_norm.endswith(f"/{hint_norm}"):
        return True
    return posixpath.basename(hint_norm) == posixpath.basename(loc_norm)


def detect_code_drift(
    *,
    repo_dir: Path | None,
    companion_chunks: Sequence[Mapping[str, Any]],
    video_segments: Sequence[Mapping[str, Any]],
    visual_frames: Sequence[Mapping[str, Any]],
    max_commits: int = 150,
) -> list[dict[str, Any]]:
    """Compare video symbol mentions against repo HEAD AST chunks and git log history."""
    if not companion_chunks:
        return []

    symbol_index: dict[str, list[Mapping[str, Any]]] = {}
    for chunk in companion_chunks:
        title = chunk.get("title_or_symbol")
        if not title:
            continue
        full_sym = str(title).strip()
        short_sym = str((chunk.get("metadata") or {}).get("symbol_short") or full_sym).strip()
        for candidate in {full_sym, short_sym}:
            norm = _normalize_symbol(candidate)
            if norm:
                symbol_index.setdefault(norm, []).append(chunk)

    mentions = _extract_mentions_from_media(video_segments, visual_frames)
    events: list[dict[str, Any]] = []

    for mention in mentions:
        sym = mention.video_symbol
        norm_sym = _normalize_symbol(sym)
        head_matches = symbol_index.get(norm_sym, [])

        if head_matches:
            # Prefer a chunk matching the video's file hint if present.
            hint_matched = [
                ch
                for ch in head_matches
                if _file_hint_matches(mention.video_file_hint, ch["locator"])
            ]
            chosen = hint_matched[0] if hint_matched else head_matches[0]
            head_meta = chosen.get("metadata") or {}
            head_sig = head_meta.get("signature")
            commit_sha = head_meta.get("commit_sha")

            if mention.video_file_hint and not hint_matched:
                events.append(
                    {
                        "timestamp_sec": mention.timestamp_sec,
                        "source_channel": mention.source_channel,
                        "video_symbol": sym,
                        "video_file_hint": mention.video_file_hint,
                        "drift_status": "RENAMED_OR_MOVED",
                        "current_chunk_id": chosen["id"],
                        "commit_sha": commit_sha,
                        "commit_date": None,
                        "explanation": (
                            f"Symbol '{sym}' moved from '{mention.video_file_hint}' "
                            f"to '{chosen['locator']}'."
                        ),
                    }
                )
            elif _signatures_differ(mention.observed_signature, str(head_sig or "")):
                events.append(
                    {
                        "timestamp_sec": mention.timestamp_sec,
                        "source_channel": mention.source_channel,
                        "video_symbol": sym,
                        "video_file_hint": mention.video_file_hint,
                        "drift_status": "SIGNATURE_CHANGED",
                        "current_chunk_id": chosen["id"],
                        "commit_sha": commit_sha,
                        "commit_date": None,
                        "explanation": (
                            f"Signature changed for '{sym}' in '{chosen['locator']}': "
                            f"video showed '{mention.observed_signature}', "
                            f"HEAD has '{str(head_sig).strip()}'."
                        ),
                    }
                )
            else:
                events.append(
                    {
                        "timestamp_sec": mention.timestamp_sec,
                        "source_channel": mention.source_channel,
                        "video_symbol": sym,
                        "video_file_hint": mention.video_file_hint,
                        "drift_status": "EXACT_MATCH",
                        "current_chunk_id": chosen["id"],
                        "commit_sha": commit_sha,
                        "commit_date": None,
                        "explanation": (
                            f"Symbol '{sym}' matches HEAD in '{chosen['locator']}' "
                            f"(lines {chosen['start_pos']}-{chosen['end_pos']})."
                        ),
                    }
                )
            continue

        # Not found in HEAD AST: consult git log -S history when local clone is available.
        history = (
            _lookup_git_history_for_symbol(repo_dir, sym, max_commits=max_commits)
            if repo_dir is not None and repo_dir.exists()
            else []
        )
        matched_rename = False
        deletion_event: GitHistoryEvent | None = None

        for hist in history:
            deleted_low = {d.lower() for d in hist.deleted_defs}
            if norm_sym not in deleted_low:
                continue
            if deletion_event is None:
                deletion_event = hist
            rename_match = _pick_rename_target(sym, hist, symbol_index)
            if rename_match is not None:
                added, target = rename_match
                short_sha = hist.commit_sha[:7]
                events.append(
                    {
                        "timestamp_sec": mention.timestamp_sec,
                        "source_channel": mention.source_channel,
                        "video_symbol": sym,
                        "video_file_hint": mention.video_file_hint,
                        "drift_status": "RENAMED_OR_MOVED",
                        "current_chunk_id": target["id"],
                        "commit_sha": hist.commit_sha,
                        "commit_date": hist.commit_date,
                        "explanation": (
                            f"Renamed from '{sym}' to '{added}' in '{target['locator']}' "
                            f"(commit {short_sha})."
                        ),
                    }
                )
                matched_rename = True
                break

        if matched_rename:
            continue

        if deletion_event is not None:
            short_sha = deletion_event.commit_sha[:7]
            events.append(
                {
                    "timestamp_sec": mention.timestamp_sec,
                    "source_channel": mention.source_channel,
                    "video_symbol": sym,
                    "video_file_hint": mention.video_file_hint,
                    "drift_status": "REMOVED",
                    "current_chunk_id": None,
                    "commit_sha": deletion_event.commit_sha,
                    "commit_date": deletion_event.commit_date,
                    "explanation": (
                        f"Symbol '{sym}' was removed in commit {short_sha} "
                        f"({deletion_event.subject})."
                    ),
                }
            )
        elif mention.source_channel == "visual_ocr":
            events.append(
                {
                    "timestamp_sec": mention.timestamp_sec,
                    "source_channel": mention.source_channel,
                    "video_symbol": sym,
                    "video_file_hint": mention.video_file_hint,
                    "drift_status": "REMOVED",
                    "current_chunk_id": None,
                    "commit_sha": None,
                    "commit_date": None,
                    "explanation": (
                        f"Symbol '{sym}' appeared on screen at {mention.timestamp_sec:.1f}s "
                        "but is absent from repository HEAD."
                    ),
                }
            )

    return events
