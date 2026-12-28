"""Shared interface and normalized chunk schema for all companion sources."""

from __future__ import annotations

import os
import shutil
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import UUID

CompanionSourceType = Literal["pdf", "github"]


class CompanionIngestionError(RuntimeError):
    """Raised when downloading, cloning, or parsing a companion source fails."""


class CompanionLimitExceededError(ValueError):
    """Raised when a companion source exceeds Section 6 size or page guardrails."""


@dataclass(frozen=True)
class NormalizedCompanionChunk:
    """Unified representation stored inside companion_chunks."""

    source_type: CompanionSourceType
    locator: str
    title_or_symbol: str | None
    chunk_type: str
    start_pos: int
    end_pos: int
    content: str
    preview_image_url: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_embedding_text(self) -> str:
        """Build compact text input for BAAI/bge-base-en-v1.5 embedding."""
        parts: list[str] = [self.locator]
        if self.title_or_symbol:
            parts.append(self.title_or_symbol)
        body = self.content.strip()
        if body:
            parts.append(body[:2000])
        return "\n".join(parts)


@dataclass
class CompanionExtractionResult:
    """Output produced by a CompanionSourceAdapter."""

    source_type: CompanionSourceType
    chunks: list[NormalizedCompanionChunk]
    source_metadata: dict[str, Any] = field(default_factory=dict)
    full_files: dict[str, str] = field(default_factory=dict)
    repo_dir: Path | None = None


class CompanionSourceAdapter(Protocol):
    """Adapter contract normalizing PDFs and GitHub repositories into companion chunks."""

    def extract(
        self,
        *,
        workspace_id: UUID,
        source_id: UUID,
        source_url: str,
        work_dir: Path,
    ) -> CompanionExtractionResult: ...


def _on_rm_error(func: Callable[[str], Any], path: str, _exc_info: object) -> None:
    """Clear read-only bits on Windows .git pack files before deleting."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def safe_rmtree(path: Path) -> None:
    """Remove a directory tree reliably on Windows (including read-only .git objects)."""
    if not path.exists():
        return
    shutil.rmtree(path, onerror=_on_rm_error)
