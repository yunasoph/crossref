"""Unified Companion Source Adapters (PDF & GitHub AST)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backend.pipeline.adapters.base import (
    CompanionExtractionResult,
    CompanionIngestionError,
    CompanionLimitExceededError,
    CompanionSourceAdapter,
    NormalizedCompanionChunk,
    safe_rmtree,
)

if TYPE_CHECKING:
    from backend.pipeline.adapters.github_adapter import GitHubASTAdapter
    from backend.pipeline.adapters.pdf_adapter import PDFLayoutAdapter

__all__ = [
    "CompanionExtractionResult",
    "CompanionIngestionError",
    "CompanionLimitExceededError",
    "CompanionSourceAdapter",
    "GitHubASTAdapter",
    "NormalizedCompanionChunk",
    "PDFLayoutAdapter",
    "safe_rmtree",
]


def __getattr__(name: str) -> Any:
    if name == "GitHubASTAdapter":
        from backend.pipeline.adapters.github_adapter import GitHubASTAdapter

        return GitHubASTAdapter
    if name == "PDFLayoutAdapter":
        from backend.pipeline.adapters.pdf_adapter import PDFLayoutAdapter

        return PDFLayoutAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
