"""Unified Companion Source Adapters (PDF & GitHub AST)."""

from backend.pipeline.adapters.base import (
    CompanionExtractionResult,
    CompanionIngestionError,
    CompanionLimitExceededError,
    CompanionSourceAdapter,
    NormalizedCompanionChunk,
    safe_rmtree,
)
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
