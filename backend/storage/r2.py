"""Backward-compatible re-exports from backend.storage.s3."""

from backend.storage.s3 import (
    PDF_MIME_TYPES,
    VIDEO_MIME_TYPES,
    PresignedUpload,
    S3ObjectStorage,
    StorageNotConfiguredError,
    UploadKind,
    UploadSizeLimitError,
    UploadValidationError,
    resolve_upload_kind,
    sanitize_filename,
)

R2Presigner = S3ObjectStorage
R2NotConfiguredError = StorageNotConfiguredError

__all__ = [
    "PDF_MIME_TYPES",
    "VIDEO_MIME_TYPES",
    "PresignedUpload",
    "R2NotConfiguredError",
    "R2Presigner",
    "S3ObjectStorage",
    "StorageNotConfiguredError",
    "UploadKind",
    "UploadSizeLimitError",
    "UploadValidationError",
    "resolve_upload_kind",
    "sanitize_filename",
]
