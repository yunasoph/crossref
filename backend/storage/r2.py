"""Cloudflare R2 S3-compatible presigned PUT URL generator."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

import boto3
from botocore.config import Config

from backend.config import Settings

UploadKind = Literal["video", "pdf"]

VIDEO_MIME_TYPES = frozenset(
    {
        "video/mp4",
        "video/webm",
        "video/quicktime",
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/x-wav",
    }
)
PDF_MIME_TYPES = frozenset({"application/pdf"})

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class R2NotConfiguredError(RuntimeError):
    """Raised when R2 credentials are missing or still placeholders."""


class UploadValidationError(ValueError):
    """Raised when upload kind or MIME type violates allowlist rules."""


class UploadSizeLimitError(ValueError):
    """Raised when declared file size exceeds Section 6 guardrails."""


@dataclass(frozen=True)
class PresignedUpload:
    upload_url: str
    object_key: str
    public_url: str
    upload_kind: UploadKind
    content_type: str
    max_bytes: int
    expires_in_sec: int
    required_headers: dict[str, str]


def sanitize_filename(raw_name: str) -> str:
    """Strip directory traversal segments and unsafe characters."""
    basename = posixpath.basename(raw_name.replace("\\", "/")).strip()
    cleaned = _SAFE_FILENAME_RE.sub("-", basename).strip(".-")
    if not cleaned:
        return "upload.bin"
    if len(cleaned) > 120:
        stem, dot, ext = cleaned.rpartition(".")
        if dot and ext and len(ext) <= 10:
            return f"{stem[: 119 - len(ext)]}.{ext}"
        return cleaned[:120]
    return cleaned


def resolve_upload_kind(content_type: str, declared_kind: UploadKind | None) -> UploadKind:
    """Validate MIME type against allowlist and reconcile with declared upload_kind."""
    normalized = content_type.strip().lower().split(";", 1)[0]
    if normalized in VIDEO_MIME_TYPES:
        inferred: UploadKind = "video"
    elif normalized in PDF_MIME_TYPES:
        inferred = "pdf"
    else:
        allowed = ", ".join(sorted(VIDEO_MIME_TYPES | PDF_MIME_TYPES))
        raise UploadValidationError(
            f"Unsupported content_type '{normalized}'. Allowed types: {allowed}."
        )

    if declared_kind is not None and declared_kind != inferred:
        raise UploadValidationError(
            f"content_type '{normalized}' does not match upload_kind '{declared_kind}'."
        )
    return inferred


class R2Presigner:
    """Generates short-lived SigV4 presigned PUT URLs for Cloudflare R2."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: object | None = None

    def _get_client(self) -> object:
        if not self._settings.r2_configured:
            raise R2NotConfiguredError(
                "Cloudflare R2 credentials are not configured in the environment."
            )
        if self._client is None:
            endpoint_url = f"https://{self._settings.r2_account_id}.r2.cloudflarestorage.com"
            self._client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=self._settings.r2_access_key_id,
                aws_secret_access_key=self._settings.r2_secret_access_key,
                region_name="auto",
                config=Config(signature_version="s3v4"),
            )
        return self._client

    def create_presigned_put(
        self,
        *,
        filename: str,
        content_type: str,
        upload_kind: UploadKind | None = None,
        file_size_bytes: int | None = None,
    ) -> PresignedUpload:
        """Validate upload metadata and sign a direct R2 PUT URL."""
        normalized_mime = content_type.strip().lower().split(";", 1)[0]
        resolved_kind = resolve_upload_kind(normalized_mime, upload_kind)
        max_bytes = (
            self._settings.max_pdf_upload_bytes
            if resolved_kind == "pdf"
            else self._settings.max_video_upload_bytes
        )

        if file_size_bytes is not None and file_size_bytes > max_bytes:
            raise UploadSizeLimitError(
                f"File size {file_size_bytes} bytes exceeds the {max_bytes}-byte limit "
                f"for {resolved_kind} uploads."
            )

        client = self._get_client()
        safe_name = sanitize_filename(filename)
        object_key = f"uploads/{resolved_kind}/{uuid4().hex[:12]}-{safe_name}"
        expires_in = self._settings.r2_presign_expires_sec

        upload_url: str = client.generate_presigned_url(  # type: ignore[attr-defined]
            ClientMethod="put_object",
            Params={
                "Bucket": self._settings.r2_bucket_name,
                "Key": object_key,
                "ContentType": normalized_mime,
            },
            ExpiresIn=expires_in,
        )

        public_base = self._settings.r2_public_base_url.strip().rstrip("/")
        if public_base:
            public_url = f"{public_base}/{object_key}"
        else:
            public_url = (
                f"https://{self._settings.r2_account_id}.r2.cloudflarestorage.com/"
                f"{self._settings.r2_bucket_name}/{object_key}"
            )

        return PresignedUpload(
            upload_url=upload_url,
            object_key=object_key,
            public_url=public_url,
            upload_kind=resolved_kind,
            content_type=normalized_mime,
            max_bytes=max_bytes,
            expires_in_sec=expires_in,
            required_headers={"Content-Type": normalized_mime},
        )
