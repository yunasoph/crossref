"""Cloudflare R2 S3-compatible presigned PUT URL generator and object storage helper."""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from uuid import uuid4

import boto3
import httpx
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
    """Generates SigV4 presigned PUT URLs and handles staged object I/O for Cloudflare R2."""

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

    def public_url_for_key(self, object_key: str) -> str:
        """Resolve a public or endpoint URL for an R2 object key."""
        normalized = object_key.lstrip("/")
        public_base = self._settings.r2_public_base_url.strip().rstrip("/")
        if public_base:
            return f"{public_base}/{normalized}"
        return (
            f"https://{self._settings.r2_account_id}.r2.cloudflarestorage.com/"
            f"{self._settings.r2_bucket_name}/{normalized}"
        )

    def _extract_object_key(self, source: str) -> str | None:
        cleaned = source.strip()
        if not cleaned:
            return None
        if cleaned.startswith("r2://"):
            remainder = cleaned[len("r2://") :]
            bucket_prefix = f"{self._settings.r2_bucket_name}/"
            if remainder.startswith(bucket_prefix):
                return remainder[len(bucket_prefix) :].lstrip("/")
            return remainder.lstrip("/")
        if cleaned.startswith(("uploads/", "staging/")):
            return cleaned.lstrip("/")

        public_base = self._settings.r2_public_base_url.strip().rstrip("/")
        if public_base and cleaned.startswith(f"{public_base}/"):
            return cleaned[len(public_base) + 1 :].split("?", 1)[0].lstrip("/")

        if self._settings.r2_account_id.strip():
            endpoint_prefix = (
                f"https://{self._settings.r2_account_id}.r2.cloudflarestorage.com/"
                f"{self._settings.r2_bucket_name}/"
            )
            if cleaned.startswith(endpoint_prefix):
                return cleaned[len(endpoint_prefix) :].split("?", 1)[0].lstrip("/")

        return None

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

        return PresignedUpload(
            upload_url=upload_url,
            object_key=object_key,
            public_url=self.public_url_for_key(object_key),
            upload_kind=resolved_kind,
            content_type=normalized_mime,
            max_bytes=max_bytes,
            expires_in_sec=expires_in,
            required_headers={"Content-Type": normalized_mime},
        )

    def upload_file(
        self,
        local_path: Path,
        object_key: str,
        content_type: str = "audio/mpeg",
    ) -> str:
        """Upload a local file into the R2 bucket and return its object key."""
        client = self._get_client()
        normalized_key = object_key.lstrip("/")
        client.upload_file(  # type: ignore[attr-defined]
            str(local_path),
            self._settings.r2_bucket_name,
            normalized_key,
            ExtraArgs={"ContentType": content_type},
        )
        return normalized_key

    def download_to_path(self, source: str, destination: Path) -> Path:
        """Download an R2 object key or HTTP(S) URL to a local file path."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        object_key = self._extract_object_key(source)

        if object_key is not None and self._settings.r2_configured:
            client = self._get_client()
            client.download_file(  # type: ignore[attr-defined]
                self._settings.r2_bucket_name,
                object_key,
                str(destination),
            )
            return destination

        parsed = urlparse(source)
        if parsed.scheme in {"http", "https"}:
            with httpx.stream("GET", source, follow_redirects=True, timeout=180.0) as response:
                response.raise_for_status()
                with destination.open("wb") as fh:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
            return destination

        raise R2NotConfiguredError(
            f"Cannot download '{source}': R2 credentials are not configured and URL is not HTTP(S)."
        )

    def delete_prefix(self, prefix: str) -> int:
        """Delete all staged R2 objects matching the given prefix."""
        if not self._settings.r2_configured:
            return 0
        client = self._get_client()
        normalized_prefix = prefix.lstrip("/")
        deleted = 0
        continuation_token: str | None = None

        while True:
            kwargs: dict[str, str] = {
                "Bucket": self._settings.r2_bucket_name,
                "Prefix": normalized_prefix,
            }
            if continuation_token:
                kwargs["ContinuationToken"] = continuation_token
            listing: dict[str, object] = client.list_objects_v2(**kwargs)  # type: ignore[attr-defined]
            contents = listing.get("Contents")
            if isinstance(contents, list) and contents:
                keys = [
                    {"Key": str(item["Key"])}
                    for item in contents
                    if isinstance(item, dict) and "Key" in item
                ]
                if keys:
                    client.delete_objects(  # type: ignore[attr-defined]
                        Bucket=self._settings.r2_bucket_name,
                        Delete={"Objects": keys, "Quiet": True},
                    )
                    deleted += len(keys)

            is_truncated = bool(listing.get("IsTruncated"))
            token = listing.get("NextContinuationToken")
            if not is_truncated or not isinstance(token, str):
                break
            continuation_token = token

        return deleted
