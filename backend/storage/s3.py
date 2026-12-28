"""S3-compatible object storage client tuned for Neon Object Storage (path-style SigV4)."""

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


class StorageNotConfiguredError(RuntimeError):
    """Raised when object storage credentials are missing or still placeholders."""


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


class S3ObjectStorage:
    """Generates SigV4 path-style presigned URLs and manages staged object I/O."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: object | None = None

    def _get_client(self) -> object:
        if not self._settings.storage_configured:
            raise StorageNotConfiguredError(
                "Object storage credentials are not configured in the environment."
            )
        if self._client is None:
            self._client = boto3.client(
                "s3",
                endpoint_url=self._settings.s3_endpoint_url,
                aws_access_key_id=self._settings.s3_resolved_access_key_id,
                aws_secret_access_key=self._settings.s3_resolved_secret_access_key,
                region_name=self._settings.s3_resolved_region,
                config=Config(
                    signature_version="s3v4",
                    s3={"addressing_style": "path"},
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                ),
            )
        return self._client

    def public_url_for_key(self, object_key: str) -> str:
        """Resolve a direct path-style URL for an object key."""
        normalized = object_key.lstrip("/")
        public_base = self._settings.s3_resolved_public_base_url
        if public_base:
            return f"{public_base}/{normalized}"
        endpoint = self._settings.s3_endpoint_url
        bucket = self._settings.s3_resolved_bucket_name
        return f"{endpoint}/{bucket}/{normalized}"

    def _extract_object_key(self, source: str) -> str | None:
        cleaned = source.strip()
        if not cleaned:
            return None
        bucket = self._settings.s3_resolved_bucket_name
        for scheme in ("s3://", "r2://"):
            if cleaned.startswith(scheme):
                remainder = cleaned[len(scheme) :]
                bucket_prefix = f"{bucket}/"
                if remainder.startswith(bucket_prefix):
                    return remainder[len(bucket_prefix) :].lstrip("/")
                return remainder.lstrip("/")
        if cleaned.startswith(("uploads/", "staging/", "workspaces/")):
            return cleaned.lstrip("/")

        public_base = self._settings.s3_resolved_public_base_url
        if public_base and cleaned.startswith(f"{public_base}/"):
            return cleaned[len(public_base) + 1 :].split("?", 1)[0].lstrip("/")

        endpoint = self._settings.s3_endpoint_url
        if endpoint:
            endpoint_prefix = f"{endpoint}/{bucket}/"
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
        """Validate upload metadata and sign a direct presigned PUT URL."""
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
        expires_in = self._settings.s3_resolved_presign_expires_sec

        upload_url: str = client.generate_presigned_url(  # type: ignore[attr-defined]
            ClientMethod="put_object",
            Params={
                "Bucket": self._settings.s3_resolved_bucket_name,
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

    def create_presigned_get(
        self,
        object_key: str,
        expires_in_sec: int | None = None,
    ) -> str:
        """Sign a short-lived presigned GET URL for private bucket reads."""
        client = self._get_client()
        normalized_key = object_key.lstrip("/")
        expires_in = expires_in_sec or self._settings.s3_resolved_presign_expires_sec
        url: str = client.generate_presigned_url(  # type: ignore[attr-defined]
            ClientMethod="get_object",
            Params={
                "Bucket": self._settings.s3_resolved_bucket_name,
                "Key": normalized_key,
            },
            ExpiresIn=expires_in,
        )
        return url

    def resolve_read_url(self, stored_url: str) -> str:
        """Return a readable HTTP(S) URL for public or private bucket objects."""
        if not self._settings.storage_configured:
            return stored_url
        key = self._extract_object_key(stored_url)
        if key is None:
            return stored_url
        if self._settings.s3_sign_read_urls:
            return self.create_presigned_get(key)
        return self.public_url_for_key(key)

    def ensure_bucket_exists(self) -> bool:
        """Verify bucket exists, creating it if missing. Returns True if newly created."""
        from botocore.exceptions import ClientError

        client = self._get_client()
        bucket = self._settings.s3_resolved_bucket_name
        try:
            client.head_bucket(Bucket=bucket)  # type: ignore[attr-defined]
            return False
        except ClientError as exc:
            error_code = str(exc.response.get("Error", {}).get("Code", ""))
            if error_code in {"404", "NoSuchBucket", "NotFound"}:
                client.create_bucket(Bucket=bucket)  # type: ignore[attr-defined]
                return True
            raise

    def upload_file(
        self,
        local_path: Path,
        object_key: str,
        content_type: str = "audio/mpeg",
    ) -> str:
        """Upload a local file into the bucket and return its object key."""
        client = self._get_client()
        normalized_key = object_key.lstrip("/")
        client.upload_file(  # type: ignore[attr-defined]
            str(local_path),
            self._settings.s3_resolved_bucket_name,
            normalized_key,
            ExtraArgs={"ContentType": content_type},
        )
        return normalized_key

    def download_to_path(self, source: str, destination: Path) -> Path:
        """Download an object key or HTTP(S) URL to a local file path."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        object_key = self._extract_object_key(source)

        if object_key is not None and self._settings.storage_configured:
            client = self._get_client()
            client.download_file(  # type: ignore[attr-defined]
                self._settings.s3_resolved_bucket_name,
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

        raise StorageNotConfiguredError(
            f"Cannot download '{source}': object storage is not configured "
            "and URL is not HTTP(S)."
        )

    def delete_prefix(self, prefix: str) -> int:
        """Delete all staged objects matching the given prefix."""
        if not self._settings.storage_configured:
            return 0
        client = self._get_client()
        normalized_prefix = prefix.lstrip("/")
        deleted = 0
        continuation_token: str | None = None

        while True:
            kwargs: dict[str, str] = {
                "Bucket": self._settings.s3_resolved_bucket_name,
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
                        Bucket=self._settings.s3_resolved_bucket_name,
                        Delete={"Objects": keys, "Quiet": True},
                    )
                    deleted += len(keys)

            is_truncated = bool(listing.get("IsTruncated"))
            token = listing.get("NextContinuationToken")
            if not is_truncated or not isinstance(token, str):
                break
            continuation_token = token

        return deleted
