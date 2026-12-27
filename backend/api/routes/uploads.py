"""Cloudflare R2 direct upload presigning endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.api.deps import get_presigner
from backend.schemas import PresignUploadRequest, PresignUploadResponse
from backend.storage.r2 import (
    R2NotConfiguredError,
    R2Presigner,
    UploadSizeLimitError,
    UploadValidationError,
)

router = APIRouter(prefix="/uploads", tags=["uploads"])


@router.post("/presign", response_model=PresignUploadResponse)
async def presign_upload(
    payload: PresignUploadRequest,
    presigner: R2Presigner = Depends(get_presigner),  # noqa: B008
) -> PresignUploadResponse:
    """Validate MIME type and size cap, then issue a short-lived R2 PUT URL."""
    try:
        signed = presigner.create_presigned_put(
            filename=payload.filename,
            content_type=payload.content_type,
            upload_kind=payload.upload_kind,
            file_size_bytes=payload.file_size_bytes,
        )
    except UploadValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except UploadSizeLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except R2NotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return PresignUploadResponse(
        upload_url=signed.upload_url,
        object_key=signed.object_key,
        public_url=signed.public_url,
        upload_kind=signed.upload_kind,
        content_type=signed.content_type,
        max_bytes=signed.max_bytes,
        expires_in_sec=signed.expires_in_sec,
        required_headers=signed.required_headers,
    )
