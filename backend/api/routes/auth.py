"""Optional user authentication routes (signup, login, session inspection, logout)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from backend.api.deps import (
    extract_bearer_token,
    get_app_settings,
    get_optional_current_user,
    get_repository,
    require_db_configured,
)
from backend.auth import (
    generate_session_token,
    hash_password,
    hash_session_token,
    normalize_email,
    verify_password,
)
from backend.config import Settings
from backend.db.repository import WorkspaceRepository
from backend.schemas import (
    AuthSessionResponse,
    AuthTokenResponse,
    AuthUserOut,
    SignInRequest,
    SignUpRequest,
)

router = APIRouter(
    prefix="/auth",
    tags=["auth"],
    dependencies=[Depends(require_db_configured)],
)


@router.post("/signup", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
async def signup(
    payload: SignUpRequest,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> AuthTokenResponse:
    """Create a user account and issue a bearer session token."""
    try:
        email = normalize_email(payload.email)
        pw_hash = hash_password(payload.password)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    display_name = payload.display_name.strip()
    if not display_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Display name is required.",
        )

    try:
        user_row = await repo.create_user(
            email=email,
            display_name=display_name,
            password_hash=pw_hash,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    raw_token, token_hash = generate_session_token()
    expires_at = datetime.now(UTC) + timedelta(days=max(1, settings.session_ttl_days))
    await repo.create_user_session(
        user_id=user_row["id"],
        token_hash=token_hash,
        expires_at=expires_at,
    )
    return AuthTokenResponse(
        token=raw_token,
        expires_at=expires_at,
        user=AuthUserOut.model_validate(user_row),
    )


@router.post("/login", response_model=AuthTokenResponse)
async def login(
    payload: SignInRequest,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
    settings: Settings = Depends(get_app_settings),  # noqa: B008
) -> AuthTokenResponse:
    """Authenticate an existing account and issue a bearer session token."""
    try:
        email = normalize_email(payload.email)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        ) from None

    user_row = await repo.get_user_by_email(email)
    if user_row is None or not verify_password(payload.password, str(user_row["password_hash"])):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    raw_token, token_hash = generate_session_token()
    expires_at = datetime.now(UTC) + timedelta(days=max(1, settings.session_ttl_days))
    await repo.create_user_session(
        user_id=user_row["id"],
        token_hash=token_hash,
        expires_at=expires_at,
    )
    return AuthTokenResponse(
        token=raw_token,
        expires_at=expires_at,
        user=AuthUserOut.model_validate(user_row),
    )


@router.get("/me", response_model=AuthSessionResponse)
async def get_current_session(
    current_user: dict[str, Any] | None = Depends(get_optional_current_user),  # noqa: B008
) -> AuthSessionResponse:
    """Inspect the active bearer session, returning authenticated=False for guests."""
    if current_user is None:
        return AuthSessionResponse(authenticated=False, user=None)
    return AuthSessionResponse(
        authenticated=True,
        user=AuthUserOut.model_validate(current_user),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    repo: WorkspaceRepository = Depends(get_repository),  # noqa: B008
) -> Response:
    """Revoke the caller's bearer session token if supplied."""
    token = extract_bearer_token(request)
    if token:
        await repo.delete_user_session(hash_session_token(token))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
