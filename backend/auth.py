"""Password hashing and opaque session token utilities using Python stdlib."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_MIN_PASSWORD_LEN = 8
_MAX_PASSWORD_LEN = 128


def normalize_email(email: str) -> str:
    """Trim, lowercase, and validate a basic email address."""
    cleaned = email.strip().lower()
    if not cleaned or len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please enter a valid email address.")
    return cleaned


def hash_password(password: str) -> str:
    """Hash a password with scrypt and a random 128-bit salt."""
    if len(password) < _MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {_MIN_PASSWORD_LEN} characters long.")
    if len(password) > _MAX_PASSWORD_LEN:
        raise ValueError(f"Password must be at most {_MAX_PASSWORD_LEN} characters long.")
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${dk.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    """Verify a plaintext password against a stored scrypt digest in constant time."""
    if not password or not encoded:
        return False
    parts = encoded.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n = int(parts[1])
        r = int(parts[2])
        p = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected_dk = bytes.fromhex(parts[5])
    except ValueError:
        return False
    try:
        actual_dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected_dk),
        )
    except ValueError:
        return False
    return hmac.compare_digest(actual_dk, expected_dk)


def generate_session_token() -> tuple[str, str]:
    """Generate a high-entropy bearer token and its SHA-256 storage hash."""
    raw = "crs_" + secrets.token_urlsafe(32)
    return raw, hash_session_token(raw)


def hash_session_token(raw_token: str) -> str:
    """Return the hex SHA-256 digest of a bearer session token."""
    return hashlib.sha256(raw_token.strip().encode("utf-8")).hexdigest()
