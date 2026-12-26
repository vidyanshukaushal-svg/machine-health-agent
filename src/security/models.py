"""Immutable security, authentication, and session models (Phase 3C.1)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

DEFAULT_SITE_ID = "default"
_SITE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def normalize_site_id(site_id: str | None) -> str:
    """Validate and normalize a factory/site identifier."""
    if not isinstance(site_id, str) or not site_id.strip():
        raise ValueError("site_id must be a non-empty string.")
    norm = site_id.strip().lower()
    if not _SITE_ID_RE.match(norm):
        raise ValueError(
            "site_id must be 1-64 lowercase alphanumeric, '_' or '-' characters starting with alphanumeric."
        )
    return norm


class Role(str, Enum):
    """Supported RBAC roles in order of increasing privilege."""

    VIEWER = "viewer"
    OPERATOR = "operator"
    ADMINISTRATOR = "administrator"


class AuthenticationError(RuntimeError):
    """Raised when authentication or session validation fails."""


class AccountLockedError(AuthenticationError):
    """Raised when an account is temporarily locked due to brute-force protection."""


class AuthorizationError(PermissionError):
    """Raised when an authenticated user lacks required RBAC permission."""


class PasswordPolicyError(ValueError):
    """Raised when a password violates local password policy requirements."""


@dataclass(frozen=True)
class SiteRecord:
    """Immutable factory/site identity record."""

    site_id: str
    display_name: str
    is_active: bool
    created_at_utc: str


@dataclass(frozen=True)
class UserRecord:
    """Safe immutable user representation (never holds password_hash)."""

    user_id: str
    username: str
    role: Role
    is_active: bool
    failed_login_attempts: int
    locked_until_utc: str | None
    must_change_password: bool
    created_at_utc: str
    updated_at_utc: str


@dataclass(frozen=True)
class AuthContext:
    """Server-validated authentication context bound to an active session."""

    user_id: str
    username: str
    role: Role
    session_id: str
    must_change_password: bool = False


@dataclass(frozen=True)
class AuthenticatedSession:
    """Immutable metadata for a persisted session (never holds plaintext token)."""

    session_id: str
    user_id: str
    issued_at_utc: str
    expires_at_utc: str
    last_seen_utc: str
    revoked_at_utc: str | None = None


@dataclass(frozen=True)
class LoginResult:
    """Structured outcome of an authentication attempt."""

    success: bool
    session_secret: str | None
    auth_context: AuthContext | None
    error_message: str | None = None
