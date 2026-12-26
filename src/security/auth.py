"""Local scrypt authentication, session management, and lockout enforcement (Phase 3C.1)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import secrets
from typing import Any
import uuid

from src.security.models import (
    AuthContext,
    AuthenticationError,
    AuthorizationError,
    LoginResult,
    PasswordPolicyError,
    Role,
    SiteRecord,
    UserRecord,
    normalize_site_id,
)
from src.storage.repository import SecurityRepository

# Documented scrypt work factor (N=16384, r=8, p=1, dklen=64)
SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 64

MIN_PASSWORD_LENGTH = 12
MAX_FAILED_LOGIN_ATTEMPTS = 5
LOCKOUT_DURATION = timedelta(minutes=15)
MAX_SESSION_LIFETIME = timedelta(hours=8)
SESSION_INACTIVITY_TIMEOUT = timedelta(minutes=30)

GENERIC_LOGIN_FAILURE = "Invalid username or password."


def normalize_username(username: str) -> str:
    if not isinstance(username, str) or not username.strip():
        raise ValueError("Username must be a non-empty string.")
    norm = username.strip().lower()
    if len(norm) < 3 or len(norm) > 64:
        raise ValueError("Username must be between 3 and 64 characters.")
    return norm


def validate_password_policy(password: str, username: str) -> None:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    if password.strip().lower() == normalize_username(username):
        raise PasswordPolicyError("Password cannot equal the username.")


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    """Hash a password with stdlib hashlib.scrypt and a unique per-user 16-byte random salt."""
    if not isinstance(password, str) or not password:
        raise PasswordPolicyError("Password must be a non-empty string.")
    effective_salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=effective_salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${effective_salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a stored scrypt hash."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n_val = int(parts[1])
        r_val = int(parts[2])
        p_val = int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
    except (ValueError, TypeError):
        return False
    actual = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n_val,
        r=r_val,
        p=p_val,
        dklen=len(expected),
    )
    return hmac.compare_digest(actual, expected)


def hash_session_secret(session_secret: str) -> str:
    """Return SHA-256 hex digest of an opaque session secret (never store plaintext tokens)."""
    return hashlib.sha256(session_secret.encode("utf-8")).hexdigest()


def _parse_utc(iso_str: str | None) -> datetime | None:
    if not iso_str:
        return None
    text = iso_str.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _now_utc(now_utc: datetime | None = None) -> datetime:
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class AuthService:
    """Backend-agnostic local authentication & session lifecycle service."""

    def __init__(self, repository: SecurityRepository) -> None:
        if not isinstance(repository, SecurityRepository):
            raise TypeError("repository must implement SecurityRepository.")
        self._repo = repository

    @staticmethod
    def _dict_to_user(row: dict[str, Any]) -> UserRecord:
        return UserRecord(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            role=Role(str(row["role"])),
            is_active=bool(row["is_active"]),
            failed_login_attempts=int(row["failed_login_attempts"]),
            locked_until_utc=row["locked_until_utc"],
            must_change_password=bool(row["must_change_password"]),
            created_at_utc=str(row["created_at_utc"]),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    def has_active_administrator(self) -> bool:
        return self._repo.has_active_administrator()

    def bootstrap_initial_admin(
        self,
        username: str,
        password: str,
        *,
        now_utc: datetime | None = None,
    ) -> UserRecord:
        """Create the initial administrator ONLY when no active administrator exists."""
        norm_user = normalize_username(username)
        validate_password_policy(password, norm_user)
        pw_hash = hash_password(password)
        now_iso = _now_utc(now_utc).isoformat()
        uid = str(uuid.uuid4())
        try:
            row = self._repo.bootstrap_initial_admin_tx(
                user_id=uid,
                username=norm_user,
                password_hash=pw_hash,
                now_iso=now_iso,
            )
            return self._dict_to_user(row)
        except PermissionError as exc:
            raise AuthenticationError(str(exc)) from exc

    def _authorize_admin_actor(
        self,
        actor_session_secret: str | None,
        permission: str,
        *,
        now_utc: datetime | None = None,
    ) -> AuthContext:
        from src.security.audit_log import AuditLogService
        from src.security.rbac import authorize_live_session

        return authorize_live_session(
            self,
            actor_session_secret,
            permission,
            now_utc=now_utc,
            audit_service=AuditLogService(self._repo),
            resource_type="user_admin",
        )

    def list_users(
        self,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> list[UserRecord]:
        self._authorize_admin_actor(actor_session_secret, "manage_users", now_utc=now_utc)
        return [self._dict_to_user(r) for r in self._repo.list_users()]

    def create_user(
        self,
        username: str,
        password: str,
        role: Role | str,
        *,
        must_change_password: bool = False,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> UserRecord:
        actor = self._authorize_admin_actor(actor_session_secret, "manage_users", now_utc=now_utc)
        norm_user = normalize_username(username)
        validate_password_policy(password, norm_user)
        eff_role = role if isinstance(role, Role) else Role(str(role).strip().lower())
        pw_hash = hash_password(password)
        now_iso = _now_utc(now_utc).isoformat()
        uid = str(uuid.uuid4())
        row = self._repo.create_user_tx(
            user_id=uid,
            username=norm_user,
            password_hash=pw_hash,
            role=eff_role.value,
            must_change_password=must_change_password,
            now_iso=now_iso,
            actor_user_id=actor.user_id if actor else None,
            actor_username=actor.username if actor else None,
            actor_role=actor.role.value if actor else None,
        )
        return self._dict_to_user(row)

    def login(
        self,
        username: str,
        password: str,
        *,
        now_utc: datetime | None = None,
    ) -> LoginResult:
        """Authenticate username + password with brute-force lockout & generic failure messages."""
        now_dt = _now_utc(now_utc)
        now_iso = now_dt.isoformat()
        try:
            norm_user = normalize_username(username)
        except ValueError:
            return LoginResult(False, None, None, GENERIC_LOGIN_FAILURE)

        row = self._repo.get_user_by_username(norm_user)
        if row is None:
            self._repo.record_login_failure_tx(
                user_id=None,
                username=norm_user,
                role=None,
                attempts=None,
                locked_until_utc=None,
                now_iso=now_iso,
                reason="unknown_user",
            )
            return LoginResult(False, None, None, GENERIC_LOGIN_FAILURE)

        uid = str(row["user_id"])
        role_str = str(row["role"])
        is_active = bool(row["is_active"])
        locked_until = _parse_utc(row["locked_until_utc"])

        if not is_active or (locked_until is not None and now_dt < locked_until):
            self._repo.record_login_failure_tx(
                user_id=uid,
                username=norm_user,
                role=role_str,
                attempts=None,
                locked_until_utc=None,
                now_iso=now_iso,
                reason="disabled_or_locked",
            )
            return LoginResult(False, None, None, GENERIC_LOGIN_FAILURE)

        if not verify_password(password, str(row["password_hash"])):
            attempts = int(row["failed_login_attempts"]) + 1
            new_lock = (
                (now_dt + LOCKOUT_DURATION).isoformat()
                if attempts >= MAX_FAILED_LOGIN_ATTEMPTS
                else None
            )
            self._repo.record_login_failure_tx(
                user_id=uid,
                username=norm_user,
                role=role_str,
                attempts=attempts,
                locked_until_utc=new_lock,
                now_iso=now_iso,
                reason="bad_password",
            )
            return LoginResult(False, None, None, GENERIC_LOGIN_FAILURE)

        session_secret = secrets.token_urlsafe(32)
        token_hash = hash_session_secret(session_secret)
        session_id = str(uuid.uuid4())
        expires_iso = (now_dt + MAX_SESSION_LIFETIME).isoformat()
        self._repo.create_auth_session_tx(
            session_id=session_id,
            token_hash=token_hash,
            user_id=uid,
            username=norm_user,
            role=role_str,
            now_iso=now_iso,
            expires_iso=expires_iso,
        )
        return LoginResult(
            success=True,
            session_secret=session_secret,
            auth_context=AuthContext(
                user_id=uid,
                username=norm_user,
                role=Role(role_str),
                session_id=session_id,
                must_change_password=bool(row["must_change_password"]),
            ),
        )

    def validate_session(
        self,
        session_secret: str | None,
        *,
        now_utc: datetime | None = None,
        touch: bool = True,
    ) -> AuthContext:
        """Revalidate session secret against SecurityRepository on every sensitive operation."""
        if not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Missing or empty session token.")
        now_dt = _now_utc(now_utc)
        now_iso = now_dt.isoformat()
        thash = hash_session_secret(session_secret)

        row = self._repo.get_session_with_user(thash)
        if row is None:
            raise AuthenticationError("Invalid session.")
        if row["revoked_at_utc"] is not None:
            raise AuthenticationError("Session has been revoked.")
        if not bool(row["is_active"]):
            raise AuthenticationError("User account is disabled.")

        expires_dt = _parse_utc(str(row["expires_at_utc"]))
        last_seen_dt = _parse_utc(str(row["last_seen_utc"]))
        if expires_dt is None or now_dt >= expires_dt:
            raise AuthenticationError("Session maximum lifetime expired.")
        if last_seen_dt is None or (now_dt - last_seen_dt) >= SESSION_INACTIVITY_TIMEOUT:
            raise AuthenticationError("Session expired due to inactivity.")

        if touch:
            self._repo.touch_auth_session(str(row["session_id"]), now_iso)

        return AuthContext(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            role=Role(str(row["role"])),
            session_id=str(row["session_id"]),
            must_change_password=bool(row["must_change_password"]),
        )

    def logout(self, session_secret: str | None, *, now_utc: datetime | None = None) -> None:
        if not isinstance(session_secret, str) or not session_secret.strip():
            return
        now_iso = _now_utc(now_utc).isoformat()
        thash = hash_session_secret(session_secret)
        self._repo.revoke_session_tx(thash, now_iso)

    def disable_user(
        self,
        user_id: str,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        actor = self._authorize_admin_actor(actor_session_secret, "manage_users", now_utc=now_utc)
        now_iso = _now_utc(now_utc).isoformat()
        try:
            self._repo.disable_user_tx(
                user_id=user_id,
                now_iso=now_iso,
                actor_user_id=actor.user_id if actor else None,
                actor_username=actor.username if actor else None,
                actor_role=actor.role.value if actor else None,
            )
        except LookupError as exc:
            raise AuthenticationError(str(exc)) from exc
        except PermissionError as exc:
            raise AuthorizationError(str(exc)) from exc

    def set_user_role(
        self,
        user_id: str,
        new_role: Role | str,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> UserRecord:
        actor = self._authorize_admin_actor(actor_session_secret, "assign_roles", now_utc=now_utc)
        eff_role = new_role if isinstance(new_role, Role) else Role(str(new_role).strip().lower())
        now_iso = _now_utc(now_utc).isoformat()
        try:
            row = self._repo.set_user_role_tx(
                user_id=user_id,
                new_role=eff_role.value,
                now_iso=now_iso,
                actor_user_id=actor.user_id if actor else None,
                actor_username=actor.username if actor else None,
                actor_role=actor.role.value if actor else None,
            )
            return self._dict_to_user(row)
        except LookupError as exc:
            raise AuthenticationError(str(exc)) from exc
        except PermissionError as exc:
            raise AuthorizationError(str(exc)) from exc

    def change_password(
        self,
        user_id: str,
        current_password: str,
        new_password: str,
        *,
        now_utc: datetime | None = None,
    ) -> None:
        now_iso = _now_utc(now_utc).isoformat()
        row = self._repo.get_user_by_id(user_id)
        if row is None or not verify_password(current_password, str(row["password_hash"])):
            raise AuthenticationError("Current password verification failed.")
        validate_password_policy(new_password, str(row["username"]))
        new_hash = hash_password(new_password)
        self._repo.update_user_password_tx(
            user_id=user_id,
            new_password_hash=new_hash,
            must_change_password=False,
            reset_lockout=False,
            now_iso=now_iso,
        )

    def admin_reset_password(
        self,
        user_id: str,
        temporary_password: str,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        actor = self._authorize_admin_actor(actor_session_secret, "recover_account", now_utc=now_utc)
        now_iso = _now_utc(now_utc).isoformat()
        row = self._repo.get_user_by_id(user_id)
        if row is None:
            raise AuthenticationError("Target user not found.")
        validate_password_policy(temporary_password, str(row["username"]))
        new_hash = hash_password(temporary_password)
        self._repo.update_user_password_tx(
            user_id=user_id,
            new_password_hash=new_hash,
            must_change_password=True,
            reset_lockout=True,
            now_iso=now_iso,
            audit_action="PASSWORD_RESET",
            actor_user_id=actor.user_id if actor else None,
            actor_username=actor.username if actor else None,
            actor_role=actor.role.value if actor else None,
        )

    @staticmethod
    def _dict_to_site(row: dict[str, Any]) -> SiteRecord:
        return SiteRecord(
            site_id=str(row["site_id"]),
            display_name=str(row["display_name"]),
            is_active=bool(row["is_active"]),
            created_at_utc=str(row["created_at_utc"]),
        )

    def list_authorized_sites(
        self,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> list[SiteRecord]:
        """List active sites that the authenticated live user is authorized to access."""
        ctx = self.validate_session(actor_session_secret, now_utc=now_utc, touch=True)
        return [self._dict_to_site(r) for r in self._repo.list_user_sites(ctx.user_id)]

    def list_all_sites(
        self,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> list[SiteRecord]:
        """List all sites (Administrator manage_sites only)."""
        self._authorize_admin_actor(actor_session_secret, "manage_sites", now_utc=now_utc)
        return [self._dict_to_site(r) for r in self._repo.list_sites()]

    def create_site(
        self,
        site_id: str,
        display_name: str,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> SiteRecord:
        """Create a new factory site without automatically granting access to existing users."""
        actor = self._authorize_admin_actor(actor_session_secret, "manage_sites", now_utc=now_utc)
        norm_site = normalize_site_id(site_id)
        if not isinstance(display_name, str) or not display_name.strip():
            raise ValueError("display_name must be a non-empty string.")
        now_iso = _now_utc(now_utc).isoformat()
        row = self._repo.create_site_tx(
            site_id=norm_site,
            display_name=display_name.strip(),
            now_iso=now_iso,
            actor_user_id=actor.user_id,
            actor_username=actor.username,
            actor_role=actor.role.value,
        )
        return self._dict_to_site(row)

    def grant_site_access(
        self,
        user_id: str,
        site_id: str,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        """Explicitly grant a user access to a site (Administrator manage_sites only)."""
        actor = self._authorize_admin_actor(actor_session_secret, "manage_sites", now_utc=now_utc)
        norm_site = normalize_site_id(site_id)
        now_iso = _now_utc(now_utc).isoformat()
        try:
            self._repo.grant_user_site_access_tx(
                user_id=user_id,
                site_id=norm_site,
                now_iso=now_iso,
                actor_user_id=actor.user_id,
                actor_username=actor.username,
                actor_role=actor.role.value,
            )
        except LookupError as exc:
            raise AuthenticationError(str(exc)) from exc

    def revoke_site_access(
        self,
        user_id: str,
        site_id: str,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        """Explicitly revoke a user's access to a site (Administrator manage_sites only)."""
        actor = self._authorize_admin_actor(actor_session_secret, "manage_sites", now_utc=now_utc)
        norm_site = normalize_site_id(site_id)
        now_iso = _now_utc(now_utc).isoformat()
        try:
            self._repo.revoke_user_site_access_tx(
                user_id=user_id,
                site_id=norm_site,
                now_iso=now_iso,
                actor_user_id=actor.user_id,
                actor_username=actor.username,
                actor_role=actor.role.value,
            )
        except LookupError as exc:
            raise AuthenticationError(str(exc)) from exc

    def list_user_site_ids(
        self,
        user_id: str,
        *,
        actor_session_secret: str | None = None,
        now_utc: datetime | None = None,
    ) -> list[str]:
        """List site IDs assigned to a user (Administrator manage_users/manage_sites only)."""
        self._authorize_admin_actor(actor_session_secret, "manage_users", now_utc=now_utc)
        return [str(r["site_id"]) for r in self._repo.list_user_sites(user_id)]
