"""Centralized default-deny RBAC and live session authorization (Phase 3C.2)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING

from src.security.models import (
    AuthContext,
    AuthenticationError,
    AuthorizationError,
    Role,
    normalize_site_id,
)

if TYPE_CHECKING:
    from src.security.audit_log import AuditLogService
    from src.security.auth import AuthService


class Permission(str, Enum):
    """Explicit platform permissions enforced at backend service boundaries."""

    VIEW_DASHBOARD = "view_dashboard"
    VIEW_HISTORIAN = "view_historian"
    VIEW_REPORTS = "view_reports"
    PREPARE_SNAPSHOT = "prepare_snapshot"
    APPROVE_SNAPSHOT = "approve_snapshot"
    RUN_APPROVED_ANALYSIS = "run_approved_analysis"
    APPROVE_SOURCE_POLICY = "approve_source_policy"
    VIEW_AUDIT_LOG = "view_audit_log"
    MANAGE_USERS = "manage_users"
    ASSIGN_ROLES = "assign_roles"
    RECOVER_ACCOUNT = "recover_account"
    MANAGE_RETENTION = "manage_retention"
    MANAGE_BACKUP_RESTORE = "manage_backup_restore"
    MANAGE_SITES = "manage_sites"
    SUBMIT_FEEDBACK = "submit_feedback"
    REVIEW_FEEDBACK = "review_feedback"
    VIEW_GOVERNANCE = "view_governance"
    MANAGE_DATASETS = "manage_datasets"
    FREEZE_DATASET = "freeze_dataset"
    ARCHIVE_DATASET = "archive_dataset"


_VIEWER_PERMS = frozenset(
    {
        Permission.VIEW_DASHBOARD,
        Permission.VIEW_HISTORIAN,
        Permission.VIEW_REPORTS,
        Permission.VIEW_GOVERNANCE,
    }
)

_OPERATOR_PERMS = _VIEWER_PERMS | frozenset(
    {
        Permission.PREPARE_SNAPSHOT,
        Permission.APPROVE_SNAPSHOT,
        Permission.RUN_APPROVED_ANALYSIS,
        Permission.APPROVE_SOURCE_POLICY,
        Permission.SUBMIT_FEEDBACK,
        Permission.MANAGE_DATASETS,
    }
)

_ADMINISTRATOR_PERMS = _OPERATOR_PERMS | frozenset(
    {
        Permission.VIEW_AUDIT_LOG,
        Permission.MANAGE_USERS,
        Permission.ASSIGN_ROLES,
        Permission.RECOVER_ACCOUNT,
        Permission.MANAGE_RETENTION,
        Permission.MANAGE_BACKUP_RESTORE,
        Permission.MANAGE_SITES,
        Permission.REVIEW_FEEDBACK,
        Permission.FREEZE_DATASET,
        Permission.ARCHIVE_DATASET,
    }
)

ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.VIEWER: _VIEWER_PERMS,
    Role.OPERATOR: _OPERATOR_PERMS,
    Role.ADMINISTRATOR: _ADMINISTRATOR_PERMS,
}


def require_permission(
    auth_context: AuthContext | None,
    permission: Permission | str,
) -> AuthContext:
    """Enforce default-deny RBAC on an AuthContext. Raises AuthorizationError on denial."""
    if not isinstance(auth_context, AuthContext):
        raise AuthorizationError("Authentication required: missing or invalid AuthContext.")

    try:
        perm = permission if isinstance(permission, Permission) else Permission(str(permission).strip().lower())
    except ValueError as exc:
        raise AuthorizationError(f"Unknown permission denied: '{permission}'.") from exc

    if not isinstance(auth_context.role, Role) or auth_context.role not in ROLE_PERMISSIONS:
        raise AuthorizationError(f"Invalid role '{auth_context.role}'; access denied.")

    if perm not in ROLE_PERMISSIONS[auth_context.role]:
        raise AuthorizationError(
            f"Permission '{perm.value}' denied for role '{auth_context.role.value}'."
        )
    return auth_context


def authorize_live_session(
    auth_service: AuthService,
    session_secret: str | None,
    permission: Permission | str,
    *,
    now_utc: datetime | None = None,
    audit_service: AuditLogService | None = None,
    resource_type: str = "backend_operation",
    resource_id: str | None = None,
) -> AuthContext:
    """Revalidate session against SQLite (hash, expiry, active user, live role) then check RBAC."""
    ctx: AuthContext | None = None
    try:
        ctx = auth_service.validate_session(session_secret, now_utc=now_utc, touch=True)
        return require_permission(ctx, permission)
    except (AuthenticationError, AuthorizationError) as exc:
        if audit_service is not None:
            try:
                audit_service.record_event(
                    action="PERMISSION_DENIED",
                    resource_type=resource_type,
                    resource_id=resource_id,
                    outcome="DENIED",
                    actor_user_id=ctx.user_id if ctx is not None else None,
                    actor_username=ctx.username if ctx is not None else None,
                    actor_role=ctx.role.value if ctx is not None else None,
                    metadata={"permission": str(permission), "reason": str(exc)},
                )
            except Exception:
                pass
        raise


def authorize_site_access(
    auth_service: AuthService,
    session_secret: str | None,
    site_id: str | None,
    permission: Permission | str,
    *,
    now_utc: datetime | None = None,
    audit_service: AuditLogService | None = None,
    resource_type: str = "site_operation",
    resource_id: str | None = None,
) -> tuple[AuthContext, str]:
    """Validate live session, RBAC permission, active site, and persisted user_site_access."""
    ctx: AuthContext | None = None
    norm_site: str | None = None
    try:
        ctx = auth_service.validate_session(session_secret, now_utc=now_utc, touch=True)
        require_permission(ctx, permission)
        try:
            norm_site = normalize_site_id(site_id)
        except ValueError as exc:
            raise AuthorizationError("Invalid site identifier; access denied.") from exc

        site_row = auth_service._repo.get_site(norm_site)
        if site_row is None or not bool(site_row.get("is_active", False)):
            raise AuthorizationError(f"Access denied for site '{norm_site}'.")
        if not auth_service._repo.user_has_site_access(ctx.user_id, norm_site):
            raise AuthorizationError(f"User is not authorized for site '{norm_site}'.")
        return ctx, norm_site
    except (AuthenticationError, AuthorizationError) as exc:
        if audit_service is not None:
            try:
                audit_service.record_event(
                    action="PERMISSION_DENIED",
                    resource_type=resource_type,
                    resource_id=resource_id,
                    outcome="DENIED",
                    actor_user_id=ctx.user_id if ctx is not None else None,
                    actor_username=ctx.username if ctx is not None else None,
                    actor_role=ctx.role.value if ctx is not None else None,
                    site_id=norm_site,
                    metadata={
                        "permission": str(permission),
                        "site_id": str(norm_site or site_id or ""),
                        "reason": "site_access_denied" if isinstance(exc, AuthorizationError) else str(exc),
                    },
                )
            except Exception:
                pass
        raise
