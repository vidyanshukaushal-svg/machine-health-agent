"""Streamlit authentication, session lifecycle, and Administrator UI (Phase 3C.3)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.logging_config import sanitize_log_text
from src.security import (
    AuditLogService,
    AuthContext,
    AuthService,
    AuthenticationError,
    AuthorizationError,
    PasswordPolicyError,
    Permission,
    ROLE_PERMISSIONS,
    Role,
    authorize_live_session,
    require_permission,
)
from src.storage import (
    DatabaseConfigError,
    DatabaseConflictError,
    DuplicateEntityError,
    StorageIntegrityError,
    UnsupportedBackendError,
    create_repository,
)

ASSET_MODE_ADMIN = "User Administration"

_AUTH_SESSION_STATE_KEYS = (
    "auth_session_secret",
    "auth_user_context",
    "auth_notice",
)

_OPERATIONAL_STATE_KEYS = (
    "unified_prepared_snapshot",
    "unified_approval_token",
    "unified_analysis_result",
)


def clear_authenticated_session_state() -> None:
    """Remove session secret, user identity, and sensitive operational state from session_state."""
    for key in _AUTH_SESSION_STATE_KEYS:
        st.session_state.pop(key, None)
    for key in _OPERATIONAL_STATE_KEYS:
        st.session_state.pop(key, None)


def resolve_auth_services(
    default_db_path: Path,
) -> tuple[AuthService | None, AuditLogService | None, str | None]:
    """Resolve AuthService and AuditLogService, failing closed if DB or admin is missing."""
    existing_auth = st.session_state.get("auth_service")
    if isinstance(existing_auth, AuthService):
        existing_audit = st.session_state.get("audit_service")
        if not isinstance(existing_audit, AuditLogService):
            existing_audit = AuditLogService(existing_auth._repo)
            st.session_state["audit_service"] = existing_audit
        try:
            if not existing_auth.has_active_administrator():
                return (
                    None,
                    None,
                    "No active administrator account exists. Run local administrator bootstrap first.",
                )
        except Exception:
            return None, None, "Authentication service is unavailable."
        return existing_auth, existing_audit, None

    try:
        repo = create_repository(
            default_db_path=default_db_path,
            require_existing_sqlite=True,
            initialize=True,
        )
    except UnsupportedBackendError as exc:
        return None, None, f"Unsupported database backend: {exc}"
    except (DatabaseConfigError, DatabaseConflictError) as exc:
        return None, None, f"Database configuration error: {exc}"
    except StorageIntegrityError as exc:
        msg = str(exc)
        if "does not exist" in msg.lower():
            return (
                None,
                None,
                "Authentication database is not initialized. Run local administrator bootstrap before starting.",
            )
        return None, None, "Authentication database failed integrity verification."
    except Exception:
        return None, None, "Authentication service is unavailable."

    try:
        auth_svc = AuthService(repo)
        if not auth_svc.has_active_administrator():
            repo.close()
            return (
                None,
                None,
                "No active administrator account exists. Run local administrator bootstrap first.",
            )
        audit_svc = AuditLogService(repo)
        st.session_state["auth_repository"] = repo
        st.session_state["auth_service"] = auth_svc
        st.session_state["audit_service"] = audit_svc
        if hasattr(repo, "db_path"):
            st.session_state["resolved_db_path"] = str(repo.db_path)
        return auth_svc, audit_svc, None
    except (StorageIntegrityError, Exception):
        repo.close()
        return None, None, "Authentication service is unavailable."


def validate_current_streamlit_session(auth_svc: AuthService) -> AuthContext | None:
    """Validate the session secret against SQLite on every rerun; clear state on failure."""
    secret = st.session_state.get("auth_session_secret")
    if not isinstance(secret, str) or not secret.strip():
        st.session_state.pop("auth_user_context", None)
        return None
    try:
        ctx = auth_svc.validate_session(secret, touch=True)
    except AuthenticationError:
        clear_authenticated_session_state()
        st.session_state["auth_notice"] = "Your session expired, was revoked, or your account is disabled. Please sign in again."
        return None

    # Store only non-secret identity metadata separately from the opaque session secret.
    st.session_state["auth_user_context"] = {
        "user_id": ctx.user_id,
        "username": ctx.username,
        "role": ctx.role.value,
        "must_change_password": ctx.must_change_password,
    }
    return ctx


def render_login_screen(auth_svc: AuthService | None, startup_error: str | None) -> None:
    """Render the unauthenticated login gate without exposing protected operational views or public admin creation."""
    st.title("Machine Health Intelligence")
    st.caption("Industrial AI Factory Intelligence Platform · Authenticated Access Required")
    st.divider()

    notice = st.session_state.pop("auth_notice", None)
    if notice:
        st.warning(str(notice))

    if startup_error or auth_svc is None:
        st.error(startup_error or "Authentication service is unavailable.")
        st.info(
            "Local Administrator Bootstrap Command:\n\n"
            "`python -m src.security.bootstrap_admin --db-path data/telemetry_historian.db --username <admin>`"
        )
        return

    col_left, _col_right = st.columns([2, 3])
    with col_left:
        st.subheader("Sign In")
        with st.form("mhi_login_form", clear_on_submit=True):
            username = st.text_input("Username", key="login_username_input")
            password = st.text_input("Password", type="password", key="login_password_input")
            submitted = st.form_submit_button("Sign In")
        if submitted:
            res = auth_svc.login(username, password)
            if res.success and res.session_secret and res.auth_context:
                st.session_state["auth_session_secret"] = res.session_secret
                st.session_state["auth_user_context"] = {
                    "user_id": res.auth_context.user_id,
                    "username": res.auth_context.username,
                    "role": res.auth_context.role.value,
                    "must_change_password": res.auth_context.must_change_password,
                }
                st.rerun()
            else:
                st.error(res.error_message or "Invalid username or password.")


def render_password_change_gate(auth_svc: AuthService, ctx: AuthContext) -> None:
    """Force password rotation when must_change_password is active."""
    st.title("Machine Health Intelligence")
    st.warning("A password change is required before accessing the platform.")
    with st.form("mhi_change_password_form", clear_on_submit=True):
        cur_pw = st.text_input("Current / Temporary Password", type="password", key="pw_change_current")
        new_pw = st.text_input("New Password (min 12 chars)", type="password", key="pw_change_new")
        conf_pw = st.text_input("Confirm New Password", type="password", key="pw_change_confirm")
        submitted = st.form_submit_button("Update Password")
    if submitted:
        if new_pw != conf_pw:
            st.error("New password and confirmation do not match.")
            return
        try:
            auth_svc.change_password(ctx.user_id, cur_pw, new_pw)
            clear_authenticated_session_state()
            st.session_state["auth_notice"] = "Password updated. Please sign in with your new password."
            st.rerun()
        except (AuthenticationError, PasswordPolicyError) as exc:
            st.error(str(exc))


def render_sidebar_session_panel(auth_svc: AuthService, ctx: AuthContext) -> None:
    """Render authenticated user identity and Sign Out control in sidebar."""
    st.sidebar.caption("AUTHENTICATED SESSION")
    st.sidebar.markdown(f"**User:** `{ctx.username}`  \n**Role:** `{ctx.role.value.title()}`")
    if st.sidebar.button("Sign Out", key="auth_logout_btn"):
        secret = st.session_state.get("auth_session_secret")
        if isinstance(secret, str) and secret.strip():
            auth_svc.logout(secret)
        clear_authenticated_session_state()
        st.rerun()
    st.sidebar.divider()


def user_has_permission(ctx: AuthContext | None, permission: Permission) -> bool:
    """Helper for role-aware navigation visibility (UI only; backend re-enforces RBAC)."""
    if ctx is None:
        return False
    return permission in ROLE_PERMISSIONS.get(ctx.role, frozenset())


def render_user_management_section(
    auth_svc: AuthService,
    audit_svc: AuditLogService | None,
    ctx: AuthContext,
) -> None:
    """Render Administrator-only user management and security audit log interface."""
    session_secret = st.session_state.get("auth_session_secret")
    try:
        live_ctx = authorize_live_session(
            auth_svc,
            session_secret,
            Permission.MANAGE_USERS,
            audit_service=audit_svc,
            resource_type="dashboard_view",
            resource_id=ASSET_MODE_ADMIN,
        )
        require_permission(live_ctx, Permission.MANAGE_USERS)
        users = auth_svc.list_users(actor_session_secret=session_secret)
    except (AuthenticationError, AuthorizationError) as exc:
        st.error(f"Access denied: {exc}")
        return

    st.subheader("User & Role Administration")
    st.caption(
        "Manage local user accounts, RBAC roles, password resets, and inspect recent security audit events. "
        "All actions are verified against SQLite and recorded in the append-only audit log."
    )

    # 1. Registered Users Table (never expose password_hash or session secrets)
    user_rows = [
        {
            "Username": u.username,
            "Role": u.role.value,
            "Status": "Active" if u.is_active else "Disabled",
            "Password Change Required": u.must_change_password,
            "Failed Logins": u.failed_login_attempts,
            "Locked Until (UTC)": u.locked_until_utc or "Not locked",
            "Updated (UTC)": u.updated_at_utc,
        }
        for u in users
    ]
    st.dataframe(pd.DataFrame(user_rows), width="stretch", hide_index=True)

    user_by_label = {f"{u.username} ({u.role.value}, {'Active' if u.is_active else 'Disabled'})": u for u in users}
    all_labels = list(user_by_label.keys())
    active_labels = [lbl for lbl, u in user_by_label.items() if u.is_active]

    col_create, col_role = st.columns(2)

    # 2. Create User
    with col_create:
        st.markdown("#### Create User")
        with st.form("admin_create_user_form", clear_on_submit=True):
            new_username = st.text_input("New Username", key="admin_create_username")
            new_role = st.selectbox(
                "Assign Role",
                [r.value for r in (Role.VIEWER, Role.OPERATOR, Role.ADMINISTRATOR)],
                key="admin_create_role",
            )
            new_pw = st.text_input("Initial Password (min 12 chars)", type="password", key="admin_create_pw")
            conf_pw = st.text_input("Confirm Password", type="password", key="admin_create_pw_confirm")
            create_sub = st.form_submit_button("Create User")
        if create_sub:
            if new_pw != conf_pw:
                st.error("Passwords do not match.")
            else:
                try:
                    created = auth_svc.create_user(
                        new_username,
                        new_pw,
                        Role(new_role),
                        actor_session_secret=session_secret,
                    )
                    st.success(f"Created user '{created.username}' with role '{created.role.value}'.")
                    st.rerun()
                except DuplicateEntityError:
                    st.error("A user with that username already exists.")
                except (PasswordPolicyError, AuthenticationError, AuthorizationError, ValueError) as exc:
                    st.error(str(exc))

    # 3. Assign Role (with confirmation)
    with col_role:
        st.markdown("#### Assign Role")
        if all_labels:
            role_target_lbl = st.selectbox("Target User (Role)", all_labels, key="admin_role_target")
            target_role_val = st.selectbox(
                "New Role",
                [r.value for r in (Role.VIEWER, Role.OPERATOR, Role.ADMINISTRATOR)],
                key="admin_new_role",
            )
            confirm_role = st.checkbox("Confirm role change for selected user", key="admin_confirm_role")
            if st.button("Update Role", key="admin_update_role_btn"):
                if not confirm_role:
                    st.error("Please confirm the role change before applying.")
                else:
                    target_u = user_by_label[role_target_lbl]
                    try:
                        updated = auth_svc.set_user_role(
                            target_u.user_id,
                            Role(target_role_val),
                            actor_session_secret=session_secret,
                        )
                        st.success(f"Updated '{updated.username}' role to '{updated.role.value}'.")
                        st.rerun()
                    except (AuthenticationError, AuthorizationError, ValueError) as exc:
                        st.error(str(exc))

    col_disable, col_reset = st.columns(2)

    # 4. Disable User (with confirmation)
    with col_disable:
        st.markdown("#### Disable User")
        if active_labels:
            dis_target_lbl = st.selectbox("Active User to Disable", active_labels, key="admin_disable_target")
            confirm_dis = st.checkbox("Confirm disabling selected user", key="admin_confirm_disable")
            if st.button("Disable User", key="admin_disable_btn"):
                if not confirm_dis:
                    st.error("Please confirm disabling the selected user.")
                else:
                    target_u = user_by_label[dis_target_lbl]
                    try:
                        auth_svc.disable_user(
                            target_u.user_id,
                            actor_session_secret=session_secret,
                        )
                        st.success(f"Disabled user '{target_u.username}'.")
                        st.rerun()
                    except (AuthenticationError, AuthorizationError, ValueError) as exc:
                        st.error(str(exc))
        else:
            st.caption("No active users available.")

    # 5. Reset User Password
    with col_reset:
        st.markdown("#### Reset User Password")
        if all_labels:
            with st.form("admin_reset_pw_form", clear_on_submit=True):
                rst_target_lbl = st.selectbox("Target User (Reset)", all_labels, key="admin_reset_target")
                temp_pw = st.text_input("Temporary Password (min 12 chars)", type="password", key="admin_reset_pw")
                temp_conf = st.text_input("Confirm Temporary Password", type="password", key="admin_reset_pw_confirm")
                rst_sub = st.form_submit_button("Reset Password")
            if rst_sub:
                if temp_pw != temp_conf:
                    st.error("Temporary passwords do not match.")
                else:
                    target_u = user_by_label[rst_target_lbl]
                    try:
                        auth_svc.admin_reset_password(
                            target_u.user_id,
                            temp_pw,
                            actor_session_secret=session_secret,
                        )
                        st.success(
                            f"Reset password for '{target_u.username}'. Password change will be required on next login."
                        )
                    except (PasswordPolicyError, AuthenticationError, AuthorizationError, ValueError) as exc:
                        st.error(str(exc))

    # 5b. Factory Site Management & User Site Access
    st.divider()
    st.markdown("#### Factory Sites & User Site Access")
    try:
        all_sites = auth_svc.list_all_sites(actor_session_secret=session_secret)
    except (AuthenticationError, AuthorizationError) as exc:
        all_sites = []
        st.error(str(exc))

    if all_sites:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Site ID": s.site_id,
                        "Display Name": s.display_name,
                        "Active": s.is_active,
                        "Created (UTC)": s.created_at_utc,
                    }
                    for s in all_sites
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    col_site_create, col_site_access = st.columns(2)
    with col_site_create:
        with st.form("admin_create_site_form", clear_on_submit=True):
            new_site_id = st.text_input("New Site ID (e.g. plant_b)", key="admin_new_site_id")
            new_site_name = st.text_input("Site Display Name", key="admin_new_site_name")
            create_site_sub = st.form_submit_button("Create Site")
        if create_site_sub:
            try:
                created_s = auth_svc.create_site(
                    new_site_id,
                    new_site_name,
                    actor_session_secret=session_secret,
                )
                st.success(f"Created site '{created_s.site_id}' ({created_s.display_name}).")
                st.rerun()
            except DuplicateEntityError:
                st.error("A site with that site_id already exists.")
            except (AuthenticationError, AuthorizationError, ValueError) as exc:
                st.error(str(exc))

    with col_site_access:
        if all_labels and all_sites:
            site_ids = [s.site_id for s in all_sites if s.is_active]
            with st.form("admin_site_access_form", clear_on_submit=False):
                sa_user_lbl = st.selectbox("Target User (Site Access)", all_labels, key="admin_sa_user")
                sa_site_id = st.selectbox("Site ID", site_ids, key="admin_sa_site")
                sa_action = st.selectbox("Action", ["Grant Access", "Revoke Access"], key="admin_sa_action")
                sa_sub = st.form_submit_button("Apply Site Access")
            if sa_sub:
                target_u = user_by_label[sa_user_lbl]
                try:
                    if sa_action == "Grant Access":
                        auth_svc.grant_site_access(
                            target_u.user_id,
                            sa_site_id,
                            actor_session_secret=session_secret,
                        )
                        st.success(f"Granted '{target_u.username}' access to '{sa_site_id}'.")
                    else:
                        auth_svc.revoke_site_access(
                            target_u.user_id,
                            sa_site_id,
                            actor_session_secret=session_secret,
                        )
                        st.success(f"Revoked '{target_u.username}' access to '{sa_site_id}'.")
                    st.rerun()
                except (AuthenticationError, AuthorizationError, ValueError) as exc:
                    st.error(str(exc))

    # 6. Security Audit Log Viewer
    if audit_svc is not None and user_has_permission(live_ctx, Permission.VIEW_AUDIT_LOG):
        st.divider()
        st.markdown("#### Recent Security Audit Events")
        events = audit_svc.query_events(limit=50)
        if events:
            audit_rows = [
                {
                    "Occurred (UTC)": e.occurred_at_utc,
                    "Site": e.site_id or "global",
                    "Action": e.action,
                    "Outcome": e.outcome,
                    "Actor": e.actor_username or "system",
                    "Actor Role": e.actor_role or "N/A",
                    "Resource Type": e.resource_type,
                    "Resource ID": sanitize_log_text(e.resource_id, max_len=64) if e.resource_id else "",
                }
                for e in events
            ]
            st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)
        else:
            st.caption("No audit events recorded yet.")
