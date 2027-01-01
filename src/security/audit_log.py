"""Append-only persistent audit logging service (Phase 3C.2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any
import uuid

from src.logging_config import sanitize_log_text
from src.storage.repository import SecurityRepository

_FORBIDDEN_META_TOKENS = ("password", "hash", "token", "secret", "api_key", "apikey")


class AuditAction(str, Enum):
    """Canonical audit event actions."""

    LOGIN_SUCCESS = "LOGIN_SUCCESS"
    LOGIN_FAILURE = "LOGIN_FAILURE"
    LOGOUT = "LOGOUT"
    USER_CREATED = "USER_CREATED"
    USER_DISABLED = "USER_DISABLED"
    ROLE_CHANGED = "ROLE_CHANGED"
    PASSWORD_RESET = "PASSWORD_RESET"
    SNAPSHOT_APPROVED = "SNAPSHOT_APPROVED"
    ANALYSIS_EXECUTED = "ANALYSIS_EXECUTED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    RETENTION_EXECUTED = "RETENTION_EXECUTED"
    BACKUP_CREATED = "BACKUP_CREATED"
    RESTORE_EXECUTED = "RESTORE_EXECUTED"
    SECURITY_CONFIG_CHANGED = "SECURITY_CONFIG_CHANGED"
    SITE_CREATED = "SITE_CREATED"
    SITE_ACCESS_GRANTED = "SITE_ACCESS_GRANTED"
    SITE_ACCESS_REVOKED = "SITE_ACCESS_REVOKED"
    FEEDBACK_SUBMITTED = "FEEDBACK_SUBMITTED"
    FEEDBACK_REVIEWED = "FEEDBACK_REVIEWED"
    DATASET_CREATED = "DATASET_CREATED"
    DATASET_FROZEN = "DATASET_FROZEN"
    DATASET_ARCHIVED = "DATASET_ARCHIVED"


@dataclass(frozen=True)
class AuditEventRecord:
    """Immutable persisted audit event."""

    event_id: str
    occurred_at_utc: str
    actor_user_id: str | None
    actor_username: str | None
    actor_role: str | None
    action: str
    resource_type: str
    resource_id: str | None
    outcome: str
    snapshot_hash: str | None = None
    approval_token_id: int | None = None
    correlation_id: str | None = None
    metadata: dict[str, Any] | None = None
    site_id: str | None = None


def sanitize_audit_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    """Scrub secrets and normalize metadata values before persisting to audit_events."""
    if not isinstance(metadata, dict):
        return {}
    cleaned: dict[str, str] = {}
    for k, v in metadata.items():
        key_str = str(k)
        if any(tok in key_str.lower() for tok in _FORBIDDEN_META_TOKENS):
            continue
        cleaned[key_str] = sanitize_log_text(v, max_len=200)
    return cleaned


def prepare_audit_event_payload(
    *,
    action: AuditAction | str,
    resource_type: str,
    resource_id: str | None = None,
    outcome: str = "SUCCESS",
    actor_user_id: str | None = None,
    actor_username: str | None = None,
    actor_role: str | None = None,
    snapshot_hash: str | None = None,
    approval_token_id: int | None = None,
    correlation_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    occurred_at_utc: str | None = None,
    site_id: str | None = None,
) -> dict[str, Any]:
    """Build a sanitized, backend-agnostic audit event payload."""
    act_str = action.value if isinstance(action, AuditAction) else str(action).strip().upper()
    if not act_str:
        raise ValueError("action must not be empty.")
    res_type = str(resource_type).strip()
    if not res_type:
        raise ValueError("resource_type must not be empty.")
    ts = occurred_at_utc or datetime.now(timezone.utc).isoformat()
    event_id = str(uuid.uuid4())
    safe_meta = sanitize_audit_metadata(metadata)
    safe_username = sanitize_log_text(actor_username, max_len=64) if actor_username else None
    return {
        "event_id": event_id,
        "occurred_at_utc": ts,
        "actor_user_id": actor_user_id,
        "actor_username": safe_username,
        "actor_role": actor_role,
        "action": act_str,
        "resource_type": res_type,
        "resource_id": resource_id,
        "outcome": str(outcome),
        "snapshot_hash": snapshot_hash,
        "approval_token_id": approval_token_id,
        "correlation_id": correlation_id,
        "metadata": safe_meta,
        "metadata_json": json.dumps(safe_meta, sort_keys=True),
        "site_id": site_id,
    }


class AuditLogService:
    """Append-only audit service delegating persistence to SecurityRepository."""

    def __init__(self, repository: SecurityRepository) -> None:
        if not isinstance(repository, SecurityRepository):
            raise TypeError("repository must implement SecurityRepository.")
        self._repo = repository

    @staticmethod
    def prepare_event_payload(
        *,
        action: AuditAction | str,
        resource_type: str,
        resource_id: str | None = None,
        outcome: str = "SUCCESS",
        actor_user_id: str | None = None,
        actor_username: str | None = None,
        actor_role: str | None = None,
        snapshot_hash: str | None = None,
        approval_token_id: int | None = None,
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        occurred_at_utc: str | None = None,
        site_id: str | None = None,
    ) -> dict[str, Any]:
        """Prepare a sanitized audit event payload without executing SQL."""
        return prepare_audit_event_payload(
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            actor_user_id=actor_user_id,
            actor_username=actor_username,
            actor_role=actor_role,
            snapshot_hash=snapshot_hash,
            approval_token_id=approval_token_id,
            correlation_id=correlation_id,
            metadata=metadata,
            occurred_at_utc=occurred_at_utc,
            site_id=site_id,
        )

    def record_event(
        self,
        *,
        action: AuditAction | str,
        resource_type: str,
        resource_id: str | None = None,
        outcome: str = "SUCCESS",
        actor_user_id: str | None = None,
        actor_username: str | None = None,
        actor_role: str | None = None,
        snapshot_hash: str | None = None,
        approval_token_id: int | None = None,
        correlation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        occurred_at_utc: str | None = None,
        site_id: str | None = None,
    ) -> str:
        """Record a standalone audit event via SecurityRepository."""
        act_str = action.value if isinstance(action, AuditAction) else str(action).strip().upper()
        return self._repo.append_audit_event(
            action=act_str,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            actor_user_id=actor_user_id,
            actor_username=actor_username,
            actor_role=actor_role,
            snapshot_hash=snapshot_hash,
            approval_token_id=approval_token_id,
            correlation_id=correlation_id,
            metadata=metadata,
            occurred_at_utc=occurred_at_utc,
            site_id=site_id,
        )

    @staticmethod
    def _dict_to_record(r: dict[str, Any]) -> AuditEventRecord:
        return AuditEventRecord(
            event_id=str(r["event_id"]),
            occurred_at_utc=str(r["occurred_at_utc"]),
            actor_user_id=r["actor_user_id"],
            actor_username=r["actor_username"],
            actor_role=r["actor_role"],
            action=str(r["action"]),
            resource_type=str(r["resource_type"]),
            resource_id=r["resource_id"],
            outcome=str(r["outcome"]),
            snapshot_hash=r["snapshot_hash"],
            approval_token_id=r["approval_token_id"],
            correlation_id=r["correlation_id"],
            metadata=r.get("metadata"),
            site_id=r.get("site_id"),
        )

    def query_events(
        self,
        *,
        action: AuditAction | str | None = None,
        actor_user_id: str | None = None,
        site_id: str | None = None,
        limit: int = 100,
    ) -> list[AuditEventRecord]:
        act_str = (
            (action.value if isinstance(action, AuditAction) else str(action).strip().upper())
            if action is not None
            else None
        )
        rows = self._repo.query_audit_events(
            action=act_str,
            actor_user_id=actor_user_id,
            site_id=site_id,
            limit=limit,
        )
        return [self._dict_to_record(r) for r in rows]

    def query_events_chronological(
        self,
        *,
        after_occurred_at_utc: str | None = None,
        after_seq_id: int | None = None,
        after_rowid: int | None = None,
        limit: int = 200,
    ) -> tuple[list[AuditEventRecord], tuple[str, int] | None]:
        """Keyset-paginated chronological query over (occurred_at_utc ASC, seq_id/rowid ASC)."""
        if after_seq_id is not None and after_rowid is not None:
            raise ValueError("Specify at most one of after_seq_id or after_rowid, not both.")
        eff_cursor_id = after_seq_id if after_seq_id is not None else after_rowid
        rows, next_cursor = self._repo.query_audit_events_chronological(
            after_occurred_at_utc=after_occurred_at_utc,
            after_seq_id=eff_cursor_id,
            limit=limit,
        )
        return [self._dict_to_record(r) for r in rows], next_cursor
