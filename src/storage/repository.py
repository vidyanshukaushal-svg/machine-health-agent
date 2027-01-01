"""Abstract TelemetryRepository contract & query/health models (Phases 3A & 3B)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Protocol, runtime_checkable
import unicodedata

from src.connectivity.models import (
    AnalysisApprovalToken,
    NormalizedTelemetryRecord,
    TelemetryConflict,
)

if TYPE_CHECKING:
    from src.telemetry_trust import PreparedAnalysisSnapshot


class StorageIntegrityError(RuntimeError):
    """Raised when database integrity checks fail (fail-closed)."""


class StoragePersistenceError(RuntimeError):
    """Raised when a repository persistence or foreign-key operation fails."""


class DuplicateEntityError(StoragePersistenceError):
    """Raised when a unique-key constraint is violated (e.g., duplicate username)."""


class StorageTransientError(StoragePersistenceError):
    """Raised when a transient database lock, busy, or timeout error occurs."""


def _parse_strict_utc_iso(raw: str, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty ISO-8601 UTC timestamp string.")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{label} is not a valid ISO-8601 timestamp: '{raw}'.") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware (naive timestamps are rejected): '{raw}'.")
    return dt.astimezone(timezone.utc).isoformat()


@dataclass(frozen=True)
class KeysetPaginationCursor:
    """Composite keyset cursor for deterministic (source_timestamp_utc ASC, id ASC) pagination."""

    cursor_source_timestamp_utc: str
    cursor_id: int

    def __post_init__(self) -> None:
        norm_ts = _parse_strict_utc_iso(self.cursor_source_timestamp_utc, "cursor_source_timestamp_utc")
        object.__setattr__(self, "cursor_source_timestamp_utc", norm_ts)
        if isinstance(self.cursor_id, bool) or not isinstance(self.cursor_id, int) or self.cursor_id <= 0:
            raise ValueError("cursor_id must be a positive integer.")


@dataclass(frozen=True)
class TelemetryWindowQuery:
    """Validated query parameters for bounded historical telemetry retrieval."""

    asset_type: str
    asset_id: str
    start_utc: str | None = None
    end_utc: str | None = None
    sensor_names: tuple[str, ...] = ()
    include_unaligned: bool = False
    page_size: int = 100
    cursor: KeysetPaginationCursor | None = None
    unaligned_cursor_id: int | None = None
    site_id: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.site_id, str) or not self.site_id.strip():
            raise ValueError("site_id must be a non-empty string.")
        object.__setattr__(self, "site_id", self.site_id.strip().lower())
        if not isinstance(self.asset_type, str) or not self.asset_type.strip():
            raise ValueError("asset_type must be a non-empty string.")
        if not isinstance(self.asset_id, str) or not self.asset_id.strip():
            raise ValueError("asset_id must be a non-empty string.")
        object.__setattr__(self, "asset_type", self.asset_type.strip().lower())
        object.__setattr__(self, "asset_id", self.asset_id.strip())

        if isinstance(self.page_size, bool) or not isinstance(self.page_size, int) or not (1 <= self.page_size <= 1000):
            raise ValueError("page_size must be an integer between 1 and 1000.")

        if self.include_unaligned:
            if self.start_utc is not None or self.end_utc is not None or self.cursor is not None:
                raise ValueError(
                    "Unaligned-record inspection cannot use UTC bounds or UTC keyset cursor."
                )
            if self.unaligned_cursor_id is not None and (
                isinstance(self.unaligned_cursor_id, bool)
                or not isinstance(self.unaligned_cursor_id, int)
                or self.unaligned_cursor_id <= 0
            ):
                raise ValueError("unaligned_cursor_id must be a positive integer.")
        else:
            if self.unaligned_cursor_id is not None:
                raise ValueError("unaligned_cursor_id is only valid when include_unaligned=True.")
            norm_start = _parse_strict_utc_iso(self.start_utc, "start_utc") if self.start_utc is not None else None
            norm_end = _parse_strict_utc_iso(self.end_utc, "end_utc") if self.end_utc is not None else None
            if norm_start is not None and norm_end is not None:
                if datetime.fromisoformat(norm_start) >= datetime.fromisoformat(norm_end):
                    raise ValueError("start_utc must be strictly before end_utc.")
            object.__setattr__(self, "start_utc", norm_start)
            object.__setattr__(self, "end_utc", norm_end)


@dataclass(frozen=True)
class TelemetryPageResult:
    """Paginated historical query result preserving provenance & verification metadata."""

    records: tuple[NormalizedTelemetryRecord, ...]
    next_cursor: KeysetPaginationCursor | None
    has_more: bool
    page_size: int
    include_unaligned: bool = False
    next_unaligned_cursor_id: int | None = None


@dataclass(frozen=True)
class StorageHealthStatus:
    """Immutable storage health & integrity report."""

    healthy: bool
    integrity_check_result: str
    schema_version: int
    journal_mode: str
    foreign_keys_enabled: bool
    db_size_bytes: int
    checked_at_utc: str
    error_detail: str | None = None


@dataclass(frozen=True)
class RetentionPolicy:
    """Explicit retention configuration; actual deletion requires dry_run=False and approved_by_operator=True."""

    max_age_days: int
    archive_before_delete: bool = True
    archive_path: Path | str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.max_age_days, bool) or not isinstance(self.max_age_days, int) or self.max_age_days < 1:
            raise ValueError("max_age_days must be a positive integer >= 1.")


@dataclass(frozen=True)
class RetentionReport:
    """Auditable outcome of a retention dry-run or explicit pruning execution."""

    dry_run: bool
    cutoff_utc: str
    eligible_telemetry_count: int
    protected_telemetry_count: int
    deleted_telemetry_count: int
    deleted_duplicate_count: int
    archive_path: str | None = None
    archive_checksum_sha256: str | None = None
    unused_archive_left_on_failure: bool = False
    outcome: str = "dry_run"


@dataclass(frozen=True)
class BackupResult:
    """Structured result of a WAL-safe verified SQLite backup."""

    destination_path: str
    schema_version: int
    integrity_check_result: str
    db_size_bytes: int
    created_at_utc: str


@dataclass(frozen=True)
class RestoreResult:
    """Structured result of a verified SQLite restore to a separate destination."""

    source_backup_path: str
    target_path: str
    schema_version: int
    integrity_check_result: str
    restored_at_utc: str


@dataclass(frozen=True)
class AnalysisResultRecord:
    """Immutable persisted link between an approved snapshot, token, engine output, and report."""

    snapshot_hash: str
    approval_token_id: int
    asset_type: str
    asset_id: str
    overall_status: str | None
    maintenance_urgency: str | None
    maintenance_decision_trust: str
    result_payload_json: str
    report_ref: str | None = None
    created_at_utc: str | None = None
    result_id: int | None = None
    executed_by_user_id: str | None = None
    executed_by_username: str | None = None
    executed_role: str | None = None
    site_id: str = "default"


@dataclass(frozen=True)
class WorkerStatusRecord:
    """Persistent ingestion worker heartbeat, queue utilization, and delivery accounting."""

    worker_name: str
    instance_id: str
    pid: int
    status: str
    started_at_utc: str
    last_heartbeat_utc: str
    heartbeat_interval_sec: float
    last_successful_commit_utc: str | None = None
    staging_queue_size: int = 0
    staging_queue_capacity: int = 0
    queue_utilization_pct: float = 0.0
    received_count: int = 0
    staged_count: int = 0
    committed_count: int = 0
    duplicate_count: int = 0
    rejected_count: int = 0
    failed_count: int = 0
    recovered_count: int = 0
    last_error_code: str | None = None
    last_error_summary: str | None = None
    updated_at_utc: str | None = None
    site_id: str = "default"


@dataclass(frozen=True)
class AdapterHealthRecord:
    """Persistent sanitized health snapshot for one worker-managed protocol adapter."""

    connection_id: str
    worker_instance_id: str
    protocol: str
    endpoint_redacted: str
    connection_state: str
    reconnect_attempts: int = 0
    last_message_utc: str | None = None
    last_failure_reason_redacted: str | None = None
    buffer_size: int = 0
    buffer_capacity: int = 0
    dropped_count: int = 0
    duplicate_count: int = 0
    updated_at_utc: str | None = None
    site_id: str = "default"


class TelemetryRepository(ABC):
    """Backend-agnostic persistence contract for telemetry, conflicts, snapshots, and approvals."""

    @abstractmethod
    def initialize(self) -> None:
        """Open connection, verify storage integrity, and apply pending migrations."""

    @abstractmethod
    def close(self) -> None:
        """Close the repository connection cleanly."""

    @abstractmethod
    def check_storage_health(self) -> StorageHealthStatus:
        """Run routine storage health, schema version, and foreign-key checks."""

    @abstractmethod
    def save_telemetry_records(
        self, records: Iterable[NormalizedTelemetryRecord], *, site_id: str = "default"
    ) -> dict[str, int]:
        """Persist canonical records atomically with idempotent scoped deduplication."""

    @abstractmethod
    def get_telemetry_records(
        self,
        asset_type: str,
        asset_id: str,
        *,
        limit: int | None = None,
        site_id: str = "default",
    ) -> list[NormalizedTelemetryRecord]:
        """Retrieve persisted canonical records for one asset in chronological/insertion order."""

    @abstractmethod
    def query_telemetry_window(self, query: TelemetryWindowQuery) -> TelemetryPageResult:
        """Query bounded historical records using keyset pagination without loading full datasets."""

    @abstractmethod
    def get_duplicate_arrivals(
        self, asset_type: str, asset_id: str, *, site_id: str = "default"
    ) -> list[dict[str, Any]]:
        """Retrieve preserved duplicate-arrival evidence for one asset."""

    @abstractmethod
    def save_conflicts(
        self, conflicts: Iterable[TelemetryConflict], *, site_id: str = "default"
    ) -> int:
        """Persist conflict classifications atomically."""

    @abstractmethod
    def get_conflicts(
        self, asset_type: str, asset_id: str, *, site_id: str = "default"
    ) -> list[TelemetryConflict]:
        """Retrieve persisted conflicts for one asset."""

    @abstractmethod
    def save_prepared_snapshot(self, prepared: PreparedAnalysisSnapshot) -> str:
        """Persist snapshot metadata and link it to its underlying persisted telemetry records."""

    @abstractmethod
    def get_snapshot_metadata(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> dict[str, Any] | None:
        """Retrieve persisted snapshot metadata for a snapshot_hash within one site."""

    @abstractmethod
    def get_snapshot_telemetry_records(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[NormalizedTelemetryRecord]:
        """Retrieve the exact persisted telemetry records linked to a snapshot_hash within one site."""

    @abstractmethod
    def save_approval_token(self, token: AnalysisApprovalToken) -> int:
        """Persist an AnalysisApprovalToken linked by foreign key to its snapshot_hash."""

    @abstractmethod
    def get_approval_tokens(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[AnalysisApprovalToken]:
        """Retrieve persisted approval tokens for a snapshot_hash within one site."""

    @abstractmethod
    def save_analysis_result(self, result: AnalysisResultRecord) -> int:
        """Persist an analysis result linked to its snapshot_hash and approval_token_id."""

    @abstractmethod
    def get_analysis_results(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[AnalysisResultRecord]:
        """Retrieve persisted analysis results linked to a snapshot_hash within one site."""

    @abstractmethod
    def execute_retention_pruning(
        self,
        policy: RetentionPolicy,
        *,
        dry_run: bool = True,
        approved_by_operator: bool = False,
        now_utc: datetime | None = None,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> RetentionReport:
        """Preview or execute crash-safe retention pruning protecting referenced evidence."""

    @abstractmethod
    def create_backup(self, destination_path: Path | str) -> BackupResult:
        """Create a WAL-safe, integrity-verified backup without overwriting existing files."""

    @abstractmethod
    def restore_backup(
        self, backup_path: Path | str, target_path: Path | str
    ) -> RestoreResult:
        """Validate and restore a backup to a separate destination without touching the active DB."""

    @abstractmethod
    def upsert_worker_status(self, record: WorkerStatusRecord) -> None:
        """Persist or update the ingestion worker status row atomically."""

    @abstractmethod
    def get_worker_status(
        self, worker_name: str = "default", *, site_id: str = "default"
    ) -> WorkerStatusRecord | None:
        """Retrieve the persisted ingestion worker status row."""

    @abstractmethod
    def upsert_adapter_health(self, record: AdapterHealthRecord) -> None:
        """Persist or update one adapter health state row atomically."""

    @abstractmethod
    def list_adapter_health(self, *, site_id: str | None = "default") -> list[AdapterHealthRecord]:
        """List persisted adapter health state rows ordered by connection_id."""


@runtime_checkable
class SecurityRepository(Protocol):
    """Backend-agnostic persistence contract for authentication, sessions, and audit events."""

    def append_audit_event(
        self,
        *,
        action: str,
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
    ) -> str: ...

    def query_audit_events(
        self,
        *,
        action: str | None = None,
        actor_user_id: str | None = None,
        site_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]: ...

    def query_audit_events_chronological(
        self,
        *,
        after_occurred_at_utc: str | None = None,
        after_seq_id: int | None = None,
        after_rowid: int | None = None,
        limit: int = 200,
    ) -> tuple[list[dict[str, Any]], tuple[str, int] | None]: ...

    def has_active_administrator(self) -> bool: ...

    def list_users(self) -> list[dict[str, Any]]: ...

    def get_user_by_username(self, username: str) -> dict[str, Any] | None: ...

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None: ...

    def bootstrap_initial_admin_tx(
        self,
        *,
        user_id: str,
        username: str,
        password_hash: str,
        now_iso: str,
    ) -> dict[str, Any]: ...

    def create_user_tx(
        self,
        *,
        user_id: str,
        username: str,
        password_hash: str,
        role: str,
        must_change_password: bool,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> dict[str, Any]: ...

    def record_login_failure_tx(
        self,
        *,
        user_id: str | None,
        username: str,
        role: str | None,
        attempts: int | None,
        locked_until_utc: str | None,
        now_iso: str,
        reason: str,
    ) -> None: ...

    def create_auth_session_tx(
        self,
        *,
        session_id: str,
        token_hash: str,
        user_id: str,
        username: str,
        role: str,
        now_iso: str,
        expires_iso: str,
    ) -> None: ...

    def get_session_with_user(self, token_hash: str) -> dict[str, Any] | None: ...

    def touch_auth_session(self, session_id: str, now_iso: str) -> None: ...

    def revoke_session_tx(self, token_hash: str, now_iso: str) -> None: ...

    def disable_user_tx(
        self,
        *,
        user_id: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> None: ...

    def set_user_role_tx(
        self,
        *,
        user_id: str,
        new_role: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> dict[str, Any]: ...

    def update_user_password_tx(
        self,
        *,
        user_id: str,
        new_password_hash: str,
        must_change_password: bool,
        reset_lockout: bool,
        now_iso: str,
        audit_action: str | None = None,
        actor_user_id: str | None = None,
        actor_username: str | None = None,
        actor_role: str | None = None,
    ) -> None: ...

    def list_sites(self) -> list[dict[str, Any]]: ...

    def get_site(self, site_id: str) -> dict[str, Any] | None: ...

    def create_site_tx(
        self,
        *,
        site_id: str,
        display_name: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> dict[str, Any]: ...

    def user_has_site_access(self, user_id: str, site_id: str) -> bool: ...

    def list_user_sites(self, user_id: str) -> list[dict[str, Any]]: ...

    def grant_user_site_access_tx(
        self,
        *,
        user_id: str,
        site_id: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> None: ...

    def revoke_user_site_access_tx(
        self,
        *,
        user_id: str,
        site_id: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> None: ...


FEEDBACK_CATEGORIES: tuple[str, ...] = (
    "CONFIRMED_FAULT",
    "FALSE_POSITIVE",
    "MISSED_FAULT",
    "MAINTENANCE_COMPLETED",
    "SENSOR_DEFECT",
    "REGIME_CHANGE",
)

REVIEW_STATUSES: tuple[str, ...] = (
    "ACCEPTED",
    "DISPUTED",
    "SUPERSEDED",
)

MAX_GOVERNANCE_COMMENT_LEN = 2000


def normalize_feedback_category(category: str) -> str:
    norm = str(category or "").strip().upper()
    if norm not in FEEDBACK_CATEGORIES:
        raise ValueError(
            f"Unsupported feedback_category '{category}'. Supported: {FEEDBACK_CATEGORIES}."
        )
    return norm


def normalize_review_status(status: str) -> str:
    norm = str(status or "").strip().upper()
    if norm not in REVIEW_STATUSES:
        raise ValueError(
            f"Unsupported review_status '{status}'. Supported: {REVIEW_STATUSES}."
        )
    return norm


def normalize_governance_comment(
    comment: str | None, *, field_name: str = "comment"
) -> str | None:
    if comment is None:
        return None
    cleaned = "".join(ch for ch in str(comment) if ch >= " " or ch in ("\n", "\t")).strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_GOVERNANCE_COMMENT_LEN:
        raise ValueError(
            f"{field_name} exceeds maximum length of {MAX_GOVERNANCE_COMMENT_LEN} characters."
        )
    return cleaned


def normalize_optional_governance_label(
    value: str | None, *, field_name: str, max_len: int = 128
) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length of {max_len} characters.")
    return cleaned


@dataclass(frozen=True)
class FeedbackReviewRecord:
    """Immutable append-only review event for a maintenance feedback submission."""

    review_id: str
    feedback_id: str
    site_id: str
    review_status: str
    reviewed_by_user_id: str
    reviewed_by_username: str
    reviewed_role: str
    reviewed_at_utc: str
    supersedes_review_id: str | None = None
    review_comment: str | None = None
    seq_id: int | None = None


@dataclass(frozen=True)
class MaintenanceFeedbackRecord:
    """Immutable operator feedback submission linked to an analysis result and snapshot."""

    feedback_id: str
    site_id: str
    result_id: int
    snapshot_hash: str
    asset_type: str
    asset_id: str
    feedback_category: str
    submitted_by_user_id: str
    submitted_by_username: str
    submitted_role: str
    submitted_at_utc: str
    observed_severity: str | None = None
    actual_fault_label: str | None = None
    operator_comment: str | None = None
    client_submission_id: str | None = None
    effective_review_status: str = "PENDING_REVIEW"
    latest_review: FeedbackReviewRecord | None = None
    reviews: tuple[FeedbackReviewRecord, ...] = ()


@runtime_checkable
class GovernanceRepository(Protocol):
    """Runtime-checkable protocol for maintenance feedback and governance persistence."""

    def submit_maintenance_feedback(
        self,
        *,
        result_id: int,
        snapshot_hash: str,
        asset_type: str,
        asset_id: str,
        feedback_category: str,
        site_id: str = "default",
        observed_severity: str | None = None,
        actual_fault_label: str | None = None,
        operator_comment: str | None = None,
        client_submission_id: str | None = None,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> MaintenanceFeedbackRecord: ...

    def add_feedback_review(
        self,
        *,
        feedback_id: str,
        review_status: str,
        site_id: str = "default",
        supersedes_review_id: str | None = None,
        review_comment: str | None = None,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> FeedbackReviewRecord: ...

    def list_maintenance_feedback(
        self,
        *,
        site_id: str = "default",
        asset_type: str | None = None,
        asset_id: str | None = None,
        result_id: int | None = None,
        limit: int = 100,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> list[MaintenanceFeedbackRecord]: ...

    def create_dataset_version(
        self,
        *,
        dataset_name: str,
        version_tag: str,
        asset_type: str,
        site_id: str = "default",
        asset_id: str | None = None,
        window_start_utc: str | None = None,
        window_end_utc: str | None = None,
        inclusion_criteria: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> "DatasetVersionRecord": ...

    def add_dataset_telemetry_links(
        self,
        *,
        dataset_id: str,
        telemetry_record_ids: Iterable[int],
        snapshot_hashes: Iterable[str] = (),
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> int: ...

    def freeze_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> "DatasetVersionRecord": ...

    def archive_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> "DatasetVersionRecord": ...

    def get_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> "DatasetVersionRecord | None": ...

    def list_dataset_telemetry(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        limit: int = 1000,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> list[NormalizedTelemetryRecord]: ...


DATASET_STATUSES: tuple[str, ...] = ("DRAFT", "FROZEN", "ARCHIVED")
DATASET_FINGERPRINT_VERSION = "DF.v1"


@dataclass(frozen=True)
class DatasetVersionRecord:
    """Versioned, reproducible dataset metadata record (Stage 3D.4C)."""

    dataset_id: str
    site_id: str
    dataset_name: str
    version_tag: str
    asset_type: str
    status: str
    fingerprint_version: str
    row_count: int
    created_by_user_id: str
    created_by_username: str
    created_at_utc: str
    asset_id: str | None = None
    window_start_utc: str | None = None
    window_end_utc: str | None = None
    content_sha256: str | None = None
    inclusion_criteria: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    frozen_at_utc: str | None = None
    archived_at_utc: str | None = None


def normalize_utc_timestamp_iso(value: str | datetime | None, *, field_name: str = "timestamp") -> str | None:
    """Require a timezone-aware timestamp and normalize it to canonical UTC ISO-8601."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError(f"{field_name} must be timezone-aware.")
        return value.astimezone(timezone.utc).isoformat()
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp for {field_name}: {value!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware (naive timestamps are rejected).")
    return dt.astimezone(timezone.utc).isoformat()


def _canonicalize_df_value(val: Any, *, field_name: str = "value") -> Any:
    """Recursively normalize strings (NFC), floats (.15g, -0->0, finite), and JSON containers."""
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float in {field_name}: {val!r}")
        if val == 0.0:
            val = 0.0  # normalize -0.0 -> 0.0
        # 15 significant digits ensures identical representation across SQLite REAL and PostgreSQL DOUBLE PRECISION.
        return format(val, ".15g")
    if isinstance(val, str):
        return unicodedata.normalize("NFC", val)
    if isinstance(val, (list, tuple)):
        return [_canonicalize_df_value(item, field_name=field_name) for item in val]
    if isinstance(val, dict):
        return {
            unicodedata.normalize("NFC", str(k)): _canonicalize_df_value(v, field_name=f"{field_name}.{k}")
            for k, v in sorted(val.items(), key=lambda kv: unicodedata.normalize("NFC", str(kv[0])))
        }
    return unicodedata.normalize("NFC", str(val))


def compute_dataset_fingerprint_df_v1(
    *,
    site_id: str,
    asset_type: str,
    asset_id: str | None,
    window_start_utc: str | None,
    window_end_utc: str | None,
    inclusion_criteria: dict[str, Any] | None,
    records: Iterable[NormalizedTelemetryRecord],
) -> tuple[str, int]:
    """Compute the canonical DF.v1 SHA-256 fingerprint over exact telemetry membership.

    Float values are formatted with `.15g` after rejecting NaN/Inf and normalizing `-0.0`
    to `0.0` to guarantee cross-engine parity between SQLite REAL and PostgreSQL DOUBLE PRECISION.
    """
    norm_site = unicodedata.normalize("NFC", str(site_id).strip().lower())
    norm_atype = unicodedata.normalize("NFC", str(asset_type).strip().lower())
    norm_aid = unicodedata.normalize("NFC", str(asset_id).strip()) if asset_id is not None else None
    norm_start = normalize_utc_timestamp_iso(window_start_utc, field_name="window_start_utc")
    norm_end = normalize_utc_timestamp_iso(window_end_utc, field_name="window_end_utc")

    sel_meta = {
        "site_id": norm_site,
        "asset_type": norm_atype,
        "asset_id": norm_aid,
        "window_start_utc": norm_start,
        "window_end_utc": norm_end,
        "inclusion_criteria": _canonicalize_df_value(inclusion_criteria or {}, field_name="inclusion_criteria"),
    }
    meta_line = json.dumps(sel_meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    from src.connectivity.conflict_resolver import build_scoped_dedup_key

    seen_keys: set[tuple[str, str]] = set()
    normalized_rows: list[tuple[tuple[Any, ...], str]] = []
    for rec in records:
        rec_site = norm_site
        rec_atype = unicodedata.normalize("NFC", str(rec.asset_type).strip().lower())
        rec_aid = unicodedata.normalize("NFC", str(rec.asset_id).strip())
        rec_dedup = unicodedata.normalize(
            "NFC",
            json.dumps(list(build_scoped_dedup_key(rec)), separators=(",", ":"), ensure_ascii=False),
        )
        dedup_pair = (rec_site, rec_dedup)
        if dedup_pair in seen_keys:
            raise StorageIntegrityError(
                f"Duplicate telemetry identity in dataset membership: site={rec_site}, key={rec_dedup}"
            )
        seen_keys.add(dedup_pair)

        rec_sensor = unicodedata.normalize("NFC", str(rec.sensor_name))
        ts_norm = normalize_utc_timestamp_iso(rec.source_timestamp_utc, field_name="source_timestamp_utc")
        payload = {
            "site_id": rec_site,
            "asset_type": rec_atype,
            "asset_id": rec_aid,
            "scoped_dedup_key": rec_dedup,
            "sensor_name": rec_sensor,
            "sensor_value": _canonicalize_df_value(rec.sensor_value, field_name="sensor_value"),
            "expected_unit": unicodedata.normalize("NFC", str(rec.expected_unit)),
            "raw_unit": unicodedata.normalize("NFC", str(rec.raw_unit)) if rec.raw_unit is not None else None,
            "source_timestamp_utc": ts_norm,
            "source_provenance": unicodedata.normalize("NFC", str(rec.source_provenance)),
            "is_simulated": rec.is_simulated,
            "unit_verified": bool(rec.unit_verified),
            "is_valid": bool(rec.is_valid),
            "is_stale": bool(rec.is_stale),
            "is_trusted": bool(rec.is_trusted),
            "validation_issues": _canonicalize_df_value(list(rec.validation_issues), field_name="validation_issues"),
            "metadata": _canonicalize_df_value(dict(rec.metadata), field_name="metadata"),
        }
        sort_key = (
            rec_site,
            rec_atype,
            rec_aid,
            rec_sensor,
            (ts_norm is not None, ts_norm or ""),
            rec_dedup,
        )
        normalized_rows.append(
            (sort_key, json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        )

    normalized_rows.sort(key=lambda item: item[0])
    canonical_doc = "\n".join([DATASET_FINGERPRINT_VERSION, meta_line, *(row_json for _, row_json in normalized_rows)])
    digest = hashlib.sha256(canonical_doc.encode("utf-8")).hexdigest()
    return digest, len(normalized_rows)
