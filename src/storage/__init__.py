"""Persistent Industrial Telemetry Historian package (Phase 3A)."""

from src.storage.config import (
    CANONICAL_DB_ENV_VAR,
    DB_BACKEND_ENV_VAR,
    DEFAULT_DB_RELATIVE_PATH,
    LEGACY_AUTH_DB_ENV_VAR,
    SUPPORTED_DB_BACKENDS,
    DatabaseConfig,
    DatabaseConfigError,
    DatabaseConflictError,
    DatabaseInspectionResult,
    PostgresConfig,
    UnsupportedBackendError,
    check_database_compatibility,
    inspect_database_file,
    normalize_db_path,
    resolve_database_config,
    resolve_db_backend,
    resolve_postgres_config,
)
from src.storage.factory import create_repository
from src.storage.migrations import CURRENT_SCHEMA_VERSION, apply_migrations
from src.storage.postgres_migrations import (
    POSTGRES_SCHEMA_VERSION,
    apply_postgres_migrations,
    get_postgres_schema_version,
)
from src.storage.query_service import HistoricalQueryService
from src.storage.repository import (
    AdapterHealthRecord,
    AnalysisResultRecord,
    BackupResult,
    DuplicateEntityError,
    KeysetPaginationCursor,
    RestoreResult,
    RetentionPolicy,
    RetentionReport,
    SecurityRepository,
    StorageHealthStatus,
    StorageIntegrityError,
    StoragePersistenceError,
    StorageTransientError,
    TelemetryPageResult,
    TelemetryRepository,
    TelemetryWindowQuery,
    WorkerStatusRecord,
)
from src.storage.sqlite_repository import SQLiteTelemetryRepository

__all__ = [
    "AdapterHealthRecord",
    "AnalysisResultRecord",
    "BackupResult",
    "CANONICAL_DB_ENV_VAR",
    "CURRENT_SCHEMA_VERSION",
    "DB_BACKEND_ENV_VAR",
    "DEFAULT_DB_RELATIVE_PATH",
    "DatabaseConfig",
    "DatabaseConfigError",
    "DatabaseConflictError",
    "DatabaseInspectionResult",
    "DuplicateEntityError",
    "HistoricalQueryService",
    "KeysetPaginationCursor",
    "LEGACY_AUTH_DB_ENV_VAR",
    "POSTGRES_SCHEMA_VERSION",
    "PostgresConfig",
    "PostgresTelemetryRepository",
    "RestoreResult",
    "RetentionPolicy",
    "RetentionReport",
    "SQLiteTelemetryRepository",
    "SUPPORTED_DB_BACKENDS",
    "SecurityRepository",
    "StorageHealthStatus",
    "StorageIntegrityError",
    "StoragePersistenceError",
    "StorageTransientError",
    "TelemetryPageResult",
    "TelemetryRepository",
    "TelemetryWindowQuery",
    "UnsupportedBackendError",
    "WorkerStatusRecord",
    "apply_migrations",
    "apply_postgres_migrations",
    "check_database_compatibility",
    "create_repository",
    "get_postgres_schema_version",
    "inspect_database_file",
    "normalize_db_path",
    "resolve_database_config",
    "resolve_db_backend",
    "resolve_postgres_config",
]


def __getattr__(name: str):
    if name == "PostgresTelemetryRepository":
        from src.storage.postgres_repository import PostgresTelemetryRepository

        return PostgresTelemetryRepository
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
