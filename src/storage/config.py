"""Canonical database configuration, path normalization, and conflict detection (Phase 3D.1A)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
from typing import Iterable, Mapping

from src.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    get_schema_version,
    inspect_unversioned_schema,
)
from src.storage.repository import StorageIntegrityError

CANONICAL_DB_ENV_VAR = "MHI_DB_PATH"
LEGACY_AUTH_DB_ENV_VAR = "MHI_AUTH_DB_PATH"
DEFAULT_DB_RELATIVE_PATH = Path("data") / "telemetry_historian.db"

DB_BACKEND_ENV_VAR = "MHI_DB_BACKEND"
SUPPORTED_DB_BACKENDS = ("sqlite", "postgres")
SUPPORTED_PG_SSL_MODES = ("disable", "allow", "prefer", "require", "verify-ca", "verify-full")


class DatabaseConfigError(ValueError):
    """Raised when database path or backend configuration is invalid or malformed."""


class UnsupportedBackendError(DatabaseConfigError):
    """Raised when an unknown or unimplemented database backend is requested."""


class DatabaseConflictError(StorageIntegrityError):
    """Raised when conflicting database paths or multiple populated databases exist."""


@dataclass(frozen=True)
class DatabaseConfig:
    """Authoritative resolved database path and provenance."""

    resolved_path: Path
    source: str
    is_legacy_fallback: bool = False


@dataclass(frozen=True)
class DatabaseInspectionResult:
    """Read-only inspection summary of a SQLite database file."""

    path: Path
    exists: bool
    integrity_ok: bool
    integrity_detail: str
    schema_version: int
    has_auth_tables: bool
    has_historian_tables: bool
    user_count: int
    telemetry_count: int
    is_unversioned_nonempty: bool = False
    error: str | None = None


def _normalize_path_separators(text: str) -> str:
    """Normalize Windows-style relative backslashes to POSIX separators while preserving drive/UNC roots."""
    if text.startswith("\\\\"):
        return text
    if len(text) >= 2 and text[1] == ":" and text[0].isalpha():
        return text
    return text.replace("\\", "/")


def normalize_db_path(
    raw_path: Path | str,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Normalize relative, absolute, and Windows/POSIX database paths deterministically."""
    if raw_path is None:
        raise DatabaseConfigError("Database path cannot be None.")
    text = str(raw_path).strip()
    if not text:
        raise DatabaseConfigError("Database path cannot be empty.")

    # Normalize mixed slashes cleanly before Path construction
    candidate = Path(_normalize_path_separators(text)).expanduser()
    if not candidate.is_absolute():
        anchor = Path(base_dir) if base_dir is not None else Path.cwd()
        candidate = anchor / candidate

    resolved = candidate.resolve(strict=False)
    if resolved.exists() and resolved.is_dir():
        raise DatabaseConfigError(f"Database path points to a directory, not a file: '{resolved}'.")
    return resolved


def resolve_database_config(
    *,
    explicit_path: Path | str | None = None,
    default_path: Path | str | None = None,
    base_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> DatabaseConfig:
    """Resolve the single authoritative SQLite database path with fail-closed conflict detection.

    Precedence:
      1. explicit_path (when non-empty)
      2. MHI_DB_PATH (canonical)
      3. MHI_AUTH_DB_PATH (legacy fallback)
      4. default_path or <base_dir>/data/telemetry_historian.db

    If both MHI_DB_PATH and MHI_AUTH_DB_PATH are set and normalize to different paths,
    raises DatabaseConflictError rather than silently choosing one.
    """
    if explicit_path is not None and str(explicit_path).strip():
        return DatabaseConfig(
            resolved_path=normalize_db_path(explicit_path, base_dir=base_dir),
            source="explicit",
            is_legacy_fallback=False,
        )

    env = environ if environ is not None else os.environ
    raw_canon = env.get(CANONICAL_DB_ENV_VAR)
    raw_legacy = env.get(LEGACY_AUTH_DB_ENV_VAR)

    canon_set = raw_canon is not None and str(raw_canon).strip() != ""
    legacy_set = raw_legacy is not None and str(raw_legacy).strip() != ""

    if canon_set and legacy_set:
        canon_path = normalize_db_path(str(raw_canon), base_dir=base_dir)
        legacy_path = normalize_db_path(str(raw_legacy), base_dir=base_dir)
        if canon_path != legacy_path:
            raise DatabaseConflictError(
                f"Conflicting database paths configured: {CANONICAL_DB_ENV_VAR} and "
                f"{LEGACY_AUTH_DB_ENV_VAR} resolve to different locations. "
                "Unset the legacy variable or run explicit verified migration."
            )
        return DatabaseConfig(
            resolved_path=canon_path,
            source=CANONICAL_DB_ENV_VAR,
            is_legacy_fallback=False,
        )

    if canon_set:
        return DatabaseConfig(
            resolved_path=normalize_db_path(str(raw_canon), base_dir=base_dir),
            source=CANONICAL_DB_ENV_VAR,
            is_legacy_fallback=False,
        )

    if legacy_set:
        return DatabaseConfig(
            resolved_path=normalize_db_path(str(raw_legacy), base_dir=base_dir),
            source=LEGACY_AUTH_DB_ENV_VAR,
            is_legacy_fallback=True,
        )

    fallback = default_path if default_path is not None else DEFAULT_DB_RELATIVE_PATH
    return DatabaseConfig(
        resolved_path=normalize_db_path(fallback, base_dir=base_dir),
        source="default",
        is_legacy_fallback=False,
    )


def inspect_database_file(db_path: Path | str) -> DatabaseInspectionResult:
    """Inspect a SQLite file read-only without creating, migrating, or mutating it."""
    path = normalize_db_path(db_path)
    if not path.exists():
        return DatabaseInspectionResult(
            path=path,
            exists=False,
            integrity_ok=False,
            integrity_detail="missing",
            schema_version=0,
            has_auth_tables=False,
            has_historian_tables=False,
            user_count=0,
            telemetry_count=0,
            error="Database file does not exist.",
        )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
        ic_rows = conn.execute("PRAGMA integrity_check").fetchall()
        ic_str = "; ".join(str(r[0]) for r in ic_rows) if ic_rows else "empty"
        ic_ok = bool(ic_rows) and all(str(r[0]).lower() == "ok" for r in ic_rows)
        schema_ver = get_schema_version(conn)
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        has_auth = {"users", "auth_sessions", "audit_events"}.issubset(tables)
        has_hist = {"telemetry_records", "analysis_snapshots"}.issubset(tables)

        user_cnt = int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]) if "users" in tables else 0
        tel_cnt = (
            int(conn.execute("SELECT COUNT(*) FROM telemetry_records").fetchone()[0])
            if "telemetry_records" in tables
            else 0
        )
        is_empty, _objs = inspect_unversioned_schema(conn)
        is_unversioned_nonempty = (schema_ver == 0) and (not is_empty)
        return DatabaseInspectionResult(
            path=path,
            exists=True,
            integrity_ok=ic_ok,
            integrity_detail=ic_str,
            schema_version=schema_ver,
            has_auth_tables=has_auth,
            has_historian_tables=has_hist,
            user_count=user_cnt,
            telemetry_count=tel_cnt,
            is_unversioned_nonempty=is_unversioned_nonempty,
            error=None if ic_ok else f"SQLite integrity check failed: {ic_str}",
        )
    except sqlite3.DatabaseError as exc:
        return DatabaseInspectionResult(
            path=path,
            exists=True,
            integrity_ok=False,
            integrity_detail="error",
            schema_version=0,
            has_auth_tables=False,
            has_historian_tables=False,
            user_count=0,
            telemetry_count=0,
            error=f"Unable to inspect SQLite database: {exc}",
        )
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def check_database_compatibility(
    resolved_path: Path | str,
    *,
    candidate_other_paths: Iterable[Path | str] = (),
    base_dir: Path | None = None,
) -> DatabaseInspectionResult:
    """Validate target database integrity/schema and detect conflicting populated databases."""
    target = normalize_db_path(resolved_path, base_dir=base_dir)
    info = inspect_database_file(target)

    if info.exists:
        if not info.integrity_ok:
            raise StorageIntegrityError(info.error or f"Integrity check failed for '{target}'.")
        if info.schema_version < 0 or info.schema_version > CURRENT_SCHEMA_VERSION:
            raise StorageIntegrityError(
                f"Unexpected schema version {info.schema_version} (supported 0..{CURRENT_SCHEMA_VERSION})."
            )
        if info.is_unversioned_nonempty:
            raise StorageIntegrityError(
                f"Database '{target}' is non-empty but has no recognized migration history (schema version 0); "
                "refusing automatic migration."
            )

    for raw_other in candidate_other_paths:
        if raw_other is None or not str(raw_other).strip():
            continue
        other = normalize_db_path(raw_other, base_dir=base_dir)
        if other == target:
            continue
        other_info = inspect_database_file(other)
        if not other_info.exists:
            continue
        has_relevant_data = (
            other_info.user_count > 0
            or other_info.telemetry_count > 0
            or other_info.has_auth_tables
            or other_info.has_historian_tables
        )
        if has_relevant_data:
            if not info.exists:
                raise DatabaseConflictError(
                    "Resolved database does not exist while another database contains existing data. "
                    "Refusing to create an empty database or auto-migrate."
                )
            raise DatabaseConflictError(
                "Multiple databases contain existing authentication or historian data. "
                "Automatic merging is prohibited; perform an explicit verified migration."
            )

    return info


@dataclass(frozen=True)
class PostgresConfig:
    """Validated PostgreSQL connection and pool configuration (never exposes secrets in repr)."""

    host: str
    dbname: str
    user: str
    port: int = 5432
    password_env_var: str = "MHI_PG_PASSWORD"
    sslmode: str = "verify-full"
    ca_cert_path: str | None = None
    connect_timeout_sec: float = 10.0
    statement_timeout_ms: int = 30000
    pool_min_size: int = 1
    pool_max_size: int = 10

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise DatabaseConfigError("Postgres host must be a non-empty string.")
        if not isinstance(self.dbname, str) or not self.dbname.strip():
            raise DatabaseConfigError("Postgres dbname must be a non-empty string.")
        if not isinstance(self.user, str) or not self.user.strip():
            raise DatabaseConfigError("Postgres user must be a non-empty string.")
        if not isinstance(self.password_env_var, str) or not self.password_env_var.strip():
            raise DatabaseConfigError("Postgres password_env_var must be a non-empty string.")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not (1 <= self.port <= 65535):
            raise DatabaseConfigError("Postgres port must be an integer between 1 and 65535.")
        if not isinstance(self.sslmode, str) or not self.sslmode.strip():
            raise DatabaseConfigError("Postgres sslmode must be a non-empty string.")
        norm_ssl = self.sslmode.strip().lower()
        if norm_ssl not in SUPPORTED_PG_SSL_MODES:
            raise DatabaseConfigError(
                f"Unsupported Postgres sslmode '{self.sslmode}'. Supported: {SUPPORTED_PG_SSL_MODES}."
            )
        if isinstance(self.connect_timeout_sec, bool) or float(self.connect_timeout_sec) <= 0:
            raise DatabaseConfigError("Postgres connect_timeout_sec must be > 0.")
        if isinstance(self.statement_timeout_ms, bool) or not isinstance(self.statement_timeout_ms, int) or self.statement_timeout_ms < 100:
            raise DatabaseConfigError("Postgres statement_timeout_ms must be an integer >= 100.")
        if isinstance(self.pool_min_size, bool) or not isinstance(self.pool_min_size, int) or self.pool_min_size < 1:
            raise DatabaseConfigError("Postgres pool_min_size must be >= 1.")
        if isinstance(self.pool_max_size, bool) or not isinstance(self.pool_max_size, int) or self.pool_max_size < self.pool_min_size:
            raise DatabaseConfigError("Postgres pool_max_size must be >= pool_min_size.")

        object.__setattr__(self, "host", self.host.strip())
        object.__setattr__(self, "dbname", self.dbname.strip())
        object.__setattr__(self, "user", self.user.strip())
        object.__setattr__(self, "password_env_var", self.password_env_var.strip())
        object.__setattr__(self, "sslmode", norm_ssl)
        if self.ca_cert_path is not None:
            ca_str = str(self.ca_cert_path).strip()
            object.__setattr__(self, "ca_cert_path", ca_str or None)
        object.__setattr__(self, "connect_timeout_sec", float(self.connect_timeout_sec))

    def __repr__(self) -> str:
        return (
            f"PostgresConfig(host={self.host!r}, port={self.port}, dbname={self.dbname!r}, "
            f"user={self.user!r}, sslmode={self.sslmode!r}, password_env_var={self.password_env_var!r})"
        )

    def resolve_password(self, environ: Mapping[str, str] | None = None) -> str:
        """Resolve password from the configured environment variable without logging it."""
        env = environ if environ is not None else os.environ
        val = env.get(self.password_env_var)
        if val is None or not str(val):
            raise DatabaseConfigError(
                f"PostgreSQL password environment variable '{self.password_env_var}' is not set."
            )
        return str(val)


def resolve_db_backend(
    *,
    explicit_backend: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve and validate the configured storage backend ('sqlite' or 'postgres')."""
    if explicit_backend is not None:
        raw = str(explicit_backend).strip().lower()
        if not raw:
            raise UnsupportedBackendError("explicit_backend cannot be empty.")
    else:
        env = environ if environ is not None else os.environ
        raw_env = env.get(DB_BACKEND_ENV_VAR)
        raw = str(raw_env).strip().lower() if raw_env is not None and str(raw_env).strip() else "sqlite"

    if raw not in SUPPORTED_DB_BACKENDS:
        raise UnsupportedBackendError(
            f"Unsupported database backend '{raw}'. Supported values: {SUPPORTED_DB_BACKENDS}."
        )
    return raw


def _parse_int_env(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise DatabaseConfigError(f"Environment variable {name} must be an integer.") from exc


def _parse_float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except ValueError as exc:
        raise DatabaseConfigError(f"Environment variable {name} must be a number.") from exc


def resolve_postgres_config(
    *,
    environ: Mapping[str, str] | None = None,
    environment: str | None = None,
) -> PostgresConfig:
    """Load and validate PostgreSQL configuration from environment variables."""
    env = environ if environ is not None else os.environ
    eff_env = (
        str(environment).strip().lower()
        if environment is not None
        else str(env.get("MHI_ENV") or env.get("MHI_DEPLOYMENT_ENV") or "development").strip().lower()
    )
    default_ssl = "verify-full" if eff_env == "production" else "prefer"

    cfg = PostgresConfig(
        host=str(env.get("MHI_PG_HOST") or ""),
        port=_parse_int_env(env, "MHI_PG_PORT", 5432),
        dbname=str(env.get("MHI_PG_DBNAME") or ""),
        user=str(env.get("MHI_PG_USER") or ""),
        password_env_var=str(env.get("MHI_PG_PASSWORD_ENV_VAR") or "MHI_PG_PASSWORD"),
        sslmode=str(env.get("MHI_PG_SSLMODE") or default_ssl),
        ca_cert_path=env.get("MHI_PG_CA_CERT_PATH"),
        connect_timeout_sec=_parse_float_env(env, "MHI_PG_CONNECT_TIMEOUT_SEC", 10.0),
        statement_timeout_ms=_parse_int_env(env, "MHI_PG_STATEMENT_TIMEOUT_MS", 30000),
        pool_min_size=_parse_int_env(env, "MHI_PG_POOL_MIN_SIZE", 1),
        pool_max_size=_parse_int_env(env, "MHI_PG_POOL_MAX_SIZE", 10),
    )

    if eff_env == "production":
        if cfg.sslmode not in ("verify-ca", "verify-full"):
            raise DatabaseConfigError(
                f"Production PostgreSQL configuration requires sslmode 'verify-ca' or 'verify-full' (got '{cfg.sslmode}')."
            )
        cfg.resolve_password(env)

    if cfg.ca_cert_path is not None and not Path(cfg.ca_cert_path).is_file():
        raise DatabaseConfigError(f"PostgreSQL CA certificate file not found: '{cfg.ca_cert_path}'.")
    return cfg
