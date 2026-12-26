"""Repository factory for backend selection without circular imports (Stage 3D.3C.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from src.storage.config import (
    PostgresConfig,
    check_database_compatibility,
    inspect_database_file,
    resolve_database_config,
    resolve_db_backend,
    resolve_postgres_config,
)
from src.storage.repository import StorageIntegrityError, TelemetryRepository
from src.storage.sqlite_repository import SQLiteTelemetryRepository


def create_repository(
    *,
    explicit_backend: str | None = None,
    explicit_db_path: Path | str | None = None,
    default_db_path: Path | str | None = None,
    base_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
    postgres_config: PostgresConfig | None = None,
    postgres_dsn: str | None = None,
    environment: str | None = None,
    timeout_sec: float = 10.0,
    busy_timeout_ms: int = 5000,
    initialize: bool = False,
    require_existing_sqlite: bool = False,
    check_sqlite_compatibility: bool = False,
) -> TelemetryRepository:
    """Create the configured storage repository (SQLite or PostgreSQL).

    The returned repository implements both TelemetryRepository and SecurityRepository.
    Never silently falls back to SQLite when PostgreSQL is explicitly selected.
    """
    backend = resolve_db_backend(explicit_backend=explicit_backend, environ=environ)
    if backend == "postgres":
        from src.storage.postgres_repository import PostgresTelemetryRepository

        if postgres_dsn is not None:
            pg_repo = PostgresTelemetryRepository(dsn=postgres_dsn, config=postgres_config)
        else:
            pg_cfg = (
                postgres_config
                if postgres_config is not None
                else resolve_postgres_config(environ=environ, environment=environment)
            )
            pw = pg_cfg.resolve_password(environ)
            pg_repo = PostgresTelemetryRepository(config=pg_cfg, password=pw)
        if initialize:
            pg_repo.initialize()
        return pg_repo

    cfg = resolve_database_config(
        explicit_path=explicit_db_path,
        default_path=default_db_path,
        base_dir=base_dir,
        environ=environ,
    )
    if check_sqlite_compatibility:
        info = check_database_compatibility(cfg.resolved_path, base_dir=base_dir)
    elif require_existing_sqlite:
        info = inspect_database_file(cfg.resolved_path)
    else:
        info = None

    if require_existing_sqlite and info is not None:
        if not info.exists:
            raise StorageIntegrityError(
                f"Configured SQLite database does not exist: '{cfg.resolved_path}'."
            )
        if not info.integrity_ok:
            raise StorageIntegrityError(
                info.error or f"Configured SQLite database failed integrity verification: '{cfg.resolved_path}'."
            )

    repo = SQLiteTelemetryRepository(
        cfg.resolved_path,
        timeout_sec=timeout_sec,
        busy_timeout_ms=busy_timeout_ms,
    )
    if initialize:
        repo.initialize()
    return repo
