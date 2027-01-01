"""PostgreSQL TelemetryRepository & SecurityRepository implementation (Stage 3D.3C.2)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator
import uuid

try:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb
    import psycopg_pool
    _PSYCOPG_IMPORT_ERROR: Exception | None = None
except ImportError as exc:  # pragma: no cover - e.g., OS Application Control blocking libpq DLL
    psycopg = None  # type: ignore[assignment]
    dict_row = None  # type: ignore[assignment]
    Jsonb = None  # type: ignore[assignment]
    psycopg_pool = None  # type: ignore[assignment]
    _PSYCOPG_IMPORT_ERROR = exc

from src.connectivity.conflict_resolver import build_scoped_dedup_key, record_source_identity_key
from src.connectivity.models import (
    AnalysisApprovalToken,
    ConflictCategory,
    NormalizedTelemetryRecord,
    TelemetryConflict,
)
from src.security.models import normalize_site_id
from src.storage.config import PostgresConfig
from src.storage.postgres_migrations import POSTGRES_SCHEMA_VERSION, apply_postgres_migrations, get_postgres_schema_version
from src.storage.repository import (
    AdapterHealthRecord,
    AnalysisResultRecord,
    BackupResult,
    DuplicateEntityError,
    KeysetPaginationCursor,
    RestoreResult,
    RetentionPolicy,
    RetentionReport,
    StorageHealthStatus,
    StorageIntegrityError,
    StoragePersistenceError,
    StorageTransientError,
    TelemetryPageResult,
    TelemetryRepository,
    TelemetryWindowQuery,
    WorkerStatusRecord,
)
from src.telemetry_trust import PreparedAnalysisSnapshot

# Fixed 64-bit advisory lock key ("MHI_ADMI") for last-active-administrator serialization.
_LAST_ADMIN_LOCK_KEY = 5568621417410874701


def _serialize_dedup_key(rec: NormalizedTelemetryRecord) -> str:
    return json.dumps(list(build_scoped_dedup_key(rec)), separators=(",", ":"), allow_nan=False)


def _dt_to_utc_iso(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    return str(val)


def _parse_json_col(val: Any) -> Any:
    if isinstance(val, str):
        return json.loads(val)
    return val


def map_postgres_error(exc: Exception, context: str) -> StoragePersistenceError:
    """Map PostgreSQL / Psycopg errors to backend-agnostic storage exceptions."""
    if psycopg_pool is not None and isinstance(exc, psycopg_pool.PoolTimeout):
        return StorageTransientError(f"PostgreSQL pool timeout during {context}: {exc}")
    sqlstate = getattr(exc, "sqlstate", None)
    if sqlstate == "23505":
        return DuplicateEntityError(f"Duplicate entity during {context}: {exc}")
    if sqlstate in ("23503", "23502", "23514"):
        return StorageIntegrityError(f"Integrity error ({sqlstate}) during {context}: {exc}")
    if sqlstate in ("40001", "40P01", "55P03", "57014"):
        return StorageTransientError(f"Transient PostgreSQL error ({sqlstate}) during {context}: {exc}")
    if psycopg is not None and isinstance(exc, psycopg.OperationalError):
        return StorageTransientError(f"PostgreSQL operational/connection error during {context}: {exc}")
    if psycopg is not None and isinstance(exc, psycopg.Error):
        return StoragePersistenceError(f"PostgreSQL persistence error during {context}: {exc}")
    return StoragePersistenceError(f"Persistence error during {context}: {exc}")


class PostgresTelemetryRepository(TelemetryRepository):
    """Thread-safe, pooled PostgreSQL repository implementing TelemetryRepository & SecurityRepository."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        config: PostgresConfig | None = None,
        password: str | None = None,
    ) -> None:
        if dsn is None and config is None:
            raise ValueError("Either dsn or config must be provided to PostgresTelemetryRepository.")
        self._dsn = dsn
        self._config = config
        self._password = password
        self._pool: psycopg_pool.ConnectionPool | None = None

    def _build_conninfo_and_kwargs(self) -> tuple[str, dict[str, Any]]:
        if self._dsn is not None:
            return self._dsn, {
                "min_size": self._config.pool_min_size if self._config else 1,
                "max_size": self._config.pool_max_size if self._config else 10,
                "timeout": self._config.connect_timeout_sec if self._config else 10.0,
            }
        assert self._config is not None
        pw = self._password if self._password is not None else self._config.resolve_password()
        conninfo = psycopg.conninfo.make_conninfo(
            host=self._config.host,
            port=self._config.port,
            dbname=self._config.dbname,
            user=self._config.user,
            password=pw,
            sslmode=self._config.sslmode,
            connect_timeout=int(max(1, round(self._config.connect_timeout_sec))),
            **({"sslrootcert": self._config.ca_cert_path} if self._config.ca_cert_path else {}),
        )
        return conninfo, {
            "min_size": self._config.pool_min_size,
            "max_size": self._config.pool_max_size,
            "timeout": self._config.connect_timeout_sec,
        }

    def initialize(self) -> None:
        """Open bounded ConnectionPool, verify connectivity, and apply PostgreSQL schema migrations."""
        if _PSYCOPG_IMPORT_ERROR is not None:
            raise StoragePersistenceError(
                f"PostgreSQL driver (psycopg/libpq) is unavailable: {_PSYCOPG_IMPORT_ERROR}"
            ) from _PSYCOPG_IMPORT_ERROR
        if self._pool is not None:
            return
        conninfo, pool_kw = self._build_conninfo_and_kwargs()
        stmt_timeout_ms = self._config.statement_timeout_ms if self._config else 30000

        def _configure_conn(conn: psycopg.Connection[Any]) -> None:
            conn.row_factory = dict_row
            conn.execute("SET TIME ZONE 'UTC'")
            conn.execute(f"SET statement_timeout = {int(stmt_timeout_ms)}")
            conn.commit()

        pool: psycopg_pool.ConnectionPool | None = None
        try:
            pool = psycopg_pool.ConnectionPool(
                conninfo=conninfo,
                min_size=pool_kw["min_size"],
                max_size=pool_kw["max_size"],
                timeout=pool_kw["timeout"],
                open=True,
                configure=_configure_conn,
                check=psycopg_pool.ConnectionPool.check_connection,
            )
            pool.wait(timeout=pool_kw["timeout"])
            with pool.connection() as conn:
                apply_postgres_migrations(conn)
            self._pool = pool
        except Exception as exc:
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
            if isinstance(exc, (StorageIntegrityError, StoragePersistenceError, ValueError)):
                raise
            raise map_postgres_error(exc, "initialize") from exc

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            finally:
                self._pool = None

    def __enter__(self) -> PostgresTelemetryRepository:
        self.initialize()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_pool(self) -> psycopg_pool.ConnectionPool:
        if self._pool is None:
            raise StoragePersistenceError("PostgresTelemetryRepository is not initialized or is closed.")
        return self._pool

    @contextmanager
    def _connection(self) -> Iterator[psycopg.Connection[Any]]:
        pool = self._require_pool()
        try:
            with pool.connection() as conn:
                yield conn
        except (psycopg.Error, psycopg_pool.PoolTimeout) as exc:
            raise map_postgres_error(exc, "pool_checkout") from exc

    def check_storage_health(self) -> StorageHealthStatus:
        checked_at = datetime.now(timezone.utc).isoformat()
        if self._pool is None:
            return StorageHealthStatus(
                healthy=False,
                integrity_check_result="disconnected",
                schema_version=0,
                journal_mode="postgresql",
                foreign_keys_enabled=False,
                db_size_bytes=0,
                checked_at_utc=checked_at,
                error_detail="PostgresTelemetryRepository is not initialized or is closed.",
            )
        try:
            with self._connection() as conn:
                conn.execute("SELECT 1").fetchone()
                ver = get_postgres_schema_version(conn)
                sz_row = conn.execute("SELECT pg_database_size(current_database()) AS sz").fetchone()
                db_size = int(sz_row["sz"]) if sz_row else 0
            healthy = ver == POSTGRES_SCHEMA_VERSION
            return StorageHealthStatus(
                healthy=healthy,
                integrity_check_result="ok" if healthy else f"schema_mismatch:{ver}",
                schema_version=ver,
                journal_mode="postgresql",
                foreign_keys_enabled=True,
                db_size_bytes=db_size,
                checked_at_utc=checked_at,
                error_detail=None if healthy else f"schema_version={ver} (expected {POSTGRES_SCHEMA_VERSION})",
            )
        except Exception as exc:
            return StorageHealthStatus(
                healthy=False,
                integrity_check_result="error",
                schema_version=0,
                journal_mode="postgresql",
                foreign_keys_enabled=False,
                db_size_bytes=0,
                checked_at_utc=checked_at,
                error_detail=str(exc),
            )

    @staticmethod
    def _row_to_record(row: dict[str, Any]) -> NormalizedTelemetryRecord:
        issues = tuple(_parse_json_col(row["validation_issues_json"]))
        meta_raw = _parse_json_col(row["metadata_json"])
        meta = tuple((str(p[0]), str(p[1])) for p in meta_raw)
        sim_raw = row["is_simulated"]
        is_sim = None if sim_raw is None else bool(sim_raw)
        return NormalizedTelemetryRecord(
            asset_type=str(row["asset_type"]),
            asset_id=str(row["asset_id"]),
            sensor_name=str(row["sensor_name"]),
            sensor_value=float(row["sensor_value"]) if row["sensor_value"] is not None else None,
            expected_unit=str(row["expected_unit"]),
            raw_unit=row["raw_unit"],
            source_timestamp=row["source_timestamp"],
            received_timestamp=str(_dt_to_utc_iso(row["received_timestamp"])),
            source_protocol=str(row["source_protocol"]),
            source_endpoint_id=str(row["source_endpoint_id"]),
            source_quality=str(row["source_quality"]),
            message_id=row["message_id"],
            is_valid=bool(row["is_valid"]),
            is_stale=bool(row["is_stale"]),
            is_trusted=bool(row["is_trusted"]),
            validation_issues=issues,
            metadata=meta,
            source_provenance=str(row["source_provenance"]),
            is_simulated=is_sim,
            unit_verified=bool(row["unit_verified"]),
            source_timestamp_utc=_dt_to_utc_iso(row["source_timestamp_utc"]),
            timezone_status=str(row["timezone_status"]),
            connection_id=row["connection_id"],
        )

    def save_telemetry_records(
        self, records: Iterable[NormalizedTelemetryRecord], *, site_id: str = "default"
    ) -> dict[str, int]:
        rec_list = list(records)
        if not rec_list:
            return {"inserted": 0, "duplicates": 0, "total": 0}
        eff_site = normalize_site_id(site_id)
        now_utc = datetime.now(timezone.utc)
        inserted = 0
        duplicates = 0

        with self._connection() as conn:
            try:
                with conn.transaction():
                    for rec in rec_list:
                        if not isinstance(rec, NormalizedTelemetryRecord):
                            raise TypeError(f"Expected NormalizedTelemetryRecord, got {type(rec).__name__}.")
                        dedup_key_str = _serialize_dedup_key(rec)
                        existing = conn.execute(
                            "SELECT id FROM telemetry_records WHERE site_id = %s AND scoped_dedup_key = %s",
                            (eff_site, dedup_key_str),
                        ).fetchone()
                        if existing is not None:
                            duplicates += 1
                            conn.execute(
                                """
                                INSERT INTO duplicate_arrivals (
                                    site_id, telemetry_record_id, scoped_dedup_key, source_identity,
                                    message_id, source_timestamp, received_timestamp, recorded_at_utc
                                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                                """,
                                (
                                    eff_site,
                                    int(existing["id"]),
                                    dedup_key_str,
                                    record_source_identity_key(rec),
                                    rec.message_id,
                                    rec.source_timestamp,
                                    rec.received_timestamp,
                                    now_utc,
                                ),
                            )
                            continue

                        conn.execute(
                            """
                            INSERT INTO telemetry_records (
                                site_id, scoped_dedup_key, asset_type, asset_id, sensor_name, sensor_value,
                                expected_unit, raw_unit, source_timestamp, received_timestamp,
                                source_timestamp_utc, timezone_status, source_protocol,
                                source_endpoint_id, connection_id, source_quality, message_id,
                                source_provenance, is_simulated, unit_verified, is_valid,
                                is_stale, is_trusted, validation_issues_json, metadata_json, created_at_utc
                            ) VALUES (
                                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, %s, %s, %s
                            )
                            """,
                            (
                                eff_site,
                                dedup_key_str,
                                str(rec.asset_type).strip().lower(),
                                str(rec.asset_id).strip(),
                                rec.sensor_name,
                                rec.sensor_value,
                                rec.expected_unit,
                                rec.raw_unit,
                                rec.source_timestamp,
                                rec.received_timestamp,
                                rec.source_timestamp_utc,
                                rec.timezone_status,
                                rec.source_protocol,
                                rec.source_endpoint_id,
                                rec.connection_id,
                                rec.source_quality,
                                rec.message_id,
                                rec.source_provenance,
                                rec.is_simulated,
                                bool(rec.unit_verified),
                                bool(rec.is_valid),
                                bool(rec.is_stale),
                                bool(rec.is_trusted),
                                Jsonb(list(rec.validation_issues)),
                                Jsonb([list(pair) for pair in rec.metadata]),
                                now_utc,
                            ),
                        )
                        inserted += 1
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "save_telemetry_records") from exc
        return {"inserted": inserted, "duplicates": duplicates, "total": len(rec_list)}

    def get_telemetry_records(
        self,
        asset_type: str,
        asset_id: str,
        *,
        limit: int | None = None,
        site_id: str = "default",
    ) -> list[NormalizedTelemetryRecord]:
        eff_site = normalize_site_id(site_id)
        atype = str(asset_type).strip().lower()
        aid = str(asset_id).strip()
        with self._connection() as conn:
            if limit is not None and limit > 0:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM telemetry_records
                        WHERE site_id = %s AND asset_type = %s AND asset_id = %s
                        ORDER BY id DESC LIMIT %s
                    ) sub ORDER BY id ASC
                    """,
                    (eff_site, atype, aid, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM telemetry_records
                    WHERE site_id = %s AND asset_type = %s AND asset_id = %s
                    ORDER BY id ASC
                    """,
                    (eff_site, atype, aid),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def query_telemetry_window(self, query: TelemetryWindowQuery) -> TelemetryPageResult:
        if not isinstance(query, TelemetryWindowQuery):
            raise TypeError("query must be a TelemetryWindowQuery instance.")
        eff_site = normalize_site_id(query.site_id)
        clauses = ["site_id = %s", "asset_type = %s", "asset_id = %s"]
        params: list[Any] = [eff_site, query.asset_type, query.asset_id]

        if query.sensor_names:
            clauses.append("sensor_name = ANY(%s)")
            params.append(list(query.sensor_names))

        with self._connection() as conn:
            if query.include_unaligned:
                clauses.append("source_timestamp_utc IS NULL")
                if query.unaligned_cursor_id is not None:
                    clauses.append("id > %s")
                    params.append(int(query.unaligned_cursor_id))
                where_sql = " AND ".join(clauses)
                params.append(int(query.page_size) + 1)
                rows = conn.execute(
                    f"SELECT * FROM telemetry_records WHERE {where_sql} ORDER BY id ASC LIMIT %s",
                    tuple(params),
                ).fetchall()
                has_more = len(rows) > query.page_size
                page_rows = rows[: query.page_size]
                next_unaligned_id = int(page_rows[-1]["id"]) if has_more and page_rows else None
                return TelemetryPageResult(
                    records=tuple(self._row_to_record(r) for r in page_rows),
                    next_cursor=None,
                    has_more=has_more,
                    page_size=query.page_size,
                    include_unaligned=True,
                    next_unaligned_cursor_id=next_unaligned_id,
                )

            clauses.append("source_timestamp_utc IS NOT NULL")
            if query.start_utc is not None:
                clauses.append("source_timestamp_utc >= %s")
                params.append(query.start_utc)
            if query.end_utc is not None:
                clauses.append("source_timestamp_utc < %s")
                params.append(query.end_utc)
            if query.cursor is not None:
                clauses.append(
                    "(source_timestamp_utc > %s OR (source_timestamp_utc = %s AND id > %s))"
                )
                params.extend(
                    [
                        query.cursor.cursor_source_timestamp_utc,
                        query.cursor.cursor_source_timestamp_utc,
                        int(query.cursor.cursor_id),
                    ]
                )
            where_sql = " AND ".join(clauses)
            params.append(int(query.page_size) + 1)
            rows = conn.execute(
                f"""
                SELECT * FROM telemetry_records
                WHERE {where_sql}
                ORDER BY source_timestamp_utc ASC, id ASC
                LIMIT %s
                """,
                tuple(params),
            ).fetchall()

        has_more = len(rows) > query.page_size
        page_rows = rows[: query.page_size]
        next_cursor = (
            KeysetPaginationCursor(
                cursor_source_timestamp_utc=str(_dt_to_utc_iso(page_rows[-1]["source_timestamp_utc"])),
                cursor_id=int(page_rows[-1]["id"]),
            )
            if has_more and page_rows
            else None
        )
        return TelemetryPageResult(
            records=tuple(self._row_to_record(r) for r in page_rows),
            next_cursor=next_cursor,
            has_more=has_more,
            page_size=query.page_size,
            include_unaligned=False,
        )

    def get_duplicate_arrivals(
        self, asset_type: str, asset_id: str, *, site_id: str = "default"
    ) -> list[dict[str, Any]]:
        eff_site = normalize_site_id(site_id)
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT d.* FROM duplicate_arrivals d
                JOIN telemetry_records t ON d.telemetry_record_id = t.id
                WHERE d.site_id = %s AND t.site_id = %s AND t.asset_type = %s AND t.asset_id = %s
                ORDER BY d.id ASC
                """,
                (eff_site, eff_site, str(asset_type).strip().lower(), str(asset_id).strip()),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["received_timestamp"] = _dt_to_utc_iso(d.get("received_timestamp"))
            d["recorded_at_utc"] = _dt_to_utc_iso(d.get("recorded_at_utc"))
            out.append(d)
        return out

    def save_conflicts(
        self, conflicts: Iterable[TelemetryConflict], *, site_id: str = "default"
    ) -> int:
        conflict_list = list(conflicts)
        if not conflict_list:
            return 0
        eff_site = normalize_site_id(site_id)
        now_utc = datetime.now(timezone.utc)
        saved = 0
        with self._connection() as conn:
            try:
                with conn.transaction():
                    for c in conflict_list:
                        dedup_keys = [_serialize_dedup_key(r) for r in c.records]
                        conn.execute(
                            """
                            INSERT INTO telemetry_conflicts (
                                conflict_id, site_id, category, asset_type, asset_id, sensor_name,
                                aligned_timestamp_utc, blocking, details, record_dedup_keys_json, created_at_utc
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (conflict_id) DO NOTHING
                            """,
                            (
                                c.conflict_id,
                                eff_site,
                                c.category.value,
                                str(c.asset_type).strip().lower(),
                                str(c.asset_id).strip(),
                                c.sensor_name,
                                c.aligned_timestamp_utc,
                                bool(c.blocking),
                                c.details,
                                Jsonb(dedup_keys),
                                now_utc,
                            ),
                        )
                        saved += 1
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "save_conflicts") from exc
        return saved

    def get_conflicts(
        self, asset_type: str, asset_id: str, *, site_id: str = "default"
    ) -> list[TelemetryConflict]:
        eff_site = normalize_site_id(site_id)
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM telemetry_conflicts
                WHERE site_id = %s AND asset_type = %s AND asset_id = %s
                ORDER BY created_at_utc ASC, conflict_id ASC
                """,
                (eff_site, str(asset_type).strip().lower(), str(asset_id).strip()),
            ).fetchall()
            out: list[TelemetryConflict] = []
            for row in rows:
                dedup_keys = _parse_json_col(row["record_dedup_keys_json"])
                linked_recs: list[NormalizedTelemetryRecord] = []
                for dk in dedup_keys:
                    rec_row = conn.execute(
                        "SELECT * FROM telemetry_records WHERE site_id = %s AND scoped_dedup_key = %s",
                        (eff_site, dk),
                    ).fetchone()
                    if rec_row is not None:
                        linked_recs.append(self._row_to_record(rec_row))
                out.append(
                    TelemetryConflict(
                        conflict_id=str(row["conflict_id"]),
                        category=ConflictCategory(row["category"]),
                        asset_type=str(row["asset_type"]),
                        asset_id=str(row["asset_id"]),
                        sensor_name=str(row["sensor_name"]),
                        aligned_timestamp_utc=_dt_to_utc_iso(row["aligned_timestamp_utc"]),
                        records=tuple(linked_recs),
                        blocking=bool(row["blocking"]),
                        details=str(row["details"]),
                    )
                )
        return out

    def save_prepared_snapshot(self, prepared: PreparedAnalysisSnapshot) -> str:
        eff_site = normalize_site_id(getattr(prepared, "site_id", "default"))
        now_utc = datetime.now(timezone.utc)
        align_obj = {
            "mode": prepared.alignment_config.mode.value,
            "tolerance_sec": prepared.alignment_config.tolerance_sec,
            "multi_candidate_policy": prepared.alignment_config.multi_candidate_policy.value,
            "nearest_tie_breaker": prepared.alignment_config.nearest_tie_breaker.value,
            "algo_version": prepared.alignment_config.algo_version,
        }
        policies_obj = [
            {
                "sensor_name": p.sensor_name,
                "pinned_source_key": p.pinned_source_key,
                "time_ranges": [asdict(r) for r in p.time_ranges],
            }
            for p in prepared.source_policies
        ]
        trust_obj = asdict(prepared.trust_report)
        all_recs = list(prepared.policy_evaluation.selected_records) + list(
            prepared.policy_evaluation.superseded_records
        )

        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO analysis_snapshots (
                            snapshot_hash, site_id, asset_type, asset_id, alignment_config_json,
                            source_policies_json, trust_report_json, ready_for_approval,
                            blocking_reasons_json, window_start_utc, window_end_utc, created_at_utc
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (snapshot_hash) DO NOTHING
                        """,
                        (
                            prepared.snapshot_hash,
                            eff_site,
                            prepared.asset_type,
                            prepared.asset_id,
                            Jsonb(align_obj),
                            Jsonb(policies_obj),
                            Jsonb(trust_obj),
                            bool(prepared.ready_for_approval),
                            Jsonb(list(prepared.blocking_reasons)),
                            prepared.window_start_utc,
                            prepared.window_end_utc,
                            now_utc,
                        ),
                    )
                    for rec in all_recs:
                        dk = _serialize_dedup_key(rec)
                        rec_row = conn.execute(
                            "SELECT id FROM telemetry_records WHERE site_id = %s AND scoped_dedup_key = %s",
                            (eff_site, dk),
                        ).fetchone()
                        if rec_row is None:
                            raise StoragePersistenceError(
                                f"Cannot link snapshot '{prepared.snapshot_hash}' to unpersisted telemetry record '{dk}'."
                            )
                        conn.execute(
                            """
                            INSERT INTO snapshot_telemetry_links (snapshot_hash, telemetry_record_id)
                            VALUES (%s, %s)
                            ON CONFLICT (snapshot_hash, telemetry_record_id) DO NOTHING
                            """,
                            (prepared.snapshot_hash, int(rec_row["id"])),
                        )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "save_prepared_snapshot") from exc
        return prepared.snapshot_hash

    def get_snapshot_metadata(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> dict[str, Any] | None:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_snapshots WHERE snapshot_hash = %s AND site_id = %s",
                (snapshot_hash, norm_site),
            ).fetchone()
        if row is None:
            return None
        return {
            "snapshot_hash": row["snapshot_hash"],
            "site_id": row["site_id"],
            "asset_type": row["asset_type"],
            "asset_id": row["asset_id"],
            "alignment_config": _parse_json_col(row["alignment_config_json"]),
            "source_policies": _parse_json_col(row["source_policies_json"]),
            "trust_report": _parse_json_col(row["trust_report_json"]),
            "ready_for_approval": bool(row["ready_for_approval"]),
            "blocking_reasons": _parse_json_col(row["blocking_reasons_json"]),
            "window_start_utc": _dt_to_utc_iso(row["window_start_utc"]),
            "window_end_utc": _dt_to_utc_iso(row["window_end_utc"]),
            "created_at_utc": _dt_to_utc_iso(row["created_at_utc"]),
        }

    def get_snapshot_telemetry_records(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[NormalizedTelemetryRecord]:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT t.* FROM telemetry_records t
                JOIN snapshot_telemetry_links l ON t.id = l.telemetry_record_id
                JOIN analysis_snapshots s ON l.snapshot_hash = s.snapshot_hash
                WHERE l.snapshot_hash = %s AND s.site_id = %s AND t.site_id = %s
                ORDER BY t.id ASC
                """,
                (snapshot_hash, norm_site, norm_site),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    @staticmethod
    def _insert_audit_event_in_tx(
        conn: psycopg.Connection[Any],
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
    ) -> str:
        from src.security.audit_log import prepare_audit_event_payload

        payload = prepare_audit_event_payload(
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
        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, occurred_at_utc, actor_user_id, actor_username, actor_role,
                action, resource_type, resource_id, outcome, snapshot_hash,
                approval_token_id, correlation_id, metadata_json, site_id
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                payload["event_id"],
                payload["occurred_at_utc"],
                payload["actor_user_id"],
                payload["actor_username"],
                payload["actor_role"],
                payload["action"],
                payload["resource_type"],
                payload["resource_id"],
                payload["outcome"],
                payload["snapshot_hash"],
                payload["approval_token_id"],
                payload["correlation_id"],
                Jsonb(payload["metadata"]),
                payload["site_id"],
            ),
        )
        return str(payload["event_id"])

    def save_approval_token(self, token: AnalysisApprovalToken) -> int:
        eff_site = normalize_site_id(getattr(token, "site_id", "default"))
        with self._connection() as conn:
            try:
                with conn.transaction():
                    snap = conn.execute(
                        "SELECT site_id FROM analysis_snapshots WHERE snapshot_hash = %s",
                        (token.snapshot_hash,),
                    ).fetchone()
                    if snap is not None and str(snap["site_id"]) != eff_site:
                        raise StoragePersistenceError(
                            f"Approval token site_id '{eff_site}' does not match snapshot site_id '{snap['site_id']}'."
                        )
                    cur = conn.execute(
                        """
                        INSERT INTO approval_tokens (
                            snapshot_hash, site_id, asset_type, asset_id, approved_at_utc,
                            alignment_algo_version, units_confirmed,
                            approved_by_user_id, approved_by_username, approved_role
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING token_id
                        """,
                        (
                            token.snapshot_hash,
                            eff_site,
                            token.asset_type,
                            token.asset_id,
                            token.approved_at_utc,
                            token.alignment_algo_version,
                            bool(token.units_confirmed),
                            token.approved_by_user_id,
                            token.approved_by_username,
                            token.approved_role,
                        ),
                    ).fetchone()
                    token_id = int(cur["token_id"])
                    self._insert_audit_event_in_tx(
                        conn,
                        action="SNAPSHOT_APPROVED",
                        resource_type="analysis_snapshot",
                        resource_id=f"{token.asset_type}:{token.asset_id}",
                        outcome="SUCCESS",
                        actor_user_id=token.approved_by_user_id,
                        actor_username=token.approved_by_username or token.attribution_label,
                        actor_role=token.approved_role,
                        snapshot_hash=token.snapshot_hash,
                        approval_token_id=token_id,
                        metadata={"attribution": token.attribution_label},
                        site_id=eff_site,
                    )
                    return token_id
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "save_approval_token") from exc

    def get_approval_tokens(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[AnalysisApprovalToken]:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM approval_tokens WHERE snapshot_hash = %s AND site_id = %s ORDER BY token_id ASC",
                (snapshot_hash, norm_site),
            ).fetchall()
        return [
            AnalysisApprovalToken(
                asset_type=str(r["asset_type"]),
                asset_id=str(r["asset_id"]),
                snapshot_hash=str(r["snapshot_hash"]),
                approved_at_utc=str(_dt_to_utc_iso(r["approved_at_utc"])),
                alignment_algo_version=str(r["alignment_algo_version"]),
                units_confirmed=bool(r["units_confirmed"]),
                approved_by_user_id=r["approved_by_user_id"],
                approved_by_username=r["approved_by_username"],
                approved_role=r["approved_role"],
                approval_token_id=int(r["token_id"]),
                site_id=str(r["site_id"]),
            )
            for r in rows
        ]

    def save_analysis_result(self, result: AnalysisResultRecord) -> int:
        eff_site = normalize_site_id(getattr(result, "site_id", "default"))
        now_utc = result.created_at_utc or datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    snap = conn.execute(
                        "SELECT site_id FROM analysis_snapshots WHERE snapshot_hash = %s",
                        (result.snapshot_hash,),
                    ).fetchone()
                    if snap is not None and str(snap["site_id"]) != eff_site:
                        raise StoragePersistenceError(
                            f"Analysis result site_id '{eff_site}' does not match snapshot site_id '{snap['site_id']}'."
                        )
                    tok = conn.execute(
                        "SELECT site_id FROM approval_tokens WHERE token_id = %s",
                        (int(result.approval_token_id),),
                    ).fetchone()
                    if tok is not None and str(tok["site_id"]) != eff_site:
                        raise StoragePersistenceError(
                            f"Analysis result site_id '{eff_site}' does not match approval token site_id '{tok['site_id']}'."
                        )
                    cur = conn.execute(
                        """
                        INSERT INTO analysis_results (
                            snapshot_hash, approval_token_id, site_id, asset_type, asset_id,
                            overall_status, maintenance_urgency, maintenance_decision_trust,
                            result_payload_json, report_ref, created_at_utc,
                            executed_by_user_id, executed_by_username, executed_role
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING result_id
                        """,
                        (
                            result.snapshot_hash,
                            int(result.approval_token_id),
                            eff_site,
                            result.asset_type,
                            result.asset_id,
                            result.overall_status,
                            result.maintenance_urgency,
                            result.maintenance_decision_trust,
                            result.result_payload_json,
                            result.report_ref,
                            now_utc,
                            result.executed_by_user_id,
                            result.executed_by_username,
                            result.executed_role,
                        ),
                    ).fetchone()
                    rid = int(cur["result_id"])
                    self._insert_audit_event_in_tx(
                        conn,
                        action="ANALYSIS_EXECUTED",
                        resource_type="analysis_result",
                        resource_id=f"{result.asset_type}:{result.asset_id}",
                        outcome="SUCCESS",
                        actor_user_id=result.executed_by_user_id,
                        actor_username=result.executed_by_username,
                        actor_role=result.executed_role,
                        snapshot_hash=result.snapshot_hash,
                        approval_token_id=int(result.approval_token_id),
                        metadata={"urgency": result.maintenance_urgency, "trust": result.maintenance_decision_trust},
                        site_id=eff_site,
                    )
                    return rid
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "save_analysis_result") from exc

    def get_analysis_results(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[AnalysisResultRecord]:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_results WHERE snapshot_hash = %s AND site_id = %s ORDER BY result_id ASC",
                (snapshot_hash, norm_site),
            ).fetchall()
        return [
            AnalysisResultRecord(
                result_id=int(r["result_id"]),
                snapshot_hash=str(r["snapshot_hash"]),
                approval_token_id=int(r["approval_token_id"]),
                asset_type=str(r["asset_type"]),
                asset_id=str(r["asset_id"]),
                overall_status=r["overall_status"],
                maintenance_urgency=r["maintenance_urgency"],
                maintenance_decision_trust=str(r["maintenance_decision_trust"]),
                result_payload_json=str(r["result_payload_json"]),
                report_ref=r["report_ref"],
                created_at_utc=_dt_to_utc_iso(r["created_at_utc"]),
                executed_by_user_id=r["executed_by_user_id"],
                executed_by_username=r["executed_by_username"],
                executed_role=r["executed_role"],
                site_id=str(r["site_id"]),
            )
            for r in rows
        ]

    @staticmethod
    def _collect_protected_record_ids(conn: psycopg.Connection[Any]) -> set[int]:
        protected: set[int] = set()
        for r in conn.execute("SELECT DISTINCT telemetry_record_id FROM snapshot_telemetry_links").fetchall():
            protected.add(int(r["telemetry_record_id"]))
        dk_rows = conn.execute("SELECT site_id, record_dedup_keys_json FROM telemetry_conflicts").fetchall()
        for r in dk_rows:
            dks = _parse_json_col(r["record_dedup_keys_json"])
            if dks:
                matched = conn.execute(
                    "SELECT id FROM telemetry_records WHERE site_id = %s AND scoped_dedup_key = ANY(%s)",
                    (r["site_id"], list(dks)),
                ).fetchall()
                for mr in matched:
                    protected.add(int(mr["id"]))
        return protected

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
        if not isinstance(policy, RetentionPolicy):
            raise TypeError("policy must be a RetentionPolicy instance.")
        ref_now = now_utc or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        cutoff_dt = ref_now.astimezone(timezone.utc) - timedelta(days=policy.max_age_days)
        cutoff_iso = cutoff_dt.isoformat()

        actor_uid: str | None = None
        actor_uname: str | None = None
        actor_role: str | None = None

        if not dry_run:
            from src.security.audit_log import AuditLogService
            from src.security.models import AuthenticationError
            from src.security.rbac import Permission, authorize_live_session

            if auth_service is None:
                raise AuthenticationError(
                    "Authentication required: auth_service must be provided for retention pruning."
                )
            if not isinstance(session_secret, str) or not session_secret.strip():
                raise AuthenticationError(
                    "Authentication required: session_secret must be provided for retention pruning."
                )
            exec_ctx = authorize_live_session(
                auth_service,
                session_secret,
                Permission.MANAGE_RETENTION,
                now_utc=ref_now,
                audit_service=AuditLogService(auth_service._repo),
                resource_type="telemetry_historian",
                resource_id="postgres",
            )
            actor_uid = exec_ctx.user_id
            actor_uname = exec_ctx.username
            actor_role = exec_ctx.role.value
            if not approved_by_operator:
                raise PermissionError(
                    "Retention pruning requires explicit operator approval (approved_by_operator=True)."
                )

        with self._connection() as conn:
            protected_ids = self._collect_protected_record_ids(conn)
            all_old = conn.execute(
                """
                SELECT * FROM telemetry_records
                WHERE COALESCE(source_timestamp_utc, created_at_utc) < %s
                ORDER BY id ASC
                """,
                (cutoff_dt,),
            ).fetchall()

            eligible_rows: list[dict[str, Any]] = []
            protected_count = 0
            for row in all_old:
                rid = int(row["id"])
                if rid in protected_ids:
                    protected_count += 1
                else:
                    eligible_rows.append(row)

            if dry_run:
                return RetentionReport(
                    dry_run=True,
                    cutoff_utc=cutoff_iso,
                    eligible_telemetry_count=len(eligible_rows),
                    protected_telemetry_count=protected_count,
                    deleted_telemetry_count=0,
                    deleted_duplicate_count=0,
                    outcome="dry_run",
                )

            if not eligible_rows:
                return RetentionReport(
                    dry_run=False,
                    cutoff_utc=cutoff_iso,
                    eligible_telemetry_count=0,
                    protected_telemetry_count=protected_count,
                    deleted_telemetry_count=0,
                    deleted_duplicate_count=0,
                    outcome="no_eligible_records",
                )

            archive_path_str: str | None = None
            archive_sha256: str | None = None
            archive_published = False
            eligible_id_list = [int(r["id"]) for r in eligible_rows]

            if policy.archive_before_delete:
                if not policy.archive_path:
                    raise ValueError("archive_path is required when archive_before_delete=True.")
                dest_archive = Path(policy.archive_path)
                if dest_archive.exists():
                    raise FileExistsError(f"Archive destination already exists: '{dest_archive}'.")
                dest_archive.parent.mkdir(parents=True, exist_ok=True)
                dup_rows = conn.execute(
                    "SELECT * FROM duplicate_arrivals WHERE telemetry_record_id = ANY(%s) ORDER BY id ASC",
                    (eligible_id_list,),
                ).fetchall()
                archive_payload = {
                    "cutoff_utc": cutoff_iso,
                    "telemetry_records": [
                        {k: (_dt_to_utc_iso(v) if isinstance(v, datetime) else v) for k, v in dict(r).items()}
                        for r in eligible_rows
                    ],
                    "duplicate_arrivals": [
                        {k: (_dt_to_utc_iso(v) if isinstance(v, datetime) else v) for k, v in dict(d).items()}
                        for d in dup_rows
                    ],
                }
                serialized = json.dumps(archive_payload, sort_keys=True, indent=2).encode("utf-8")
                archive_sha256 = hashlib.sha256(serialized).hexdigest()
                tmp_archive = dest_archive.with_name(f"{dest_archive.name}.tmp.{uuid.uuid4().hex[:8]}")
                try:
                    with open(tmp_archive, "wb") as fh:
                        fh.write(serialized)
                        fh.flush()
                        os.fsync(fh.fileno())
                    if hashlib.sha256(tmp_archive.read_bytes()).hexdigest() != archive_sha256:
                        raise StoragePersistenceError("Archive checksum verification failed.")
                    os.replace(tmp_archive, dest_archive)
                    archive_published = True
                    archive_path_str = str(dest_archive)
                except Exception:
                    if tmp_archive.exists():
                        try:
                            tmp_archive.unlink()
                        except Exception:
                            pass
                    raise

            try:
                with conn.transaction():
                    recheck_protected = self._collect_protected_record_ids(conn)
                    for eid in eligible_id_list:
                        if eid in recheck_protected:
                            raise StoragePersistenceError(
                                f"Record id={eid} became protected before deletion; aborting prune."
                            )
                    cur_dup = conn.execute(
                        "DELETE FROM duplicate_arrivals WHERE telemetry_record_id = ANY(%s)",
                        (eligible_id_list,),
                    )
                    cur_tel = conn.execute(
                        "DELETE FROM telemetry_records WHERE id = ANY(%s)",
                        (eligible_id_list,),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        action="RETENTION_EXECUTED",
                        resource_type="telemetry_historian",
                        resource_id="postgres",
                        outcome="SUCCESS",
                        actor_user_id=actor_uid,
                        actor_username=actor_uname,
                        actor_role=actor_role,
                        metadata={
                            "deleted_telemetry": int(cur_tel.rowcount),
                            "deleted_duplicates": int(cur_dup.rowcount),
                            "archived": archive_published,
                        },
                    )
                    return RetentionReport(
                        dry_run=False,
                        cutoff_utc=cutoff_iso,
                        eligible_telemetry_count=len(eligible_rows),
                        protected_telemetry_count=protected_count,
                        deleted_telemetry_count=int(cur_tel.rowcount),
                        deleted_duplicate_count=int(cur_dup.rowcount),
                        archive_path=archive_path_str,
                        archive_checksum_sha256=archive_sha256,
                        unused_archive_left_on_failure=False,
                        outcome="archived_and_pruned" if archive_published else "pruned_without_archive",
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "execute_retention_pruning") from exc

    def create_backup(self, destination_path: Path | str) -> BackupResult:
        raise NotImplementedError(
            "Local file backup is SQLite-only; use pg_dump or pg_basebackup for PostgreSQL."
        )

    def restore_backup(self, backup_path: Path | str, target_path: Path | str) -> RestoreResult:
        raise NotImplementedError(
            "Local file restore is SQLite-only; use pg_restore or physical recovery for PostgreSQL."
        )

    def upsert_worker_status(self, record: WorkerStatusRecord) -> None:
        eff_site = normalize_site_id(getattr(record, "site_id", "default"))
        now_iso = record.updated_at_utc or datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO ingestion_worker_state (
                            site_id, worker_name, instance_id, pid, status, started_at_utc, last_heartbeat_utc,
                            heartbeat_interval_sec, last_successful_commit_utc, staging_queue_size,
                            staging_queue_capacity, queue_utilization_pct, received_count, staged_count,
                            committed_count, duplicate_count, rejected_count, failed_count, recovered_count,
                            last_error_code, last_error_summary, updated_at_utc
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (site_id, worker_name) DO UPDATE SET
                            instance_id = EXCLUDED.instance_id,
                            pid = EXCLUDED.pid,
                            status = EXCLUDED.status,
                            started_at_utc = EXCLUDED.started_at_utc,
                            last_heartbeat_utc = EXCLUDED.last_heartbeat_utc,
                            heartbeat_interval_sec = EXCLUDED.heartbeat_interval_sec,
                            last_successful_commit_utc = EXCLUDED.last_successful_commit_utc,
                            staging_queue_size = EXCLUDED.staging_queue_size,
                            staging_queue_capacity = EXCLUDED.staging_queue_capacity,
                            queue_utilization_pct = EXCLUDED.queue_utilization_pct,
                            received_count = EXCLUDED.received_count,
                            staged_count = EXCLUDED.staged_count,
                            committed_count = EXCLUDED.committed_count,
                            duplicate_count = EXCLUDED.duplicate_count,
                            rejected_count = EXCLUDED.rejected_count,
                            failed_count = EXCLUDED.failed_count,
                            recovered_count = EXCLUDED.recovered_count,
                            last_error_code = EXCLUDED.last_error_code,
                            last_error_summary = EXCLUDED.last_error_summary,
                            updated_at_utc = EXCLUDED.updated_at_utc
                        """,
                        (
                            eff_site,
                            record.worker_name,
                            record.instance_id,
                            int(record.pid),
                            record.status,
                            record.started_at_utc,
                            record.last_heartbeat_utc,
                            float(record.heartbeat_interval_sec),
                            record.last_successful_commit_utc,
                            int(record.staging_queue_size),
                            int(record.staging_queue_capacity),
                            float(record.queue_utilization_pct),
                            int(record.received_count),
                            int(record.staged_count),
                            int(record.committed_count),
                            int(record.duplicate_count),
                            int(record.rejected_count),
                            int(record.failed_count),
                            int(record.recovered_count),
                            record.last_error_code,
                            record.last_error_summary,
                            now_iso,
                        ),
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "upsert_worker_status") from exc

    def get_worker_status(
        self, worker_name: str = "default", *, site_id: str = "default"
    ) -> WorkerStatusRecord | None:
        eff_site = normalize_site_id(site_id)
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_worker_state WHERE site_id = %s AND worker_name = %s",
                (eff_site, worker_name),
            ).fetchone()
        if row is None:
            return None
        return WorkerStatusRecord(
            worker_name=str(row["worker_name"]),
            instance_id=str(row["instance_id"]),
            pid=int(row["pid"]),
            status=str(row["status"]),
            started_at_utc=str(_dt_to_utc_iso(row["started_at_utc"])),
            last_heartbeat_utc=str(_dt_to_utc_iso(row["last_heartbeat_utc"])),
            heartbeat_interval_sec=float(row["heartbeat_interval_sec"]),
            last_successful_commit_utc=_dt_to_utc_iso(row["last_successful_commit_utc"]),
            staging_queue_size=int(row["staging_queue_size"]),
            staging_queue_capacity=int(row["staging_queue_capacity"]),
            queue_utilization_pct=float(row["queue_utilization_pct"]),
            received_count=int(row["received_count"]),
            staged_count=int(row["staged_count"]),
            committed_count=int(row["committed_count"]),
            duplicate_count=int(row["duplicate_count"]),
            rejected_count=int(row["rejected_count"]),
            failed_count=int(row["failed_count"]),
            recovered_count=int(row["recovered_count"]),
            last_error_code=row["last_error_code"],
            last_error_summary=row["last_error_summary"],
            updated_at_utc=_dt_to_utc_iso(row["updated_at_utc"]),
            site_id=str(row["site_id"]),
        )

    def upsert_adapter_health(self, record: AdapterHealthRecord) -> None:
        eff_site = normalize_site_id(getattr(record, "site_id", "default"))
        now_iso = record.updated_at_utc or datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO adapter_health_state (
                            site_id, connection_id, worker_instance_id, protocol, endpoint_redacted,
                            connection_state, reconnect_attempts, last_message_utc,
                            last_failure_reason_redacted, buffer_size, buffer_capacity,
                            dropped_count, duplicate_count, updated_at_utc
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (site_id, connection_id) DO UPDATE SET
                            worker_instance_id = EXCLUDED.worker_instance_id,
                            protocol = EXCLUDED.protocol,
                            endpoint_redacted = EXCLUDED.endpoint_redacted,
                            connection_state = EXCLUDED.connection_state,
                            reconnect_attempts = EXCLUDED.reconnect_attempts,
                            last_message_utc = EXCLUDED.last_message_utc,
                            last_failure_reason_redacted = EXCLUDED.last_failure_reason_redacted,
                            buffer_size = EXCLUDED.buffer_size,
                            buffer_capacity = EXCLUDED.buffer_capacity,
                            dropped_count = EXCLUDED.dropped_count,
                            duplicate_count = EXCLUDED.duplicate_count,
                            updated_at_utc = EXCLUDED.updated_at_utc
                        """,
                        (
                            eff_site,
                            record.connection_id,
                            record.worker_instance_id,
                            record.protocol,
                            record.endpoint_redacted,
                            record.connection_state,
                            int(record.reconnect_attempts),
                            record.last_message_utc,
                            record.last_failure_reason_redacted,
                            int(record.buffer_size),
                            int(record.buffer_capacity),
                            int(record.dropped_count),
                            int(record.duplicate_count),
                            now_iso,
                        ),
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "upsert_adapter_health") from exc

    def list_adapter_health(self, *, site_id: str | None = "default") -> list[AdapterHealthRecord]:
        with self._connection() as conn:
            if site_id is not None:
                rows = conn.execute(
                    "SELECT * FROM adapter_health_state WHERE site_id = %s ORDER BY connection_id ASC",
                    (normalize_site_id(site_id),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM adapter_health_state ORDER BY site_id ASC, connection_id ASC"
                ).fetchall()
        return [
            AdapterHealthRecord(
                connection_id=str(r["connection_id"]),
                worker_instance_id=str(r["worker_instance_id"]),
                protocol=str(r["protocol"]),
                endpoint_redacted=str(r["endpoint_redacted"]),
                connection_state=str(r["connection_state"]),
                reconnect_attempts=int(r["reconnect_attempts"]),
                last_message_utc=_dt_to_utc_iso(r["last_message_utc"]),
                last_failure_reason_redacted=r["last_failure_reason_redacted"],
                buffer_size=int(r["buffer_size"]),
                buffer_capacity=int(r["buffer_capacity"]),
                dropped_count=int(r["dropped_count"]),
                duplicate_count=int(r["duplicate_count"]),
                updated_at_utc=_dt_to_utc_iso(r["updated_at_utc"]),
                site_id=str(r["site_id"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # SecurityRepository implementation
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_user_dict(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "user_id": str(row["user_id"]),
            "username": str(row["username"]),
            "password_hash": str(row["password_hash"]),
            "role": str(row["role"]),
            "is_active": bool(row["is_active"]),
            "failed_login_attempts": int(row["failed_login_attempts"]),
            "locked_until_utc": _dt_to_utc_iso(row["locked_until_utc"]),
            "must_change_password": bool(row["must_change_password"]),
            "created_at_utc": str(_dt_to_utc_iso(row["created_at_utc"])),
            "updated_at_utc": str(_dt_to_utc_iso(row["updated_at_utc"])),
        }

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
    ) -> str:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    return self._insert_audit_event_in_tx(
                        conn,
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
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "append_audit_event") from exc

    def query_audit_events(
        self,
        *,
        action: str | None = None,
        actor_user_id: str | None = None,
        site_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if action is not None:
            clauses.append("action = %s")
            params.append(str(action).strip().upper())
        if actor_user_id is not None:
            clauses.append("actor_user_id = %s")
            params.append(actor_user_id)
        if site_id is not None:
            clauses.append("site_id = %s")
            params.append(normalize_site_id(site_id))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(1000, int(limit))))
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_events {where_sql} ORDER BY occurred_at_utc DESC, seq_id DESC LIMIT %s",
                tuple(params),
            ).fetchall()
        return [
            {
                "event_id": str(r["event_id"]),
                "occurred_at_utc": str(_dt_to_utc_iso(r["occurred_at_utc"])),
                "actor_user_id": r["actor_user_id"],
                "actor_username": r["actor_username"],
                "actor_role": r["actor_role"],
                "action": str(r["action"]),
                "resource_type": str(r["resource_type"]),
                "resource_id": r["resource_id"],
                "outcome": str(r["outcome"]),
                "snapshot_hash": r["snapshot_hash"],
                "approval_token_id": r["approval_token_id"],
                "correlation_id": r["correlation_id"],
                "metadata": _parse_json_col(r["metadata_json"]),
                "site_id": r["site_id"],
            }
            for r in rows
        ]

    def query_audit_events_chronological(
        self,
        *,
        after_occurred_at_utc: str | None = None,
        after_seq_id: int | None = None,
        after_rowid: int | None = None,
        limit: int = 200,
    ) -> tuple[list[dict[str, Any]], tuple[str, int] | None]:
        if after_seq_id is not None and after_rowid is not None:
            raise ValueError("Specify at most one of after_seq_id or after_rowid, not both.")
        eff_cursor_id = after_seq_id if after_seq_id is not None else after_rowid
        eff_limit = max(1, min(1000, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []
        if after_occurred_at_utc is not None and eff_cursor_id is not None:
            clauses.append("(occurred_at_utc > %s OR (occurred_at_utc = %s AND seq_id > %s))")
            params.extend([str(after_occurred_at_utc), str(after_occurred_at_utc), int(eff_cursor_id)])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_events {where_sql} ORDER BY occurred_at_utc ASC, seq_id ASC LIMIT %s",
                tuple(params),
            ).fetchall()
        has_more = len(rows) > eff_limit
        page_rows = rows[:eff_limit]
        records = [
            {
                "event_id": str(r["event_id"]),
                "occurred_at_utc": str(_dt_to_utc_iso(r["occurred_at_utc"])),
                "actor_user_id": r["actor_user_id"],
                "actor_username": r["actor_username"],
                "actor_role": r["actor_role"],
                "action": str(r["action"]),
                "resource_type": str(r["resource_type"]),
                "resource_id": r["resource_id"],
                "outcome": str(r["outcome"]),
                "snapshot_hash": r["snapshot_hash"],
                "approval_token_id": r["approval_token_id"],
                "correlation_id": r["correlation_id"],
                "metadata": _parse_json_col(r["metadata_json"]),
                "site_id": r["site_id"],
            }
            for r in page_rows
        ]
        next_cursor = (
            (str(_dt_to_utc_iso(page_rows[-1]["occurred_at_utc"])), int(page_rows[-1]["seq_id"]))
            if has_more and page_rows
            else None
        )
        return records, next_cursor

    def has_active_administrator(self) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM users WHERE role = 'administrator' AND is_active = TRUE LIMIT 1"
            ).fetchone()
        return row is not None

    def list_users(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY username ASC").fetchall()
        return [self._row_to_user_dict(r) for r in rows]

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = %s", (username,)).fetchone()
        return self._row_to_user_dict(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = %s", (user_id,)).fetchone()
        return self._row_to_user_dict(row) if row is not None else None

    def bootstrap_initial_admin_tx(
        self,
        *,
        user_id: str,
        username: str,
        password_hash: str,
        now_iso: str,
    ) -> dict[str, Any]:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LAST_ADMIN_LOCK_KEY,))
                    existing_admin = conn.execute(
                        "SELECT 1 FROM users WHERE role = 'administrator' AND is_active = TRUE LIMIT 1"
                    ).fetchone()
                    if existing_admin is not None:
                        raise PermissionError("Bootstrap rejected: an active administrator already exists.")

                    conn.execute(
                        """
                        INSERT INTO users (
                            user_id, username, password_hash, role, is_active,
                            failed_login_attempts, locked_until_utc, must_change_password,
                            created_at_utc, updated_at_utc
                        ) VALUES (%s, %s, %s, 'administrator', TRUE, 0, NULL, FALSE, %s, %s)
                        """,
                        (user_id, username, password_hash, now_iso, now_iso),
                    )
                    conn.execute(
                        """
                        INSERT INTO user_site_access (user_id, site_id, granted_at_utc, granted_by_user_id)
                        VALUES (%s, 'default', %s, NULL)
                        ON CONFLICT (user_id, site_id) DO NOTHING
                        """,
                        (user_id, now_iso),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=user_id,
                        actor_username=username,
                        actor_role="administrator",
                        action="USER_CREATED",
                        resource_type="user",
                        resource_id=user_id,
                        outcome="SUCCESS",
                        metadata={"bootstrap": True, "role": "administrator"},
                    )
                    row = conn.execute("SELECT * FROM users WHERE user_id = %s", (user_id,)).fetchone()
                    return self._row_to_user_dict(row)
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "bootstrap_initial_admin") from exc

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
    ) -> dict[str, Any]:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO users (
                            user_id, username, password_hash, role, is_active,
                            failed_login_attempts, locked_until_utc, must_change_password,
                            created_at_utc, updated_at_utc
                        ) VALUES (%s, %s, %s, %s, TRUE, 0, NULL, %s, %s, %s)
                        """,
                        (user_id, username, password_hash, role, bool(must_change_password), now_iso, now_iso),
                    )
                    conn.execute(
                        """
                        INSERT INTO user_site_access (user_id, site_id, granted_at_utc, granted_by_user_id)
                        VALUES (%s, 'default', %s, %s)
                        ON CONFLICT (user_id, site_id) DO NOTHING
                        """,
                        (user_id, now_iso, actor_user_id),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=actor_user_id,
                        actor_username=actor_username,
                        actor_role=actor_role,
                        action="USER_CREATED",
                        resource_type="user",
                        resource_id=user_id,
                        outcome="SUCCESS",
                        metadata={"target_username": username, "role": role},
                    )
                    row = conn.execute("SELECT * FROM users WHERE user_id = %s", (user_id,)).fetchone()
                    return self._row_to_user_dict(row)
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "create_user") from exc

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
    ) -> None:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    if user_id is not None and attempts is not None:
                        conn.execute(
                            """
                            UPDATE users
                            SET failed_login_attempts = %s, locked_until_utc = %s, updated_at_utc = %s
                            WHERE user_id = %s
                            """,
                            (int(attempts), locked_until_utc, now_iso, user_id),
                        )
                    meta: dict[str, Any] = {"reason": reason}
                    if attempts is not None:
                        meta["attempts"] = int(attempts)
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=user_id,
                        actor_username=username,
                        actor_role=role,
                        action="LOGIN_FAILURE",
                        resource_type="auth_session",
                        resource_id=None,
                        outcome="FAILURE",
                        metadata=meta,
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "record_login_failure") from exc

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
    ) -> None:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        UPDATE users
                        SET failed_login_attempts = 0, locked_until_utc = NULL, updated_at_utc = %s
                        WHERE user_id = %s
                        """,
                        (now_iso, user_id),
                    )
                    conn.execute(
                        """
                        INSERT INTO auth_sessions (
                            session_id, token_hash, user_id, issued_at_utc,
                            expires_at_utc, last_seen_utc, revoked_at_utc
                        ) VALUES (%s, %s, %s, %s, %s, %s, NULL)
                        """,
                        (session_id, token_hash, user_id, now_iso, expires_iso, now_iso),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=user_id,
                        actor_username=username,
                        actor_role=role,
                        action="LOGIN_SUCCESS",
                        resource_type="auth_session",
                        resource_id=session_id,
                        outcome="SUCCESS",
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "create_auth_session") from exc

    def get_session_with_user(self, token_hash: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT s.*, u.username, u.role, u.is_active, u.must_change_password
                FROM auth_sessions s
                JOIN users u ON s.user_id = u.user_id
                WHERE s.token_hash = %s
                """,
                (token_hash,),
            ).fetchone()
        if row is None:
            return None
        return {
            "session_id": str(row["session_id"]),
            "user_id": str(row["user_id"]),
            "issued_at_utc": str(_dt_to_utc_iso(row["issued_at_utc"])),
            "expires_at_utc": str(_dt_to_utc_iso(row["expires_at_utc"])),
            "last_seen_utc": str(_dt_to_utc_iso(row["last_seen_utc"])),
            "revoked_at_utc": _dt_to_utc_iso(row["revoked_at_utc"]),
            "username": str(row["username"]),
            "role": str(row["role"]),
            "is_active": bool(row["is_active"]),
            "must_change_password": bool(row["must_change_password"]),
        }

    def touch_auth_session(self, session_id: str, now_iso: str) -> None:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        "UPDATE auth_sessions SET last_seen_utc = %s WHERE session_id = %s",
                        (now_iso, session_id),
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "touch_auth_session") from exc

    def revoke_session_tx(self, token_hash: str, now_iso: str) -> None:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    row = conn.execute(
                        """
                        SELECT s.session_id, s.user_id, u.username, u.role
                        FROM auth_sessions s
                        JOIN users u ON s.user_id = u.user_id
                        WHERE s.token_hash = %s
                        """,
                        (token_hash,),
                    ).fetchone()
                    if row is not None:
                        conn.execute(
                            """
                            UPDATE auth_sessions SET revoked_at_utc = %s
                            WHERE session_id = %s AND revoked_at_utc IS NULL
                            """,
                            (now_iso, str(row["session_id"])),
                        )
                        self._insert_audit_event_in_tx(
                            conn,
                            occurred_at_utc=now_iso,
                            actor_user_id=str(row["user_id"]),
                            actor_username=str(row["username"]),
                            actor_role=str(row["role"]),
                            action="LOGOUT",
                            resource_type="auth_session",
                            resource_id=str(row["session_id"]),
                            outcome="SUCCESS",
                        )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "revoke_session") from exc

    def disable_user_tx(
        self,
        *,
        user_id: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> None:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LAST_ADMIN_LOCK_KEY,))
                    target = conn.execute(
                        "SELECT role, is_active FROM users WHERE user_id = %s",
                        (user_id,),
                    ).fetchone()
                    if target is None:
                        raise LookupError("Target user not found.")
                    if str(target["role"]) == "administrator" and bool(target["is_active"]):
                        active_admins = conn.execute(
                            "SELECT COUNT(*) AS cnt FROM users WHERE role = 'administrator' AND is_active = TRUE"
                        ).fetchone()
                        if int(active_admins["cnt"]) <= 1:
                            raise PermissionError("Cannot disable the last active administrator.")
                    conn.execute(
                        "UPDATE users SET is_active = FALSE, updated_at_utc = %s WHERE user_id = %s",
                        (now_iso, user_id),
                    )
                    conn.execute(
                        "UPDATE auth_sessions SET revoked_at_utc = %s WHERE user_id = %s AND revoked_at_utc IS NULL",
                        (now_iso, user_id),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=actor_user_id,
                        actor_username=actor_username,
                        actor_role=actor_role,
                        action="USER_DISABLED",
                        resource_type="user",
                        resource_id=user_id,
                        outcome="SUCCESS",
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "disable_user") from exc

    def set_user_role_tx(
        self,
        *,
        user_id: str,
        new_role: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> dict[str, Any]:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LAST_ADMIN_LOCK_KEY,))
                    target = conn.execute(
                        "SELECT role, is_active FROM users WHERE user_id = %s",
                        (user_id,),
                    ).fetchone()
                    if target is None:
                        raise LookupError("Target user not found.")
                    if (
                        str(target["role"]) == "administrator"
                        and bool(target["is_active"])
                        and new_role != "administrator"
                    ):
                        active_admins = conn.execute(
                            "SELECT COUNT(*) AS cnt FROM users WHERE role = 'administrator' AND is_active = TRUE"
                        ).fetchone()
                        if int(active_admins["cnt"]) <= 1:
                            raise PermissionError("Cannot demote the last active administrator.")
                    conn.execute(
                        "UPDATE users SET role = %s, updated_at_utc = %s WHERE user_id = %s",
                        (new_role, now_iso, user_id),
                    )
                    conn.execute(
                        "UPDATE auth_sessions SET revoked_at_utc = %s WHERE user_id = %s AND revoked_at_utc IS NULL",
                        (now_iso, user_id),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=actor_user_id,
                        actor_username=actor_username,
                        actor_role=actor_role,
                        action="ROLE_CHANGED",
                        resource_type="user",
                        resource_id=user_id,
                        outcome="SUCCESS",
                        metadata={"new_role": new_role},
                    )
                    row = conn.execute("SELECT * FROM users WHERE user_id = %s", (user_id,)).fetchone()
                    return self._row_to_user_dict(row)
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "set_user_role") from exc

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
    ) -> None:
        with self._connection() as conn:
            try:
                with conn.transaction():
                    if reset_lockout:
                        conn.execute(
                            """
                            UPDATE users
                            SET password_hash = %s, must_change_password = %s,
                                failed_login_attempts = 0, locked_until_utc = NULL, updated_at_utc = %s
                            WHERE user_id = %s
                            """,
                            (new_password_hash, bool(must_change_password), now_iso, user_id),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE users
                            SET password_hash = %s, must_change_password = %s, updated_at_utc = %s
                            WHERE user_id = %s
                            """,
                            (new_password_hash, bool(must_change_password), now_iso, user_id),
                        )
                    conn.execute(
                        "UPDATE auth_sessions SET revoked_at_utc = %s WHERE user_id = %s AND revoked_at_utc IS NULL",
                        (now_iso, user_id),
                    )
                    if audit_action:
                        self._insert_audit_event_in_tx(
                            conn,
                            occurred_at_utc=now_iso,
                            actor_user_id=actor_user_id,
                            actor_username=actor_username,
                            actor_role=actor_role,
                            action=audit_action,
                            resource_type="user",
                            resource_id=user_id,
                            outcome="SUCCESS",
                        )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "update_user_password") from exc

    def list_sites(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM sites ORDER BY site_id ASC").fetchall()
        return [
            {
                "site_id": str(r["site_id"]),
                "display_name": str(r["display_name"]),
                "is_active": bool(r["is_active"]),
                "created_at_utc": str(_dt_to_utc_iso(r["created_at_utc"])),
            }
            for r in rows
        ]

    def get_site(self, site_id: str) -> dict[str, Any] | None:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM sites WHERE site_id = %s", (norm_site,)).fetchone()
        if row is None:
            return None
        return {
            "site_id": str(row["site_id"]),
            "display_name": str(row["display_name"]),
            "is_active": bool(row["is_active"]),
            "created_at_utc": str(_dt_to_utc_iso(row["created_at_utc"])),
        }

    def create_site_tx(
        self,
        *,
        site_id: str,
        display_name: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> dict[str, Any]:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO sites (site_id, display_name, is_active, created_at_utc)
                        VALUES (%s, %s, TRUE, %s)
                        """,
                        (norm_site, display_name, now_iso),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=actor_user_id,
                        actor_username=actor_username,
                        actor_role=actor_role,
                        action="SITE_CREATED",
                        resource_type="site",
                        resource_id=norm_site,
                        outcome="SUCCESS",
                        site_id=norm_site,
                        metadata={"display_name": display_name},
                    )
                    row = conn.execute("SELECT * FROM sites WHERE site_id = %s", (norm_site,)).fetchone()
                    return {
                        "site_id": str(row["site_id"]),
                        "display_name": str(row["display_name"]),
                        "is_active": bool(row["is_active"]),
                        "created_at_utc": str(_dt_to_utc_iso(row["created_at_utc"])),
                    }
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "create_site") from exc

    def user_has_site_access(self, user_id: str, site_id: str) -> bool:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM user_site_access a
                JOIN sites s ON a.site_id = s.site_id
                WHERE a.user_id = %s AND a.site_id = %s AND s.is_active = TRUE
                LIMIT 1
                """,
                (user_id, norm_site),
            ).fetchone()
        return row is not None

    def list_user_sites(self, user_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT s.* FROM sites s
                JOIN user_site_access a ON s.site_id = a.site_id
                WHERE a.user_id = %s AND s.is_active = TRUE
                ORDER BY s.site_id ASC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "site_id": str(r["site_id"]),
                "display_name": str(r["display_name"]),
                "is_active": bool(r["is_active"]),
                "created_at_utc": str(_dt_to_utc_iso(r["created_at_utc"])),
            }
            for r in rows
        ]

    def grant_user_site_access_tx(
        self,
        *,
        user_id: str,
        site_id: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> None:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            try:
                with conn.transaction():
                    if conn.execute("SELECT 1 FROM users WHERE user_id = %s", (user_id,)).fetchone() is None:
                        raise LookupError("Target user not found.")
                    if conn.execute(
                        "SELECT 1 FROM sites WHERE site_id = %s AND is_active = TRUE", (norm_site,)
                    ).fetchone() is None:
                        raise LookupError(f"Active site '{norm_site}' not found.")
                    conn.execute(
                        """
                        INSERT INTO user_site_access (user_id, site_id, granted_at_utc, granted_by_user_id)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (user_id, site_id) DO NOTHING
                        """,
                        (user_id, norm_site, now_iso, actor_user_id),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=actor_user_id,
                        actor_username=actor_username,
                        actor_role=actor_role,
                        action="SITE_ACCESS_GRANTED",
                        resource_type="user_site_access",
                        resource_id=f"{user_id}:{norm_site}",
                        outcome="SUCCESS",
                        site_id=norm_site,
                        metadata={"target_user_id": user_id, "site_id": norm_site},
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "grant_user_site_access") from exc

    def revoke_user_site_access_tx(
        self,
        *,
        user_id: str,
        site_id: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> None:
        norm_site = normalize_site_id(site_id)
        with self._connection() as conn:
            try:
                with conn.transaction():
                    if conn.execute("SELECT 1 FROM users WHERE user_id = %s", (user_id,)).fetchone() is None:
                        raise LookupError("Target user not found.")
                    conn.execute(
                        "DELETE FROM user_site_access WHERE user_id = %s AND site_id = %s",
                        (user_id, norm_site),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=actor_user_id,
                        actor_username=actor_username,
                        actor_role=actor_role,
                        action="SITE_ACCESS_REVOKED",
                        resource_type="user_site_access",
                        resource_id=f"{user_id}:{norm_site}",
                        outcome="SUCCESS",
                        site_id=norm_site,
                        metadata={"target_user_id": user_id, "site_id": norm_site},
                    )
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "revoke_user_site_access") from exc

    # ------------------------------------------------------------------
    # GovernanceRepository implementation (Stage 3D.4B)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_review_record(row: dict[str, Any]) -> Any:
        from src.storage.repository import FeedbackReviewRecord

        return FeedbackReviewRecord(
            review_id=str(row["review_id"]),
            feedback_id=str(row["feedback_id"]),
            site_id=str(row["site_id"]),
            review_status=str(row["review_status"]),
            reviewed_by_user_id=str(row["reviewed_by_user_id"]),
            reviewed_by_username=str(row["reviewed_by_username"]),
            reviewed_role=str(row["reviewed_role"]),
            reviewed_at_utc=str(_dt_to_utc_iso(row["reviewed_at_utc"])),
            supersedes_review_id=row["supersedes_review_id"],
            review_comment=row["review_comment"],
            seq_id=int(row["seq_id"]) if row.get("seq_id") is not None else None,
        )

    def _load_feedback_with_reviews_pg(
        self, conn: psycopg.Connection[Any], feedback_row: dict[str, Any]
    ) -> Any:
        from src.storage.repository import MaintenanceFeedbackRecord

        fb_id = str(feedback_row["feedback_id"])
        site_id = str(feedback_row["site_id"])
        rev_rows = conn.execute(
            """
            SELECT * FROM feedback_reviews
            WHERE site_id = %s AND feedback_id = %s
            ORDER BY seq_id DESC
            """,
            (site_id, fb_id),
        ).fetchall()
        reviews = tuple(self._row_to_review_record(r) for r in rev_rows)
        latest = reviews[0] if reviews else None
        eff_status = latest.review_status if latest is not None else "PENDING_REVIEW"
        return MaintenanceFeedbackRecord(
            feedback_id=fb_id,
            site_id=site_id,
            result_id=int(feedback_row["result_id"]),
            snapshot_hash=str(feedback_row["snapshot_hash"]),
            asset_type=str(feedback_row["asset_type"]),
            asset_id=str(feedback_row["asset_id"]),
            feedback_category=str(feedback_row["feedback_category"]),
            submitted_by_user_id=str(feedback_row["submitted_by_user_id"]),
            submitted_by_username=str(feedback_row["submitted_by_username"]),
            submitted_role=str(feedback_row["submitted_role"]),
            submitted_at_utc=str(_dt_to_utc_iso(feedback_row["submitted_at_utc"])),
            observed_severity=feedback_row["observed_severity"],
            actual_fault_label=feedback_row["actual_fault_label"],
            operator_comment=feedback_row["operator_comment"],
            client_submission_id=feedback_row["client_submission_id"],
            effective_review_status=eff_status,
            latest_review=latest,
            reviews=reviews,
        )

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
    ) -> Any:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access
        from src.storage.repository import (
            normalize_feedback_category,
            normalize_governance_comment,
            normalize_optional_governance_label,
        )

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to submit maintenance feedback.")

        ctx, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.SUBMIT_FEEDBACK,
            resource_type="maintenance_feedback",
            resource_id=f"{asset_type}:{asset_id}:{result_id}",
        )
        norm_cat = normalize_feedback_category(feedback_category)
        norm_sev = normalize_optional_governance_label(observed_severity, field_name="observed_severity", max_len=64)
        norm_label = normalize_optional_governance_label(actual_fault_label, field_name="actual_fault_label", max_len=128)
        norm_comment = normalize_governance_comment(operator_comment, field_name="operator_comment")
        norm_client_id = normalize_optional_governance_label(client_submission_id, field_name="client_submission_id", max_len=128)
        norm_atype = str(asset_type or "").strip().lower()
        norm_aid = str(asset_id or "").strip()
        norm_snap = str(snapshot_hash or "").strip()
        if not norm_atype or not norm_aid or not norm_snap:
            raise ValueError("asset_type, asset_id, and snapshot_hash must be non-empty.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    if norm_client_id is not None:
                        existing = conn.execute(
                            """
                            SELECT * FROM maintenance_feedback
                            WHERE site_id = %s AND submitted_by_user_id = %s AND client_submission_id = %s
                            """,
                            (norm_site, ctx.user_id, norm_client_id),
                        ).fetchone()
                        if existing is not None:
                            if (
                                int(existing["result_id"]) != int(result_id)
                                or str(existing["snapshot_hash"]) != norm_snap
                                or str(existing["asset_type"]) != norm_atype
                                or str(existing["asset_id"]) != norm_aid
                                or str(existing["feedback_category"]) != norm_cat
                            ):
                                raise StorageIntegrityError(
                                    f"Idempotency key '{norm_client_id}' already used with different feedback parameters."
                                )
                            return self._load_feedback_with_reviews_pg(conn, existing)

                    res_row = conn.execute(
                        """
                        SELECT result_id, site_id, snapshot_hash, asset_type, asset_id
                        FROM analysis_results
                        WHERE result_id = %s
                        """,
                        (int(result_id),),
                    ).fetchone()
                    if res_row is None:
                        raise StorageIntegrityError(f"Referenced analysis_result {result_id} does not exist.")
                    if str(res_row["site_id"]) != norm_site:
                        raise StorageIntegrityError(
                            f"Cross-site feedback rejected: result {result_id} belongs to site '{res_row['site_id']}', not '{norm_site}'."
                        )
                    if str(res_row["snapshot_hash"]) != norm_snap:
                        raise StorageIntegrityError(
                            f"Result {result_id} does not belong to snapshot '{norm_snap}'."
                        )
                    if str(res_row["asset_type"]) != norm_atype or str(res_row["asset_id"]) != norm_aid:
                        raise StorageIntegrityError(
                            f"Asset mismatch: result {result_id} belongs to {res_row['asset_type']}:{res_row['asset_id']}, "
                            f"not {norm_atype}:{norm_aid}."
                        )

                    snap_row = conn.execute(
                        "SELECT site_id, asset_type, asset_id FROM analysis_snapshots WHERE snapshot_hash = %s",
                        (norm_snap,),
                    ).fetchone()
                    if snap_row is None:
                        raise StorageIntegrityError(f"Referenced snapshot '{norm_snap}' does not exist.")
                    if (
                        str(snap_row["site_id"]) != norm_site
                        or str(snap_row["asset_type"]) != norm_atype
                        or str(snap_row["asset_id"]) != norm_aid
                    ):
                        raise StorageIntegrityError("Snapshot site/asset identity does not match feedback.")

                    feedback_id = str(uuid.uuid4())
                    conn.execute(
                        """
                        INSERT INTO maintenance_feedback (
                            feedback_id, site_id, snapshot_hash, result_id, asset_type, asset_id,
                            feedback_category, observed_severity, actual_fault_label, operator_comment,
                            client_submission_id, submitted_by_user_id, submitted_by_username,
                            submitted_role, submitted_at_utc
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            feedback_id,
                            norm_site,
                            norm_snap,
                            int(result_id),
                            norm_atype,
                            norm_aid,
                            norm_cat,
                            norm_sev,
                            norm_label,
                            norm_comment,
                            norm_client_id,
                            ctx.user_id,
                            ctx.username,
                            ctx.role.value,
                            now_iso,
                        ),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=ctx.user_id,
                        actor_username=ctx.username,
                        actor_role=ctx.role.value,
                        action="FEEDBACK_SUBMITTED",
                        resource_type="maintenance_feedback",
                        resource_id=feedback_id,
                        outcome="SUCCESS",
                        snapshot_hash=norm_snap,
                        site_id=norm_site,
                        metadata={
                            "result_id": int(result_id),
                            "asset_type": norm_atype,
                            "asset_id": norm_aid,
                            "feedback_category": norm_cat,
                            "site_id": norm_site,
                        },
                    )
                    inserted = conn.execute(
                        "SELECT * FROM maintenance_feedback WHERE feedback_id = %s",
                        (feedback_id,),
                    ).fetchone()
                    return self._load_feedback_with_reviews_pg(conn, inserted)
            except psycopg.Error as exc:
                if getattr(exc, "sqlstate", None) == "23505" and norm_client_id is not None:
                    existing = conn.execute(
                        """
                        SELECT * FROM maintenance_feedback
                        WHERE site_id = %s AND submitted_by_user_id = %s AND client_submission_id = %s
                        """,
                        (norm_site, ctx.user_id, norm_client_id),
                    ).fetchone()
                    if existing is not None:
                        if (
                            int(existing["result_id"]) != int(result_id)
                            or str(existing["snapshot_hash"]) != norm_snap
                            or str(existing["asset_type"]) != norm_atype
                            or str(existing["asset_id"]) != norm_aid
                            or str(existing["feedback_category"]) != norm_cat
                        ):
                            raise StorageIntegrityError(
                                f"Idempotency key '{norm_client_id}' already used with different feedback parameters."
                            ) from exc
                        return self._load_feedback_with_reviews_pg(conn, existing)
                raise map_postgres_error(exc, "submit_maintenance_feedback") from exc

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
    ) -> Any:
        from src.security.models import AuthenticationError, AuthorizationError
        from src.security.rbac import Permission, authorize_site_access
        from src.storage.repository import (
            normalize_governance_comment,
            normalize_optional_governance_label,
            normalize_review_status,
        )

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to review maintenance feedback.")

        ctx, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.REVIEW_FEEDBACK,
            resource_type="feedback_review",
            resource_id=str(feedback_id),
        )
        norm_status = normalize_review_status(review_status)
        norm_comment = normalize_governance_comment(review_comment, field_name="review_comment")
        norm_sup = normalize_optional_governance_label(
            supersedes_review_id, field_name="supersedes_review_id", max_len=128
        )
        norm_fb_id = str(feedback_id or "").strip()
        if not norm_fb_id:
            raise ValueError("feedback_id must be non-empty.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    fb_row = conn.execute(
                        "SELECT feedback_id, site_id, snapshot_hash, submitted_by_user_id FROM maintenance_feedback WHERE feedback_id = %s",
                        (norm_fb_id,),
                    ).fetchone()
                    if fb_row is None:
                        raise StorageIntegrityError(f"Feedback '{norm_fb_id}' does not exist.")
                    if str(fb_row["site_id"]) != norm_site:
                        raise StorageIntegrityError(
                            f"Cross-site review rejected: feedback '{norm_fb_id}' belongs to site '{fb_row['site_id']}', not '{norm_site}'."
                        )
                    if str(fb_row["submitted_by_user_id"]) == ctx.user_id:
                        raise AuthorizationError(
                            "Self-review is prohibited: reviewer cannot be the feedback submitter."
                        )

                    review_id = str(uuid.uuid4())
                    if norm_sup is not None:
                        if norm_sup == review_id:
                            raise StorageIntegrityError("Review cannot supersede itself.")
                        sup_row = conn.execute(
                            "SELECT review_id, site_id, feedback_id FROM feedback_reviews WHERE review_id = %s",
                            (norm_sup,),
                        ).fetchone()
                        if sup_row is None:
                            raise StorageIntegrityError(f"Target supersedes_review_id '{norm_sup}' does not exist.")
                        if str(sup_row["site_id"]) != norm_site or str(sup_row["feedback_id"]) != norm_fb_id:
                            raise StorageIntegrityError(
                                "Cross-site or cross-feedback supersession rejected."
                            )
                        already_sup = conn.execute(
                            "SELECT 1 FROM feedback_reviews WHERE supersedes_review_id = %s",
                            (norm_sup,),
                        ).fetchone()
                        if already_sup is not None:
                            raise StorageIntegrityError(
                                f"Review '{norm_sup}' has already been superseded (branching supersession prohibited)."
                            )

                    conn.execute(
                        """
                        INSERT INTO feedback_reviews (
                            review_id, site_id, feedback_id, review_status, supersedes_review_id,
                            review_comment, reviewed_by_user_id, reviewed_by_username,
                            reviewed_role, reviewed_at_utc
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            review_id,
                            norm_site,
                            norm_fb_id,
                            norm_status,
                            norm_sup,
                            norm_comment,
                            ctx.user_id,
                            ctx.username,
                            ctx.role.value,
                            now_iso,
                        ),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=ctx.user_id,
                        actor_username=ctx.username,
                        actor_role=ctx.role.value,
                        action="FEEDBACK_REVIEWED",
                        resource_type="feedback_review",
                        resource_id=review_id,
                        outcome="SUCCESS",
                        snapshot_hash=str(fb_row["snapshot_hash"]),
                        site_id=norm_site,
                        metadata={
                            "feedback_id": norm_fb_id,
                            "review_status": norm_status,
                            "supersedes_review_id": norm_sup or "",
                            "site_id": norm_site,
                        },
                    )
                    inserted = conn.execute(
                        "SELECT * FROM feedback_reviews WHERE review_id = %s",
                        (review_id,),
                    ).fetchone()
                    return self._row_to_review_record(inserted)
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "add_feedback_review") from exc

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
    ) -> list[Any]:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to view maintenance feedback.")

        _, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.VIEW_GOVERNANCE,
            resource_type="maintenance_feedback",
            resource_id=str(site_id),
        )
        eff_limit = max(1, min(1000, int(limit)))
        clauses = ["site_id = %s"]
        params: list[Any] = [norm_site]
        if asset_type is not None:
            clauses.append("asset_type = %s")
            params.append(str(asset_type).strip().lower())
        if asset_id is not None:
            clauses.append("asset_id = %s")
            params.append(str(asset_id).strip())
        if result_id is not None:
            clauses.append("result_id = %s")
            params.append(int(result_id))
        params.append(eff_limit)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM maintenance_feedback WHERE {' AND '.join(clauses)} "
                "ORDER BY submitted_at_utc DESC, feedback_id DESC LIMIT %s",
                tuple(params),
            ).fetchall()
            return [self._load_feedback_with_reviews_pg(conn, r) for r in rows]

    @staticmethod
    def _row_to_dataset_version(row: dict[str, Any]) -> Any:
        from src.storage.repository import DatasetVersionRecord

        return DatasetVersionRecord(
            dataset_id=str(row["dataset_id"]),
            site_id=str(row["site_id"]),
            dataset_name=str(row["dataset_name"]),
            version_tag=str(row["version_tag"]),
            asset_type=str(row["asset_type"]),
            asset_id=row["asset_id"],
            window_start_utc=_dt_to_utc_iso(row["window_start_utc"]) if row["window_start_utc"] is not None else None,
            window_end_utc=_dt_to_utc_iso(row["window_end_utc"]) if row["window_end_utc"] is not None else None,
            status=str(row["status"]),
            fingerprint_version=str(row["fingerprint_version"]),
            content_sha256=row["content_sha256"],
            row_count=int(row["row_count"]),
            inclusion_criteria=_parse_json_col(row["inclusion_criteria_json"]),
            metadata=_parse_json_col(row["metadata_json"]),
            created_by_user_id=str(row["created_by_user_id"]),
            created_by_username=str(row["created_by_username"]),
            created_at_utc=str(_dt_to_utc_iso(row["created_at_utc"])),
            frozen_at_utc=_dt_to_utc_iso(row["frozen_at_utc"]) if row["frozen_at_utc"] is not None else None,
            archived_at_utc=_dt_to_utc_iso(row["archived_at_utc"]) if row["archived_at_utc"] is not None else None,
        )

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
    ) -> Any:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access
        from src.storage.repository import DATASET_FINGERPRINT_VERSION, normalize_utc_timestamp_iso

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to create dataset version.")

        ctx, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.MANAGE_DATASETS,
            resource_type="dataset_version",
            resource_id=f"{dataset_name}:{version_tag}",
        )
        norm_name = str(dataset_name or "").strip()
        norm_tag = str(version_tag or "").strip()
        norm_atype = str(asset_type or "").strip().lower()
        norm_aid = str(asset_id).strip() if asset_id is not None and str(asset_id).strip() else None
        if not norm_name or not norm_tag or not norm_atype:
            raise ValueError("dataset_name, version_tag, and asset_type must be non-empty.")

        norm_start = normalize_utc_timestamp_iso(window_start_utc, field_name="window_start_utc")
        norm_end = normalize_utc_timestamp_iso(window_end_utc, field_name="window_end_utc")
        if norm_start and norm_end and norm_start > norm_end:
            raise ValueError("window_start_utc must be <= window_end_utc.")

        dataset_id = str(uuid.uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    conn.execute(
                        """
                        INSERT INTO dataset_versions (
                            dataset_id, site_id, dataset_name, version_tag, asset_type, asset_id,
                            window_start_utc, window_end_utc, status, fingerprint_version,
                            content_sha256, row_count, inclusion_criteria_json, metadata_json,
                            created_by_user_id, created_by_username, created_at_utc
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'DRAFT', %s, NULL, 0, %s, %s, %s, %s, %s)
                        """,
                        (
                            dataset_id,
                            norm_site,
                            norm_name,
                            norm_tag,
                            norm_atype,
                            norm_aid,
                            norm_start,
                            norm_end,
                            DATASET_FINGERPRINT_VERSION,
                            Jsonb(inclusion_criteria or {}),
                            Jsonb(metadata or {}),
                            ctx.user_id,
                            ctx.username,
                            now_iso,
                        ),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=ctx.user_id,
                        actor_username=ctx.username,
                        actor_role=ctx.role.value,
                        action="DATASET_CREATED",
                        resource_type="dataset_version",
                        resource_id=dataset_id,
                        outcome="SUCCESS",
                        site_id=norm_site,
                        metadata={
                            "dataset_name": norm_name,
                            "version_tag": norm_tag,
                            "asset_type": norm_atype,
                            "asset_id": norm_aid or "FLEET",
                            "site_id": norm_site,
                        },
                    )
                    row = conn.execute(
                        "SELECT * FROM dataset_versions WHERE dataset_id = %s", (dataset_id,)
                    ).fetchone()
                    return self._row_to_dataset_version(row)
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "create_dataset_version") from exc

    def add_dataset_telemetry_links(
        self,
        *,
        dataset_id: str,
        telemetry_record_ids: Iterable[int],
        snapshot_hashes: Iterable[str] = (),
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> int:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to modify dataset membership.")

        _, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.MANAGE_DATASETS,
            resource_type="dataset_version",
            resource_id=str(dataset_id),
        )
        norm_ds_id = str(dataset_id or "").strip()
        rec_ids = [int(rid) for rid in telemetry_record_ids]
        snap_list = [str(s).strip() for s in snapshot_hashes if str(s).strip()]

        with self._connection() as conn:
            try:
                with conn.transaction():
                    ds = conn.execute(
                        "SELECT * FROM dataset_versions WHERE dataset_id = %s FOR UPDATE",
                        (norm_ds_id,),
                    ).fetchone()
                    if ds is None:
                        raise StorageIntegrityError(f"Dataset '{norm_ds_id}' does not exist.")
                    if str(ds["site_id"]) != norm_site:
                        raise StorageIntegrityError(
                            f"Cross-site dataset access rejected: dataset '{norm_ds_id}' belongs to '{ds['site_id']}', not '{norm_site}'."
                        )
                    if str(ds["status"]) != "DRAFT":
                        raise StorageIntegrityError(
                            f"Cannot add membership to dataset '{norm_ds_id}' in status '{ds['status']}'."
                        )

                    ds_atype = str(ds["asset_type"])
                    ds_aid = ds["asset_id"]
                    existing_dedup_rows = conn.execute(
                        """
                        SELECT tr.scoped_dedup_key FROM dataset_telemetry_links l
                        JOIN telemetry_records tr ON tr.id = l.telemetry_record_id
                        WHERE l.dataset_id = %s
                        """,
                        (norm_ds_id,),
                    ).fetchall()
                    seen_dedup = {str(r["scoped_dedup_key"]) for r in existing_dedup_rows}

                    added = 0
                    for rid in rec_ids:
                        tr = conn.execute(
                            "SELECT id, site_id, asset_type, asset_id, scoped_dedup_key FROM telemetry_records WHERE id = %s",
                            (rid,),
                        ).fetchone()
                        if tr is None:
                            raise StorageIntegrityError(f"Telemetry record {rid} does not exist.")
                        if str(tr["site_id"]) != norm_site:
                            raise StorageIntegrityError(
                                f"Cross-site telemetry rejected: record {rid} belongs to '{tr['site_id']}', not '{norm_site}'."
                            )
                        if str(tr["asset_type"]) != ds_atype:
                            raise StorageIntegrityError(
                                f"Cross-asset-type telemetry rejected: record {rid} has '{tr['asset_type']}', dataset expects '{ds_atype}'."
                            )
                        if ds_aid is not None and str(tr["asset_id"]) != str(ds_aid):
                            raise StorageIntegrityError(
                                f"Cross-asset telemetry rejected: record {rid} has '{tr['asset_id']}', dataset expects '{ds_aid}'."
                            )
                        dedup_k = str(tr["scoped_dedup_key"])
                        if dedup_k in seen_dedup:
                            raise DuplicateEntityError(
                                f"Duplicate telemetry membership rejected for dataset '{norm_ds_id}': key={dedup_k}"
                            )
                        seen_dedup.add(dedup_k)
                        conn.execute(
                            """
                            INSERT INTO dataset_telemetry_links (site_id, dataset_id, asset_type, asset_id, telemetry_record_id)
                            VALUES (%s, %s, %s, %s, %s)
                            """,
                            (norm_site, norm_ds_id, ds_atype, str(tr["asset_id"]), rid),
                        )
                        added += 1

                    for sh in snap_list:
                        snap = conn.execute(
                            "SELECT site_id, asset_type, asset_id FROM analysis_snapshots WHERE snapshot_hash = %s",
                            (sh,),
                        ).fetchone()
                        if snap is None:
                            raise StorageIntegrityError(f"Referenced snapshot '{sh}' does not exist.")
                        if str(snap["site_id"]) != norm_site or str(snap["asset_type"]) != ds_atype:
                            raise StorageIntegrityError("Snapshot site/asset_type does not match dataset.")
                        if ds_aid is not None and str(snap["asset_id"]) != str(ds_aid):
                            raise StorageIntegrityError("Snapshot asset_id does not match dataset.")
                        conn.execute(
                            "INSERT INTO dataset_snapshot_links (site_id, dataset_id, snapshot_hash) VALUES (%s, %s, %s)",
                            (norm_site, norm_ds_id, sh),
                        )

                    return added
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "add_dataset_telemetry_links") from exc

    def freeze_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> Any:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access
        from src.storage.repository import compute_dataset_fingerprint_df_v1

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to freeze dataset version.")

        ctx, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.FREEZE_DATASET,
            resource_type="dataset_version",
            resource_id=str(dataset_id),
        )
        norm_ds_id = str(dataset_id or "").strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    ds = conn.execute(
                        "SELECT * FROM dataset_versions WHERE dataset_id = %s FOR UPDATE",
                        (norm_ds_id,),
                    ).fetchone()
                    if ds is None:
                        raise StorageIntegrityError(f"Dataset '{norm_ds_id}' does not exist.")
                    if str(ds["site_id"]) != norm_site:
                        raise StorageIntegrityError(f"Cross-site freeze rejected for dataset '{norm_ds_id}'.")
                    if str(ds["status"]) == "FROZEN":
                        return self._row_to_dataset_version(ds)
                    if str(ds["status"]) != "DRAFT":
                        raise StorageIntegrityError(
                            f"Cannot freeze dataset '{norm_ds_id}' from status '{ds['status']}'."
                        )

                    tel_rows = conn.execute(
                        """
                        SELECT tr.* FROM dataset_telemetry_links l
                        JOIN telemetry_records tr ON tr.id = l.telemetry_record_id
                        WHERE l.site_id = %s AND l.dataset_id = %s
                        ORDER BY tr.source_timestamp_utc ASC, tr.id ASC
                        """,
                        (norm_site, norm_ds_id),
                    ).fetchall()
                    records = [self._row_to_record(r) for r in tel_rows]
                    digest, row_cnt = compute_dataset_fingerprint_df_v1(
                        site_id=norm_site,
                        asset_type=str(ds["asset_type"]),
                        asset_id=ds["asset_id"],
                        window_start_utc=_dt_to_utc_iso(ds["window_start_utc"]) if ds["window_start_utc"] is not None else None,
                        window_end_utc=_dt_to_utc_iso(ds["window_end_utc"]) if ds["window_end_utc"] is not None else None,
                        inclusion_criteria=_parse_json_col(ds["inclusion_criteria_json"]),
                        records=records,
                    )
                    conn.execute(
                        """
                        UPDATE dataset_versions
                        SET status = 'FROZEN', content_sha256 = %s, row_count = %s, frozen_at_utc = %s
                        WHERE dataset_id = %s
                        """,
                        (digest, row_cnt, now_iso, norm_ds_id),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=ctx.user_id,
                        actor_username=ctx.username,
                        actor_role=ctx.role.value,
                        action="DATASET_FROZEN",
                        resource_type="dataset_version",
                        resource_id=norm_ds_id,
                        outcome="SUCCESS",
                        site_id=norm_site,
                        metadata={
                            "dataset_name": str(ds["dataset_name"]),
                            "version_tag": str(ds["version_tag"]),
                            "content_sha256": digest,
                            "row_count": row_cnt,
                            "site_id": norm_site,
                        },
                    )
                    updated = conn.execute(
                        "SELECT * FROM dataset_versions WHERE dataset_id = %s", (norm_ds_id,)
                    ).fetchone()
                    return self._row_to_dataset_version(updated)
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "freeze_dataset_version") from exc

    def archive_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> Any:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to archive dataset version.")

        ctx, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.ARCHIVE_DATASET,
            resource_type="dataset_version",
            resource_id=str(dataset_id),
        )
        norm_ds_id = str(dataset_id or "").strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            try:
                with conn.transaction():
                    ds = conn.execute(
                        "SELECT * FROM dataset_versions WHERE dataset_id = %s FOR UPDATE",
                        (norm_ds_id,),
                    ).fetchone()
                    if ds is None:
                        raise StorageIntegrityError(f"Dataset '{norm_ds_id}' does not exist.")
                    if str(ds["site_id"]) != norm_site:
                        raise StorageIntegrityError(f"Cross-site archive rejected for dataset '{norm_ds_id}'.")
                    if str(ds["status"]) == "ARCHIVED":
                        return self._row_to_dataset_version(ds)
                    conn.execute(
                        "UPDATE dataset_versions SET status = 'ARCHIVED', archived_at_utc = %s WHERE dataset_id = %s",
                        (now_iso, norm_ds_id),
                    )
                    self._insert_audit_event_in_tx(
                        conn,
                        occurred_at_utc=now_iso,
                        actor_user_id=ctx.user_id,
                        actor_username=ctx.username,
                        actor_role=ctx.role.value,
                        action="DATASET_ARCHIVED",
                        resource_type="dataset_version",
                        resource_id=norm_ds_id,
                        outcome="SUCCESS",
                        site_id=norm_site,
                        metadata={
                            "dataset_name": str(ds["dataset_name"]),
                            "version_tag": str(ds["version_tag"]),
                            "previous_status": str(ds["status"]),
                            "site_id": norm_site,
                        },
                    )
                    updated = conn.execute(
                        "SELECT * FROM dataset_versions WHERE dataset_id = %s", (norm_ds_id,)
                    ).fetchone()
                    return self._row_to_dataset_version(updated)
            except psycopg.Error as exc:
                raise map_postgres_error(exc, "archive_dataset_version") from exc

    def get_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> Any:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to view dataset version.")

        _, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.VIEW_GOVERNANCE,
            resource_type="dataset_version",
            resource_id=str(dataset_id),
        )
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM dataset_versions WHERE site_id = %s AND dataset_id = %s",
                (norm_site, str(dataset_id).strip()),
            ).fetchone()
            return self._row_to_dataset_version(row) if row is not None else None

    def list_dataset_telemetry(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        limit: int = 1000,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> list[NormalizedTelemetryRecord]:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError("Authentication required to list dataset telemetry.")

        _, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            site_id,
            Permission.VIEW_GOVERNANCE,
            resource_type="dataset_version",
            resource_id=str(dataset_id),
        )
        eff_limit = max(1, min(10000, int(limit)))
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT tr.* FROM dataset_telemetry_links l
                JOIN telemetry_records tr ON tr.id = l.telemetry_record_id
                WHERE l.site_id = %s AND l.dataset_id = %s
                ORDER BY tr.source_timestamp_utc ASC, tr.id ASC
                LIMIT %s
                """,
                (norm_site, str(dataset_id).strip(), eff_limit),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]
