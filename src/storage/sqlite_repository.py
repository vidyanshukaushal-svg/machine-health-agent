"""SQLite WAL-mode TelemetryRepository implementation (Phase 3A)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterable
import uuid

from src.connectivity.conflict_resolver import build_scoped_dedup_key, record_source_identity_key
from src.connectivity.models import (
    AnalysisApprovalToken,
    ConflictCategory,
    NormalizedTelemetryRecord,
    TelemetryConflict,
)
from src.storage.migrations import (
    CURRENT_SCHEMA_VERSION,
    apply_migrations,
    get_schema_version,
    inspect_unversioned_schema,
)
from src.storage.repository import (
    AdapterHealthRecord,
    AnalysisResultRecord,
    BackupResult,
    DATASET_FINGERPRINT_VERSION,
    DatasetVersionRecord,
    DuplicateEntityError,
    FeedbackReviewRecord,
    KeysetPaginationCursor,
    MaintenanceFeedbackRecord,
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


def _serialize_dedup_key(rec: NormalizedTelemetryRecord) -> str:
    return json.dumps(list(build_scoped_dedup_key(rec)), separators=(",", ":"), allow_nan=False)


class SQLiteTelemetryRepository(TelemetryRepository):
    """Thread-safe, WAL-enabled SQLite historian using parameterized SQL and atomic writes."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        timeout_sec: float = 10.0,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self.db_path = Path(db_path)
        self.timeout_sec = float(timeout_sec)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self._conn: sqlite3.Connection | None = None
        self.last_migration_backup_path: str | None = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise StoragePersistenceError("SQLiteTelemetryRepository is not initialized or is closed.")
        return self._conn

    def initialize(self) -> None:
        """Open SQLite in WAL mode, verify integrity (fail closed), and apply migrations."""
        if self._conn is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Read-only pre-flight on existing non-empty files so rejected DBs are never mutated (not even WAL header).
        if self.db_path.exists() and self.db_path.stat().st_size > 0:
            ro_conn: sqlite3.Connection | None = None
            try:
                ro_conn = sqlite3.connect(f"file:{self.db_path.resolve()}?mode=ro", uri=True)
                ic_rows = ro_conn.execute("PRAGMA integrity_check").fetchall()
                if not ic_rows or any(str(r[0]).lower() != "ok" for r in ic_rows):
                    raise StorageIntegrityError(
                        f"SQLite integrity check failed for '{self.db_path}': {[r[0] for r in ic_rows]}"
                    )
                ro_ver = get_schema_version(ro_conn)
                if ro_ver < 0 or ro_ver > CURRENT_SCHEMA_VERSION:
                    raise StorageIntegrityError(
                        f"Unexpected schema version {ro_ver} in '{self.db_path}' "
                        f"(supported 0..{CURRENT_SCHEMA_VERSION})."
                    )
                if ro_ver == 0:
                    is_empty, existing_objects = inspect_unversioned_schema(ro_conn)
                    if not is_empty:
                        raise StorageIntegrityError(
                            f"Refusing automatic migration of non-empty unversioned database '{self.db_path}' "
                            f"(existing objects without recognized migration history: {existing_objects}). "
                            "Use an explicit recovery procedure."
                        )
            except StorageIntegrityError:
                raise
            except sqlite3.DatabaseError as exc:
                raise StorageIntegrityError(
                    f"Unable to open or verify SQLite historian '{self.db_path}': {exc}"
                ) from exc
            finally:
                if ro_conn is not None:
                    try:
                        ro_conn.close()
                    except Exception:
                        pass

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=self.timeout_sec,
                isolation_level=None,  # Explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")

            # Fail closed if existing database fails integrity check
            check_rows = conn.execute("PRAGMA integrity_check").fetchall()
            if not check_rows or any(str(r[0]).lower() != "ok" for r in check_rows):
                raise StorageIntegrityError(
                    f"SQLite integrity check failed for '{self.db_path}': {[r[0] for r in check_rows]}"
                )

            existing_ver = get_schema_version(conn)
            if existing_ver < 0 or existing_ver > CURRENT_SCHEMA_VERSION:
                raise StorageIntegrityError(
                    f"Unexpected schema version {existing_ver} in '{self.db_path}' "
                    f"(supported 0..{CURRENT_SCHEMA_VERSION})."
                )

            if existing_ver == 0:
                is_empty, existing_objects = inspect_unversioned_schema(conn)
                if not is_empty:
                    raise StorageIntegrityError(
                        f"Refusing automatic migration of non-empty unversioned database '{self.db_path}' "
                        f"(existing objects without recognized migration history: {existing_objects}). "
                        "Use an explicit recovery procedure."
                    )

            if 0 < existing_ver < CURRENT_SCHEMA_VERSION:
                backup_path = self._create_pre_migration_backup(conn, existing_ver)
                self.last_migration_backup_path = str(backup_path)

            apply_migrations(conn)
            self._conn = conn
        except StorageIntegrityError:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            raise
        except (sqlite3.DatabaseError, ValueError) as exc:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            raise StorageIntegrityError(
                f"Unable to open or verify SQLite historian '{self.db_path}': {exc}"
            ) from exc

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def get_pragma_settings(self) -> dict[str, Any]:
        """Inspect active SQLite WAL and foreign-key PRAGMAs."""
        conn = self._require_conn()
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        bt = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        return {"journal_mode": str(jm), "foreign_keys": int(fk), "busy_timeout": int(bt)}

    def check_storage_health(self) -> StorageHealthStatus:
        """Run PRAGMA quick_check, schema version, WAL, and foreign-key verification (fail closed)."""
        checked_at = datetime.now(timezone.utc).isoformat()
        if self._conn is None:
            return StorageHealthStatus(
                healthy=False,
                integrity_check_result="disconnected",
                schema_version=0,
                journal_mode="unknown",
                foreign_keys_enabled=False,
                db_size_bytes=self.db_path.stat().st_size if self.db_path.exists() else 0,
                checked_at_utc=checked_at,
                error_detail="SQLiteTelemetryRepository is not initialized or is closed.",
            )
        try:
            conn = self._conn
            qc_rows = conn.execute("PRAGMA quick_check").fetchall()
            qc_str = "; ".join(str(r[0]) for r in qc_rows) if qc_rows else "empty"
            qc_ok = bool(qc_rows) and all(str(r[0]).lower() == "ok" for r in qc_rows)
            schema_ver = get_schema_version(conn)
            pragmas = self.get_pragma_settings()
            db_size = self.db_path.stat().st_size if self.db_path.exists() else 0

            fk_ok = pragmas["foreign_keys"] == 1
            schema_ok = schema_ver == CURRENT_SCHEMA_VERSION
            healthy = qc_ok and fk_ok and schema_ok
            err = None
            if not healthy:
                err = (
                    f"quick_check={qc_str}, schema_version={schema_ver} "
                    f"(expected {CURRENT_SCHEMA_VERSION}), foreign_keys={pragmas['foreign_keys']}"
                )
            return StorageHealthStatus(
                healthy=healthy,
                integrity_check_result=qc_str,
                schema_version=schema_ver,
                journal_mode=pragmas["journal_mode"],
                foreign_keys_enabled=fk_ok,
                db_size_bytes=db_size,
                checked_at_utc=checked_at,
                error_detail=err,
            )
        except Exception as exc:
            return StorageHealthStatus(
                healthy=False,
                integrity_check_result="error",
                schema_version=0,
                journal_mode="unknown",
                foreign_keys_enabled=False,
                db_size_bytes=self.db_path.stat().st_size if self.db_path.exists() else 0,
                checked_at_utc=checked_at,
                error_detail=str(exc),
            )

    def query_telemetry_window(self, query: TelemetryWindowQuery) -> TelemetryPageResult:
        """Query bounded historical records using composite (source_timestamp_utc, id) keyset pagination."""
        if not isinstance(query, TelemetryWindowQuery):
            raise TypeError("query must be a TelemetryWindowQuery instance.")
        conn = self._require_conn()

        clauses = ["site_id = ?", "asset_type = ?", "asset_id = ?"]
        params: list[Any] = [query.site_id, query.asset_type, query.asset_id]

        if query.sensor_names:
            placeholders = ", ".join("?" for _ in query.sensor_names)
            clauses.append(f"sensor_name IN ({placeholders})")
            params.extend(query.sensor_names)

        if query.include_unaligned:
            clauses.append("source_timestamp_utc IS NULL")
            if query.unaligned_cursor_id is not None:
                clauses.append("id > ?")
                params.append(int(query.unaligned_cursor_id))
            where_sql = " AND ".join(clauses)
            params.append(int(query.page_size) + 1)
            rows = conn.execute(
                f"SELECT * FROM telemetry_records WHERE {where_sql} ORDER BY id ASC LIMIT ?",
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
            clauses.append("source_timestamp_utc >= ?")
            params.append(query.start_utc)
        if query.end_utc is not None:
            clauses.append("source_timestamp_utc < ?")
            params.append(query.end_utc)
        if query.cursor is not None:
            clauses.append(
                "(source_timestamp_utc > ? OR (source_timestamp_utc = ? AND id > ?))"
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
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()

        has_more = len(rows) > query.page_size
        page_rows = rows[: query.page_size]
        next_cursor = (
            KeysetPaginationCursor(
                cursor_source_timestamp_utc=str(page_rows[-1]["source_timestamp_utc"]),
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

    def save_telemetry_records(
        self, records: Iterable[NormalizedTelemetryRecord], *, site_id: str = "default"
    ) -> dict[str, int]:
        conn = self._require_conn()
        rec_list = list(records)
        if not rec_list:
            return {"inserted": 0, "duplicates": 0, "total": 0}
        eff_site = str(site_id or "default").strip().lower()

        now_utc = datetime.now(timezone.utc).isoformat()
        inserted = 0
        duplicates = 0

        conn.execute("BEGIN IMMEDIATE")
        try:
            for rec in rec_list:
                if not isinstance(rec, NormalizedTelemetryRecord):
                    raise TypeError(f"Expected NormalizedTelemetryRecord, got {type(rec).__name__}.")
                dedup_key_str = _serialize_dedup_key(rec)
                existing = conn.execute(
                    "SELECT id FROM telemetry_records WHERE site_id = ? AND scoped_dedup_key = ?",
                    (eff_site, dedup_key_str),
                ).fetchone()
                if existing is not None:
                    duplicates += 1
                    conn.execute(
                        """
                        INSERT INTO duplicate_arrivals (
                            site_id, telemetry_record_id, scoped_dedup_key, source_identity,
                            message_id, source_timestamp, received_timestamp, recorded_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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

                is_sim_int = None if rec.is_simulated is None else (1 if rec.is_simulated else 0)
                conn.execute(
                    """
                    INSERT INTO telemetry_records (
                        site_id, scoped_dedup_key, asset_type, asset_id, sensor_name, sensor_value,
                        expected_unit, raw_unit, source_timestamp, received_timestamp,
                        source_timestamp_utc, timezone_status, source_protocol,
                        source_endpoint_id, connection_id, source_quality, message_id,
                        source_provenance, is_simulated, unit_verified, is_valid,
                        is_stale, is_trusted, validation_issues_json, metadata_json, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        is_sim_int,
                        1 if rec.unit_verified else 0,
                        1 if rec.is_valid else 0,
                        1 if rec.is_stale else 0,
                        1 if rec.is_trusted else 0,
                        json.dumps(list(rec.validation_issues)),
                        json.dumps([list(pair) for pair in rec.metadata]),
                        now_utc,
                    ),
                )
                inserted += 1
            conn.commit()
        except Exception as exc:
            conn.rollback()
            if isinstance(exc, TypeError):
                raise
            if isinstance(exc, sqlite3.OperationalError):
                msg = str(exc).lower()
                if any(tok in msg for tok in ("locked", "busy", "temporarily", "timeout", "i/o")):
                    raise StorageTransientError(
                        f"Transient SQLite error while persisting telemetry records: {exc}"
                    ) from exc
            if isinstance(exc, sqlite3.IntegrityError):
                if "unique" in str(exc).lower():
                    raise DuplicateEntityError(
                        f"Duplicate entity while persisting telemetry records: {exc}"
                    ) from exc
                raise StorageIntegrityError(
                    f"Integrity error while persisting telemetry records: {exc}"
                ) from exc
            raise StoragePersistenceError(f"Failed to persist telemetry records atomically: {exc}") from exc

        return {"inserted": inserted, "duplicates": duplicates, "total": len(rec_list)}

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> NormalizedTelemetryRecord:
        sim_raw = row["is_simulated"]
        is_sim = None if sim_raw is None else bool(int(sim_raw))
        issues = tuple(json.loads(row["validation_issues_json"]))
        meta_raw = json.loads(row["metadata_json"])
        meta = tuple((item[0], item[1]) for item in meta_raw)
        return NormalizedTelemetryRecord(
            asset_type=row["asset_type"],
            asset_id=row["asset_id"],
            sensor_name=row["sensor_name"],
            sensor_value=row["sensor_value"],
            expected_unit=row["expected_unit"],
            source_timestamp=row["source_timestamp"],
            received_timestamp=row["received_timestamp"],
            source_protocol=row["source_protocol"],
            source_endpoint_id=row["source_endpoint_id"],
            source_quality=row["source_quality"],
            message_id=row["message_id"],
            is_valid=bool(int(row["is_valid"])),
            is_stale=bool(int(row["is_stale"])),
            is_trusted=bool(int(row["is_trusted"])),
            validation_issues=issues,
            raw_unit=row["raw_unit"],
            metadata=meta,
            source_provenance=row["source_provenance"],
            is_simulated=is_sim,
            unit_verified=bool(int(row["unit_verified"])),
            source_timestamp_utc=row["source_timestamp_utc"],
            timezone_status=row["timezone_status"],
            connection_id=row["connection_id"],
        )

    def get_telemetry_records(
        self,
        asset_type: str,
        asset_id: str,
        *,
        limit: int | None = None,
        site_id: str = "default",
    ) -> list[NormalizedTelemetryRecord]:
        conn = self._require_conn()
        eff_site = str(site_id or "default").strip().lower()
        atype = str(asset_type).strip().lower()
        aid = str(asset_id).strip()
        if limit is not None and limit > 0:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM telemetry_records
                    WHERE site_id = ? AND asset_type = ? AND asset_id = ?
                    ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (eff_site, atype, aid, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM telemetry_records
                WHERE site_id = ? AND asset_type = ? AND asset_id = ?
                ORDER BY id ASC
                """,
                (eff_site, atype, aid),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_duplicate_arrivals(
        self, asset_type: str, asset_id: str, *, site_id: str = "default"
    ) -> list[dict[str, Any]]:
        conn = self._require_conn()
        eff_site = str(site_id or "default").strip().lower()
        rows = conn.execute(
            """
            SELECT d.* FROM duplicate_arrivals d
            JOIN telemetry_records t ON d.telemetry_record_id = t.id
            WHERE d.site_id = ? AND t.site_id = ? AND t.asset_type = ? AND t.asset_id = ?
            ORDER BY d.id ASC
            """,
            (eff_site, eff_site, str(asset_type).strip().lower(), str(asset_id).strip()),
        ).fetchall()
        return [dict(r) for r in rows]

    def save_conflicts(
        self, conflicts: Iterable[TelemetryConflict], *, site_id: str = "default"
    ) -> int:
        conn = self._require_conn()
        conflict_list = list(conflicts)
        if not conflict_list:
            return 0
        eff_site = str(site_id or "default").strip().lower()
        now_utc = datetime.now(timezone.utc).isoformat()
        saved = 0
        conn.execute("BEGIN IMMEDIATE")
        try:
            for c in conflict_list:
                dedup_keys = [_serialize_dedup_key(r) for r in c.records]
                conn.execute(
                    """
                    INSERT OR IGNORE INTO telemetry_conflicts (
                        conflict_id, site_id, category, asset_type, asset_id, sensor_name,
                        aligned_timestamp_utc, blocking, details, record_dedup_keys_json, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.conflict_id,
                        eff_site,
                        c.category.value,
                        str(c.asset_type).strip().lower(),
                        str(c.asset_id).strip(),
                        c.sensor_name,
                        c.aligned_timestamp_utc,
                        1 if c.blocking else 0,
                        c.details,
                        json.dumps(dedup_keys),
                        now_utc,
                    ),
                )
                saved += 1
            conn.commit()
        except Exception as exc:
            conn.rollback()
            raise StoragePersistenceError(f"Failed to persist conflicts: {exc}") from exc
        return saved

    def get_conflicts(
        self, asset_type: str, asset_id: str, *, site_id: str = "default"
    ) -> list[TelemetryConflict]:
        conn = self._require_conn()
        eff_site = str(site_id or "default").strip().lower()
        rows = conn.execute(
            """
            SELECT * FROM telemetry_conflicts
            WHERE site_id = ? AND asset_type = ? AND asset_id = ?
            ORDER BY created_at_utc ASC, conflict_id ASC
            """,
            (eff_site, str(asset_type).strip().lower(), str(asset_id).strip()),
        ).fetchall()
        out: list[TelemetryConflict] = []
        for row in rows:
            dedup_keys = json.loads(row["record_dedup_keys_json"])
            linked_recs: list[NormalizedTelemetryRecord] = []
            for dk in dedup_keys:
                rec_row = conn.execute(
                    "SELECT * FROM telemetry_records WHERE site_id = ? AND scoped_dedup_key = ?",
                    (eff_site, dk),
                ).fetchone()
                if rec_row is not None:
                    linked_recs.append(self._row_to_record(rec_row))
            out.append(
                TelemetryConflict(
                    conflict_id=row["conflict_id"],
                    category=ConflictCategory(row["category"]),
                    asset_type=row["asset_type"],
                    asset_id=row["asset_id"],
                    sensor_name=row["sensor_name"],
                    aligned_timestamp_utc=row["aligned_timestamp_utc"],
                    records=tuple(linked_recs),
                    blocking=bool(int(row["blocking"])),
                    details=row["details"],
                )
            )
        return out

    def save_prepared_snapshot(self, prepared: PreparedAnalysisSnapshot) -> str:
        conn = self._require_conn()
        now_utc = datetime.now(timezone.utc).isoformat()
        align_json = json.dumps(
            {
                "mode": prepared.alignment_config.mode.value,
                "tolerance_sec": prepared.alignment_config.tolerance_sec,
                "multi_candidate_policy": prepared.alignment_config.multi_candidate_policy.value,
                "nearest_tie_breaker": prepared.alignment_config.nearest_tie_breaker.value,
                "algo_version": prepared.alignment_config.algo_version,
            },
            sort_keys=True,
        )
        policies_json = json.dumps(
            [
                {
                    "sensor_name": p.sensor_name,
                    "pinned_source_key": p.pinned_source_key,
                    "time_ranges": [asdict(r) for r in p.time_ranges],
                }
                for p in prepared.source_policies
            ],
            sort_keys=True,
        )
        trust_json = json.dumps(asdict(prepared.trust_report), sort_keys=True)

        # Ensure all records in this snapshot exist and link them atomically
        all_recs = list(prepared.policy_evaluation.selected_records) + list(
            prepared.policy_evaluation.superseded_records
        )

        eff_site = str(getattr(prepared, "site_id", "default") or "default").strip().lower()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT OR IGNORE INTO analysis_snapshots (
                    snapshot_hash, site_id, asset_type, asset_id, alignment_config_json,
                    source_policies_json, trust_report_json, ready_for_approval,
                    blocking_reasons_json, window_start_utc, window_end_utc, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prepared.snapshot_hash,
                    eff_site,
                    prepared.asset_type,
                    prepared.asset_id,
                    align_json,
                    policies_json,
                    trust_json,
                    1 if prepared.ready_for_approval else 0,
                    json.dumps(list(prepared.blocking_reasons)),
                    prepared.window_start_utc,
                    prepared.window_end_utc,
                    now_utc,
                ),
            )
            for rec in all_recs:
                dk = _serialize_dedup_key(rec)
                rec_row = conn.execute(
                    "SELECT id FROM telemetry_records WHERE site_id = ? AND scoped_dedup_key = ?",
                    (eff_site, dk),
                ).fetchone()
                if rec_row is None:
                    raise StoragePersistenceError(
                        f"Cannot link snapshot '{prepared.snapshot_hash}' to unpersisted telemetry record '{dk}'."
                    )
                conn.execute(
                    "INSERT OR IGNORE INTO snapshot_telemetry_links (snapshot_hash, telemetry_record_id) VALUES (?, ?)",
                    (prepared.snapshot_hash, int(rec_row["id"])),
                )
            conn.commit()
        except Exception as exc:
            conn.rollback()
            if isinstance(exc, StoragePersistenceError):
                raise
            raise StoragePersistenceError(f"Failed to persist prepared snapshot: {exc}") from exc
        return prepared.snapshot_hash

    def get_snapshot_metadata(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> dict[str, Any] | None:
        from src.security.models import normalize_site_id

        norm_site = normalize_site_id(site_id)
        conn = self._require_conn()
        row = conn.execute(
            "SELECT * FROM analysis_snapshots WHERE snapshot_hash = ? AND site_id = ?",
            (snapshot_hash, norm_site),
        ).fetchone()
        if row is None:
            return None
        return {
            "snapshot_hash": row["snapshot_hash"],
            "site_id": row["site_id"],
            "asset_type": row["asset_type"],
            "asset_id": row["asset_id"],
            "alignment_config": json.loads(row["alignment_config_json"]),
            "source_policies": json.loads(row["source_policies_json"]),
            "trust_report": json.loads(row["trust_report_json"]),
            "ready_for_approval": bool(int(row["ready_for_approval"])),
            "blocking_reasons": json.loads(row["blocking_reasons_json"]),
            "window_start_utc": row["window_start_utc"],
            "window_end_utc": row["window_end_utc"],
            "created_at_utc": row["created_at_utc"],
        }

    def get_snapshot_telemetry_records(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[NormalizedTelemetryRecord]:
        from src.security.models import normalize_site_id

        norm_site = normalize_site_id(site_id)
        conn = self._require_conn()
        rows = conn.execute(
            """
            SELECT t.* FROM telemetry_records t
            JOIN snapshot_telemetry_links l ON t.id = l.telemetry_record_id
            JOIN analysis_snapshots s ON l.snapshot_hash = s.snapshot_hash
            WHERE l.snapshot_hash = ? AND s.site_id = ? AND t.site_id = ?
            ORDER BY t.id ASC
            """,
            (snapshot_hash, norm_site, norm_site),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def save_approval_token(self, token: AnalysisApprovalToken) -> int:
        conn = self._require_conn()
        eff_site = str(getattr(token, "site_id", "default") or "default").strip().lower()
        conn.execute("BEGIN IMMEDIATE")
        try:
            snap = conn.execute(
                "SELECT site_id FROM analysis_snapshots WHERE snapshot_hash = ?",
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
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token.snapshot_hash,
                    eff_site,
                    token.asset_type,
                    token.asset_id,
                    token.approved_at_utc,
                    token.alignment_algo_version,
                    1 if token.units_confirmed else 0,
                    token.approved_by_user_id,
                    token.approved_by_username,
                    token.approved_role,
                ),
            )
            token_id = int(cur.lastrowid)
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
            conn.commit()
            return token_id
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            raise StoragePersistenceError(
                f"Approval token foreign-key or uniqueness violation: {exc}"
            ) from exc
        except Exception as exc:
            conn.rollback()
            if isinstance(exc, StoragePersistenceError):
                raise
            raise StoragePersistenceError(f"Failed to persist approval token: {exc}") from exc

    def get_approval_tokens(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[AnalysisApprovalToken]:
        from src.security.models import normalize_site_id

        norm_site = normalize_site_id(site_id)
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM approval_tokens WHERE snapshot_hash = ? AND site_id = ? ORDER BY token_id ASC",
            (snapshot_hash, norm_site),
        ).fetchall()
        return [
            AnalysisApprovalToken(
                asset_type=r["asset_type"],
                asset_id=r["asset_id"],
                snapshot_hash=r["snapshot_hash"],
                approved_at_utc=r["approved_at_utc"],
                alignment_algo_version=r["alignment_algo_version"],
                units_confirmed=bool(int(r["units_confirmed"])),
                approved_by_user_id=r["approved_by_user_id"],
                approved_by_username=r["approved_by_username"],
                approved_role=r["approved_role"],
                approval_token_id=int(r["token_id"]),
                site_id=str(r["site_id"]),
            )
            for r in rows
        ]

    def save_analysis_result(self, result: AnalysisResultRecord) -> int:
        conn = self._require_conn()
        eff_site = str(getattr(result, "site_id", "default") or "default").strip().lower()
        now_utc = result.created_at_utc or datetime.now(timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        try:
            snap = conn.execute(
                "SELECT site_id FROM analysis_snapshots WHERE snapshot_hash = ?",
                (result.snapshot_hash,),
            ).fetchone()
            if snap is not None and str(snap["site_id"]) != eff_site:
                raise StoragePersistenceError(
                    f"Analysis result site_id '{eff_site}' does not match snapshot site_id '{snap['site_id']}'."
                )
            tok = conn.execute(
                "SELECT site_id FROM approval_tokens WHERE token_id = ?",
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
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            )
            rid = int(cur.lastrowid)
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
            conn.commit()
            return rid
        except sqlite3.IntegrityError as exc:
            conn.rollback()
            raise StoragePersistenceError(
                f"Analysis result foreign-key violation: {exc}"
            ) from exc
        except Exception as exc:
            conn.rollback()
            if isinstance(exc, StoragePersistenceError):
                raise
            raise StoragePersistenceError(f"Failed to persist analysis result: {exc}") from exc

    def get_analysis_results(
        self, snapshot_hash: str, *, site_id: str = "default"
    ) -> list[AnalysisResultRecord]:
        from src.security.models import normalize_site_id

        norm_site = normalize_site_id(site_id)
        conn = self._require_conn()
        rows = conn.execute(
            "SELECT * FROM analysis_results WHERE snapshot_hash = ? AND site_id = ? ORDER BY result_id ASC",
            (snapshot_hash, norm_site),
        ).fetchall()
        return [
            AnalysisResultRecord(
                result_id=int(r["result_id"]),
                snapshot_hash=r["snapshot_hash"],
                approval_token_id=int(r["approval_token_id"]),
                asset_type=r["asset_type"],
                asset_id=r["asset_id"],
                overall_status=r["overall_status"],
                maintenance_urgency=r["maintenance_urgency"],
                maintenance_decision_trust=r["maintenance_decision_trust"],
                result_payload_json=r["result_payload_json"],
                report_ref=r["report_ref"],
                created_at_utc=r["created_at_utc"],
                executed_by_user_id=r["executed_by_user_id"],
                executed_by_username=r["executed_by_username"],
                executed_role=r["executed_role"],
                site_id=str(r["site_id"]),
            )
            for r in rows
        ]

    @staticmethod
    def _parse_utc_for_age(raw: str | None) -> datetime | None:
        if not isinstance(raw, str) or not raw.strip():
            return None
        text = raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
        if dt.tzinfo is None or dt.utcoffset() is None:
            return None
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _collect_protected_record_ids(conn: sqlite3.Connection) -> set[int]:
        """Collect all telemetry_records.id protected by snapshots, approvals, results, or conflicts."""
        protected: set[int] = set()
        for r in conn.execute("SELECT DISTINCT telemetry_record_id FROM snapshot_telemetry_links").fetchall():
            protected.add(int(r[0]))
        for r in conn.execute("SELECT record_dedup_keys_json FROM telemetry_conflicts").fetchall():
            try:
                keys = json.loads(r[0])
            except Exception as exc:
                raise StoragePersistenceError(f"Unparseable conflict reference JSON: {exc}") from exc
            for dk in keys:
                rec_row = conn.execute(
                    "SELECT id FROM telemetry_records WHERE scoped_dedup_key = ?", (dk,)
                ).fetchone()
                if rec_row is not None:
                    protected.add(int(rec_row[0]))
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
        conn = self._require_conn()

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
            actor_ctx = authorize_live_session(
                auth_service,
                session_secret,
                Permission.MANAGE_RETENTION,
                now_utc=ref_now,
                audit_service=AuditLogService(self),
                resource_type="telemetry_historian",
                resource_id=str(self.db_path.name),
            )
            if not approved_by_operator:
                raise PermissionError(
                    "Actual retention pruning requires both dry_run=False and approved_by_operator=True."
                )
            actor_uid = actor_ctx.user_id
            actor_uname = actor_ctx.username
            actor_role = actor_ctx.role.value

        protected_ids = self._collect_protected_record_ids(conn)
        all_rows = conn.execute("SELECT * FROM telemetry_records ORDER BY id ASC").fetchall()

        eligible_rows: list[sqlite3.Row] = []
        protected_count = 0
        for row in all_rows:
            rid = int(row["id"])
            ts_dt = self._parse_utc_for_age(row["source_timestamp_utc"])
            if ts_dt is None:
                # Fail closed: unparseable/missing UTC timestamp cannot be pruned by age
                protected_count += 1
                continue
            if ts_dt >= cutoff_dt:
                continue
            if rid in protected_ids:
                protected_count += 1
                continue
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

        if policy.archive_before_delete:
            if not policy.archive_path:
                raise ValueError("archive_path is required when archive_before_delete=True.")
            dest_archive = Path(policy.archive_path)
            if dest_archive.exists():
                raise FileExistsError(f"Archive destination already exists: '{dest_archive}'.")
            dest_archive.parent.mkdir(parents=True, exist_ok=True)

            eligible_id_list = [int(r["id"]) for r in eligible_rows]
            placeholders = ", ".join("?" for _ in eligible_id_list)
            dup_rows = conn.execute(
                f"SELECT * FROM duplicate_arrivals WHERE telemetry_record_id IN ({placeholders}) ORDER BY id ASC",
                tuple(eligible_id_list),
            ).fetchall()

            archive_payload = {
                "cutoff_utc": cutoff_iso,
                "telemetry_records": [dict(r) for r in eligible_rows],
                "duplicate_arrivals": [dict(d) for d in dup_rows],
            }
            serialized = json.dumps(archive_payload, sort_keys=True, indent=2).encode("utf-8")
            archive_sha256 = hashlib.sha256(serialized).hexdigest()

            tmp_archive = dest_archive.with_name(f"{dest_archive.name}.tmp.{uuid.uuid4().hex[:8]}")
            try:
                with open(tmp_archive, "wb") as fh:
                    fh.write(serialized)
                    fh.flush()
                    os.fsync(fh.fileno())
                # Verify written archive bytes & counts before publishing
                read_back = tmp_archive.read_bytes()
                if hashlib.sha256(read_back).hexdigest() != archive_sha256:
                    raise StoragePersistenceError("Archive checksum verification failed.")
                parsed_back = json.loads(read_back.decode("utf-8"))
                if len(parsed_back.get("telemetry_records", [])) != len(eligible_rows):
                    raise StoragePersistenceError("Archive record count verification failed.")
                if dest_archive.exists():
                    raise FileExistsError(f"Archive destination already exists: '{dest_archive}'.")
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

        # Begin atomic SQLite deletion with in-transaction re-verification
        eligible_id_list = [int(r["id"]) for r in eligible_rows]
        conn.execute("BEGIN IMMEDIATE")
        try:
            recheck_protected = self._collect_protected_record_ids(conn)
            for eid in eligible_id_list:
                if eid in recheck_protected:
                    raise StoragePersistenceError(
                        f"Record id={eid} became protected before deletion; aborting prune."
                    )
            placeholders = ", ".join("?" for _ in eligible_id_list)
            cur_dup = conn.execute(
                f"DELETE FROM duplicate_arrivals WHERE telemetry_record_id IN ({placeholders})",
                tuple(eligible_id_list),
            )
            cur_tel = conn.execute(
                f"DELETE FROM telemetry_records WHERE id IN ({placeholders})",
                tuple(eligible_id_list),
            )
            self._insert_audit_event_in_tx(
                conn,
                action="RETENTION_EXECUTED",
                resource_type="telemetry_historian",
                resource_id=str(self.db_path.name),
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
            conn.commit()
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
        except Exception as exc:
            conn.rollback()
            unused_note = (
                f" Verified unused archive retained at '{archive_path_str}'."
                if archive_published and archive_path_str
                else ""
            )
            raise StoragePersistenceError(
                f"Retention deletion rolled back safely: {exc}.{unused_note}"
            ) from exc

    @staticmethod
    def _validate_sqlite_file_strict(path: Path) -> tuple[int, str]:
        """Validate integrity, schema version, required tables, and FK consistency on a DB file."""
        required_tables = {
            "schema_migrations",
            "telemetry_records",
            "duplicate_arrivals",
            "telemetry_conflicts",
            "analysis_snapshots",
            "snapshot_telemetry_links",
            "approval_tokens",
            "analysis_results",
        }
        check_conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
        try:
            check_conn.execute("PRAGMA foreign_keys = ON")
            ic_rows = check_conn.execute("PRAGMA integrity_check").fetchall()
            ic_str = "; ".join(str(r[0]) for r in ic_rows) if ic_rows else "empty"
            if not ic_rows or any(str(r[0]).lower() != "ok" for r in ic_rows):
                raise StorageIntegrityError(f"Backup/restore integrity_check failed: {ic_str}")

            tables = {
                str(r[0])
                for r in check_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            missing = required_tables - tables
            if missing:
                raise StorageIntegrityError(f"Database missing required tables: {sorted(missing)}")

            schema_ver = get_schema_version(check_conn)
            if schema_ver <= 0 or schema_ver > CURRENT_SCHEMA_VERSION:
                raise StorageIntegrityError(
                    f"Incompatible schema version {schema_ver} (supported 1..{CURRENT_SCHEMA_VERSION})."
                )

            fk_violations = check_conn.execute("PRAGMA foreign_key_check").fetchall()
            if fk_violations:
                raise StorageIntegrityError(f"Foreign-key violations detected: {len(fk_violations)}")

            return schema_ver, ic_str
        except StorageIntegrityError:
            raise
        except sqlite3.DatabaseError as exc:
            raise StorageIntegrityError(f"SQLite validation failed for '{path}': {exc}") from exc
        finally:
            check_conn.close()

    def create_backup(self, destination_path: Path | str) -> BackupResult:
        src_conn = self._require_conn()
        dest = Path(destination_path)
        if dest.resolve() == self.db_path.resolve():
            raise StoragePersistenceError("Cannot back up directly over the active database path.")
        if dest.exists():
            raise FileExistsError(f"Backup destination already exists: '{dest}'.")
        dest.parent.mkdir(parents=True, exist_ok=True)

        tmp_dest = dest.with_name(f"{dest.name}.tmp.{uuid.uuid4().hex[:8]}")
        dest_conn: sqlite3.Connection | None = None
        try:
            dest_conn = sqlite3.connect(str(tmp_dest))
            src_conn.backup(dest_conn, pages=100)
            dest_conn.commit()
            dest_conn.close()
            dest_conn = None

            schema_ver, ic_str = self._validate_sqlite_file_strict(tmp_dest)
            if dest.exists():
                raise FileExistsError(f"Backup destination already exists: '{dest}'.")
            os.replace(tmp_dest, dest)
            from src.security.audit_log import AuditLogService

            AuditLogService(self).record_event(
                action="BACKUP_CREATED",
                resource_type="historian_backup",
                resource_id=str(dest.name),
                outcome="SUCCESS",
                metadata={"schema_version": schema_ver, "size_bytes": dest.stat().st_size},
            )
            return BackupResult(
                destination_path=str(dest),
                schema_version=schema_ver,
                integrity_check_result=ic_str,
                db_size_bytes=dest.stat().st_size,
                created_at_utc=datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            if dest_conn is not None:
                try:
                    dest_conn.close()
                except Exception:
                    pass
            if tmp_dest.exists():
                try:
                    tmp_dest.unlink()
                except Exception:
                    pass
            raise

    def restore_backup(self, backup_path: Path | str, target_path: Path | str) -> RestoreResult:
        src_backup = Path(backup_path)
        target = Path(target_path)
        if not src_backup.exists():
            raise FileNotFoundError(f"Backup file not found: '{src_backup}'.")
        if target.resolve() == self.db_path.resolve():
            raise StoragePersistenceError("Refusing to restore directly over the active database.")
        if target.exists():
            raise FileExistsError(f"Restore target already exists: '{target}'.")

        # 1. Validate source backup read-only before touching staging
        self._validate_sqlite_file_strict(src_backup)

        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f"{target.name}.staging.{uuid.uuid4().hex[:8]}")
        ro_conn: sqlite3.Connection | None = None
        st_conn: sqlite3.Connection | None = None
        try:
            ro_conn = sqlite3.connect(f"file:{src_backup.resolve()}?mode=ro", uri=True)
            st_conn = sqlite3.connect(str(staging), isolation_level=None)
            ro_conn.backup(st_conn, pages=100)
            st_conn.execute("PRAGMA foreign_keys = ON")
            apply_migrations(st_conn)
            st_conn.close()
            st_conn = None
            ro_conn.close()
            ro_conn = None

            schema_ver, ic_str = self._validate_sqlite_file_strict(staging)
            if target.exists():
                raise FileExistsError(f"Restore target already exists: '{target}'.")
            os.replace(staging, target)
            if self._conn is not None:
                from src.security.audit_log import AuditLogService

                AuditLogService(self).record_event(
                    action="RESTORE_EXECUTED",
                    resource_type="historian_restore",
                    resource_id=str(target.name),
                    outcome="SUCCESS",
                    metadata={"schema_version": schema_ver},
                )
            return RestoreResult(
                source_backup_path=str(src_backup),
                target_path=str(target),
                schema_version=schema_ver,
                integrity_check_result=ic_str,
                restored_at_utc=datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            for c in (st_conn, ro_conn):
                if c is not None:
                    try:
                        c.close()
                    except Exception:
                        pass
            if staging.exists():
                try:
                    staging.unlink()
                except Exception:
                    pass
            raise

    def _create_pre_migration_backup(
        self, conn: sqlite3.Connection, expected_schema_ver: int
    ) -> Path:
        """Create and strictly verify a pre-migration backup; refuse migration on failure."""
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = self.db_path.with_name(
            f"{self.db_path.name}.pre_v{CURRENT_SCHEMA_VERSION}_{ts_tag}_{uuid.uuid4().hex[:6]}.bak.db"
        )
        tmp_backup = backup_path.with_name(f"{backup_path.name}.tmp.{uuid.uuid4().hex[:6]}")
        dest_conn: sqlite3.Connection | None = None
        try:
            dest_conn = sqlite3.connect(str(tmp_backup))
            conn.backup(dest_conn, pages=100)
            dest_conn.commit()
            dest_conn.close()
            dest_conn = None

            bak_ver, _ic = self._validate_sqlite_file_strict(tmp_backup)
            if bak_ver != expected_schema_ver:
                raise StorageIntegrityError(
                    f"Pre-migration backup schema version mismatch: expected {expected_schema_ver}, got {bak_ver}."
                )
            os.replace(tmp_backup, backup_path)
            return backup_path
        except Exception as exc:
            if dest_conn is not None:
                try:
                    dest_conn.close()
                except Exception:
                    pass
            if tmp_backup.exists():
                try:
                    tmp_backup.unlink()
                except Exception:
                    pass
            if backup_path.exists():
                try:
                    backup_path.unlink()
                except Exception:
                    pass
            raise StorageIntegrityError(
                f"Pre-migration backup verification failed; refusing schema migration: {exc}"
            ) from exc

    def upsert_worker_status(self, record: WorkerStatusRecord) -> None:
        conn = self._require_conn()
        eff_site = str(getattr(record, "site_id", "default") or "default").strip().lower()
        now_iso = record.updated_at_utc or datetime.now(timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO ingestion_worker_state (
                    site_id, worker_name, instance_id, pid, status, started_at_utc, last_heartbeat_utc,
                    heartbeat_interval_sec, last_successful_commit_utc, staging_queue_size,
                    staging_queue_capacity, queue_utilization_pct, received_count, staged_count,
                    committed_count, duplicate_count, rejected_count, failed_count, recovered_count,
                    last_error_code, last_error_summary, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(site_id, worker_name) DO UPDATE SET
                    instance_id = excluded.instance_id,
                    pid = excluded.pid,
                    status = excluded.status,
                    started_at_utc = excluded.started_at_utc,
                    last_heartbeat_utc = excluded.last_heartbeat_utc,
                    heartbeat_interval_sec = excluded.heartbeat_interval_sec,
                    last_successful_commit_utc = excluded.last_successful_commit_utc,
                    staging_queue_size = excluded.staging_queue_size,
                    staging_queue_capacity = excluded.staging_queue_capacity,
                    queue_utilization_pct = excluded.queue_utilization_pct,
                    received_count = excluded.received_count,
                    staged_count = excluded.staged_count,
                    committed_count = excluded.committed_count,
                    duplicate_count = excluded.duplicate_count,
                    rejected_count = excluded.rejected_count,
                    failed_count = excluded.failed_count,
                    recovered_count = excluded.recovered_count,
                    last_error_code = excluded.last_error_code,
                    last_error_summary = excluded.last_error_summary,
                    updated_at_utc = excluded.updated_at_utc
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
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def get_worker_status(
        self, worker_name: str = "default", *, site_id: str = "default"
    ) -> WorkerStatusRecord | None:
        conn = self._require_conn()
        eff_site = str(site_id or "default").strip().lower()
        row = conn.execute(
            "SELECT * FROM ingestion_worker_state WHERE site_id = ? AND worker_name = ?",
            (eff_site, worker_name),
        ).fetchone()
        if row is None:
            return None
        return WorkerStatusRecord(
            worker_name=str(row["worker_name"]),
            instance_id=str(row["instance_id"]),
            pid=int(row["pid"]),
            status=str(row["status"]),
            started_at_utc=str(row["started_at_utc"]),
            last_heartbeat_utc=str(row["last_heartbeat_utc"]),
            heartbeat_interval_sec=float(row["heartbeat_interval_sec"]),
            last_successful_commit_utc=row["last_successful_commit_utc"],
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
            updated_at_utc=str(row["updated_at_utc"]),
            site_id=str(row["site_id"]),
        )

    def upsert_adapter_health(self, record: AdapterHealthRecord) -> None:
        conn = self._require_conn()
        eff_site = str(getattr(record, "site_id", "default") or "default").strip().lower()
        now_iso = record.updated_at_utc or datetime.now(timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO adapter_health_state (
                    site_id, connection_id, worker_instance_id, protocol, endpoint_redacted,
                    connection_state, reconnect_attempts, last_message_utc,
                    last_failure_reason_redacted, buffer_size, buffer_capacity,
                    dropped_count, duplicate_count, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(site_id, connection_id) DO UPDATE SET
                    worker_instance_id = excluded.worker_instance_id,
                    protocol = excluded.protocol,
                    endpoint_redacted = excluded.endpoint_redacted,
                    connection_state = excluded.connection_state,
                    reconnect_attempts = excluded.reconnect_attempts,
                    last_message_utc = excluded.last_message_utc,
                    last_failure_reason_redacted = excluded.last_failure_reason_redacted,
                    buffer_size = excluded.buffer_size,
                    buffer_capacity = excluded.buffer_capacity,
                    dropped_count = excluded.dropped_count,
                    duplicate_count = excluded.duplicate_count,
                    updated_at_utc = excluded.updated_at_utc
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
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def list_adapter_health(self, *, site_id: str | None = "default") -> list[AdapterHealthRecord]:
        conn = self._require_conn()
        if site_id is not None:
            rows = conn.execute(
                "SELECT * FROM adapter_health_state WHERE site_id = ? ORDER BY connection_id ASC",
                (str(site_id).strip().lower(),),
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
                last_message_utc=r["last_message_utc"],
                last_failure_reason_redacted=r["last_failure_reason_redacted"],
                buffer_size=int(r["buffer_size"]),
                buffer_capacity=int(r["buffer_capacity"]),
                dropped_count=int(r["dropped_count"]),
                duplicate_count=int(r["duplicate_count"]),
                updated_at_utc=str(r["updated_at_utc"]),
                site_id=str(r["site_id"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # SecurityRepository implementation (auth, sessions & audit_events)
    # ------------------------------------------------------------------

    @staticmethod
    def _insert_audit_event_in_tx(
        conn: sqlite3.Connection,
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
        """Insert an append-only audit row inside the caller's active SQLite transaction."""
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
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                payload["metadata_json"],
                payload["site_id"],
            ),
        )
        return str(payload["event_id"])

    @staticmethod
    def _map_sqlite_write_error(exc: sqlite3.Error, context: str) -> StoragePersistenceError:
        if isinstance(exc, sqlite3.OperationalError):
            msg = str(exc).lower()
            if any(tok in msg for tok in ("locked", "busy", "temporarily", "timeout", "i/o")):
                return StorageTransientError(f"Transient SQLite error during {context}: {exc}")
            return StoragePersistenceError(f"Operational SQLite error during {context}: {exc}")
        if isinstance(exc, sqlite3.IntegrityError):
            if "unique" in str(exc).lower():
                return DuplicateEntityError(f"Duplicate entity during {context}: {exc}")
            return StorageIntegrityError(f"Integrity error during {context}: {exc}")
        return StoragePersistenceError(f"SQLite persistence error during {context}: {exc}")

    @staticmethod
    def _row_to_user_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "user_id": str(row["user_id"]),
            "username": str(row["username"]),
            "password_hash": str(row["password_hash"]),
            "role": str(row["role"]),
            "is_active": bool(int(row["is_active"])),
            "failed_login_attempts": int(row["failed_login_attempts"]),
            "locked_until_utc": row["locked_until_utc"],
            "must_change_password": bool(int(row["must_change_password"])),
            "created_at_utc": str(row["created_at_utc"]),
            "updated_at_utc": str(row["updated_at_utc"]),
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
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            event_id = self._insert_audit_event_in_tx(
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
            conn.commit()
            return event_id
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "append_audit_event") from exc
        except Exception:
            conn.rollback()
            raise

    def query_audit_events(
        self,
        *,
        action: str | None = None,
        actor_user_id: str | None = None,
        site_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if action is not None:
            clauses.append("action = ?")
            params.append(str(action).strip().upper())
        if actor_user_id is not None:
            clauses.append("actor_user_id = ?")
            params.append(actor_user_id)
        if site_id is not None:
            clauses.append("site_id = ?")
            params.append(str(site_id).strip().lower())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(1000, int(limit))))
        rows = conn.execute(
            f"SELECT * FROM audit_events {where_sql} ORDER BY occurred_at_utc DESC, rowid DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        return [
            {
                "event_id": str(r["event_id"]),
                "occurred_at_utc": str(r["occurred_at_utc"]),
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
                "metadata": json.loads(r["metadata_json"]),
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
        conn = self._require_conn()
        eff_limit = max(1, min(1000, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []
        if after_occurred_at_utc is not None and eff_cursor_id is not None:
            clauses.append("(occurred_at_utc > ? OR (occurred_at_utc = ? AND rowid > ?))")
            params.extend([str(after_occurred_at_utc), str(after_occurred_at_utc), int(eff_cursor_id)])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(eff_limit + 1)
        rows = conn.execute(
            f"SELECT rowid AS _rowid, * FROM audit_events {where_sql} ORDER BY occurred_at_utc ASC, rowid ASC LIMIT ?",
            tuple(params),
        ).fetchall()
        has_more = len(rows) > eff_limit
        page_rows = rows[:eff_limit]
        records = [
            {
                "event_id": str(r["event_id"]),
                "occurred_at_utc": str(r["occurred_at_utc"]),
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
                "metadata": json.loads(r["metadata_json"]),
            }
            for r in page_rows
        ]
        next_cursor = (
            (str(page_rows[-1]["occurred_at_utc"]), int(page_rows[-1]["_rowid"]))
            if has_more and page_rows
            else None
        )
        return records, next_cursor

    def has_active_administrator(self) -> bool:
        conn = self._require_conn()
        row = conn.execute(
            "SELECT 1 FROM users WHERE role = 'administrator' AND is_active = 1 LIMIT 1"
        ).fetchone()
        return row is not None

    def list_users(self) -> list[dict[str, Any]]:
        rows = self._require_conn().execute("SELECT * FROM users ORDER BY username ASC").fetchall()
        return [self._row_to_user_dict(r) for r in rows]

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        row = self._require_conn().execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        return self._row_to_user_dict(row) if row is not None else None

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        row = self._require_conn().execute(
            "SELECT * FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        return self._row_to_user_dict(row) if row is not None else None

    def bootstrap_initial_admin_tx(
        self,
        *,
        user_id: str,
        username: str,
        password_hash: str,
        now_iso: str,
    ) -> dict[str, Any]:
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            existing_admin = conn.execute(
                "SELECT 1 FROM users WHERE role = 'administrator' AND is_active = 1 LIMIT 1"
            ).fetchone()
            if existing_admin is not None:
                raise PermissionError("Bootstrap rejected: an active administrator already exists.")

            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, password_hash, role, is_active,
                    failed_login_attempts, locked_until_utc, must_change_password,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, 'administrator', 1, 0, NULL, 0, ?, ?)
                """,
                (user_id, username, password_hash, now_iso, now_iso),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO user_site_access (user_id, site_id, granted_at_utc, granted_by_user_id)
                VALUES (?, 'default', ?, NULL)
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
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            conn.commit()
            return self._row_to_user_dict(row)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "bootstrap_initial_admin") from exc
        except Exception:
            conn.rollback()
            raise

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
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, password_hash, role, is_active,
                    failed_login_attempts, locked_until_utc, must_change_password,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, 1, 0, NULL, ?, ?, ?)
                """,
                (user_id, username, password_hash, role, 1 if must_change_password else 0, now_iso, now_iso),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO user_site_access (user_id, site_id, granted_at_utc, granted_by_user_id)
                VALUES (?, 'default', ?, ?)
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
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            conn.commit()
            return self._row_to_user_dict(row)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "create_user") from exc
        except Exception:
            conn.rollback()
            raise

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
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            if user_id is not None and attempts is not None:
                conn.execute(
                    """
                    UPDATE users
                    SET failed_login_attempts = ?, locked_until_utc = ?, updated_at_utc = ?
                    WHERE user_id = ?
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
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "record_login_failure") from exc
        except Exception:
            conn.rollback()
            raise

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
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                UPDATE users
                SET failed_login_attempts = 0, locked_until_utc = NULL, updated_at_utc = ?
                WHERE user_id = ?
                """,
                (now_iso, user_id),
            )
            conn.execute(
                """
                INSERT INTO auth_sessions (
                    session_id, token_hash, user_id, issued_at_utc,
                    expires_at_utc, last_seen_utc, revoked_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, NULL)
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
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "create_auth_session") from exc
        except Exception:
            conn.rollback()
            raise

    def get_session_with_user(self, token_hash: str) -> dict[str, Any] | None:
        row = self._require_conn().execute(
            """
            SELECT s.*, u.username, u.role, u.is_active, u.must_change_password
            FROM auth_sessions s
            JOIN users u ON s.user_id = u.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if row is None:
            return None
        return {
            "session_id": str(row["session_id"]),
            "user_id": str(row["user_id"]),
            "issued_at_utc": str(row["issued_at_utc"]),
            "expires_at_utc": str(row["expires_at_utc"]),
            "last_seen_utc": str(row["last_seen_utc"]),
            "revoked_at_utc": row["revoked_at_utc"],
            "username": str(row["username"]),
            "role": str(row["role"]),
            "is_active": bool(int(row["is_active"])),
            "must_change_password": bool(int(row["must_change_password"])),
        }

    def touch_auth_session(self, session_id: str, now_iso: str) -> None:
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "UPDATE auth_sessions SET last_seen_utc = ? WHERE session_id = ?",
                (now_iso, session_id),
            )
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "touch_auth_session") from exc
        except Exception:
            conn.rollback()
            raise

    def revoke_session_tx(self, token_hash: str, now_iso: str) -> None:
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                """
                SELECT s.session_id, s.user_id, u.username, u.role
                FROM auth_sessions s
                JOIN users u ON s.user_id = u.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is not None:
                conn.execute(
                    "UPDATE auth_sessions SET revoked_at_utc = ? WHERE session_id = ? AND revoked_at_utc IS NULL",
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
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "revoke_session") from exc
        except Exception:
            conn.rollback()
            raise

    def disable_user_tx(
        self,
        *,
        user_id: str,
        now_iso: str,
        actor_user_id: str | None,
        actor_username: str | None,
        actor_role: str | None,
    ) -> None:
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            target = conn.execute(
                "SELECT role, is_active FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if target is None:
                raise LookupError("Target user not found.")
            if str(target["role"]) == "administrator" and bool(int(target["is_active"])):
                active_admins = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM users WHERE role = 'administrator' AND is_active = 1"
                ).fetchone()
                if int(active_admins["cnt"]) <= 1:
                    raise PermissionError("Cannot disable the last active administrator.")
            conn.execute(
                "UPDATE users SET is_active = 0, updated_at_utc = ? WHERE user_id = ?",
                (now_iso, user_id),
            )
            conn.execute(
                "UPDATE auth_sessions SET revoked_at_utc = ? WHERE user_id = ? AND revoked_at_utc IS NULL",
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
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "disable_user") from exc
        except Exception:
            conn.rollback()
            raise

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
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            target = conn.execute(
                "SELECT role, is_active FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if target is None:
                raise LookupError("Target user not found.")
            if (
                str(target["role"]) == "administrator"
                and bool(int(target["is_active"]))
                and new_role != "administrator"
            ):
                active_admins = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM users WHERE role = 'administrator' AND is_active = 1"
                ).fetchone()
                if int(active_admins["cnt"]) <= 1:
                    raise PermissionError("Cannot demote the last active administrator.")
            conn.execute(
                "UPDATE users SET role = ?, updated_at_utc = ? WHERE user_id = ?",
                (new_role, now_iso, user_id),
            )
            conn.execute(
                "UPDATE auth_sessions SET revoked_at_utc = ? WHERE user_id = ? AND revoked_at_utc IS NULL",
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
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            conn.commit()
            return self._row_to_user_dict(row)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "set_user_role") from exc
        except Exception:
            conn.rollback()
            raise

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
        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            if reset_lockout:
                conn.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, must_change_password = ?,
                        failed_login_attempts = 0, locked_until_utc = NULL, updated_at_utc = ?
                    WHERE user_id = ?
                    """,
                    (new_password_hash, 1 if must_change_password else 0, now_iso, user_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, must_change_password = ?, updated_at_utc = ?
                    WHERE user_id = ?
                    """,
                    (new_password_hash, 1 if must_change_password else 0, now_iso, user_id),
                )
            conn.execute(
                "UPDATE auth_sessions SET revoked_at_utc = ? WHERE user_id = ? AND revoked_at_utc IS NULL",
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
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "update_user_password") from exc
        except Exception:
            conn.rollback()
            raise

    def list_sites(self) -> list[dict[str, Any]]:
        rows = self._require_conn().execute(
            "SELECT * FROM sites ORDER BY site_id ASC"
        ).fetchall()
        return [
            {
                "site_id": str(r["site_id"]),
                "display_name": str(r["display_name"]),
                "is_active": bool(int(r["is_active"])),
                "created_at_utc": str(r["created_at_utc"]),
            }
            for r in rows
        ]

    def get_site(self, site_id: str) -> dict[str, Any] | None:
        row = self._require_conn().execute(
            "SELECT * FROM sites WHERE site_id = ?",
            (str(site_id).strip().lower(),),
        ).fetchone()
        if row is None:
            return None
        return {
            "site_id": str(row["site_id"]),
            "display_name": str(row["display_name"]),
            "is_active": bool(int(row["is_active"])),
            "created_at_utc": str(row["created_at_utc"]),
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
        conn = self._require_conn()
        norm_site = str(site_id).strip().lower()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO sites (site_id, display_name, is_active, created_at_utc)
                VALUES (?, ?, 1, ?)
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
            row = conn.execute("SELECT * FROM sites WHERE site_id = ?", (norm_site,)).fetchone()
            conn.commit()
            return {
                "site_id": str(row["site_id"]),
                "display_name": str(row["display_name"]),
                "is_active": bool(int(row["is_active"])),
                "created_at_utc": str(row["created_at_utc"]),
            }
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "create_site") from exc
        except Exception:
            conn.rollback()
            raise

    def user_has_site_access(self, user_id: str, site_id: str) -> bool:
        row = self._require_conn().execute(
            """
            SELECT 1 FROM user_site_access a
            JOIN sites s ON a.site_id = s.site_id
            WHERE a.user_id = ? AND a.site_id = ? AND s.is_active = 1
            LIMIT 1
            """,
            (user_id, str(site_id).strip().lower()),
        ).fetchone()
        return row is not None

    def list_user_sites(self, user_id: str) -> list[dict[str, Any]]:
        rows = self._require_conn().execute(
            """
            SELECT s.* FROM sites s
            JOIN user_site_access a ON s.site_id = a.site_id
            WHERE a.user_id = ? AND s.is_active = 1
            ORDER BY s.site_id ASC
            """,
            (user_id,),
        ).fetchall()
        return [
            {
                "site_id": str(r["site_id"]),
                "display_name": str(r["display_name"]),
                "is_active": bool(int(r["is_active"])),
                "created_at_utc": str(r["created_at_utc"]),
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
        conn = self._require_conn()
        norm_site = str(site_id).strip().lower()
        conn.execute("BEGIN IMMEDIATE")
        try:
            u = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if u is None:
                raise LookupError("Target user not found.")
            s = conn.execute("SELECT 1 FROM sites WHERE site_id = ? AND is_active = 1", (norm_site,)).fetchone()
            if s is None:
                raise LookupError(f"Active site '{norm_site}' not found.")
            conn.execute(
                """
                INSERT OR IGNORE INTO user_site_access (user_id, site_id, granted_at_utc, granted_by_user_id)
                VALUES (?, ?, ?, ?)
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
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "grant_user_site_access") from exc
        except Exception:
            conn.rollback()
            raise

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
        conn = self._require_conn()
        norm_site = str(site_id).strip().lower()
        conn.execute("BEGIN IMMEDIATE")
        try:
            u = conn.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if u is None:
                raise LookupError("Target user not found.")
            conn.execute(
                "DELETE FROM user_site_access WHERE user_id = ? AND site_id = ?",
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
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "revoke_user_site_access") from exc
        except Exception:
            conn.rollback()
            raise

    # ------------------------------------------------------------------
    # GovernanceRepository implementation (Stage 3D.4B)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_review_record(row: sqlite3.Row) -> FeedbackReviewRecord:
        return FeedbackReviewRecord(
            review_id=str(row["review_id"]),
            feedback_id=str(row["feedback_id"]),
            site_id=str(row["site_id"]),
            review_status=str(row["review_status"]),
            reviewed_by_user_id=str(row["reviewed_by_user_id"]),
            reviewed_by_username=str(row["reviewed_by_username"]),
            reviewed_role=str(row["reviewed_role"]),
            reviewed_at_utc=str(row["reviewed_at_utc"]),
            supersedes_review_id=row["supersedes_review_id"],
            review_comment=row["review_comment"],
            seq_id=int(row["_rowid"]) if "_rowid" in row.keys() else None,
        )

    def _load_feedback_with_reviews_sqlite(
        self, conn: sqlite3.Connection, feedback_row: sqlite3.Row
    ) -> MaintenanceFeedbackRecord:
        fb_id = str(feedback_row["feedback_id"])
        site_id = str(feedback_row["site_id"])
        rev_rows = conn.execute(
            """
            SELECT rowid AS _rowid, * FROM feedback_reviews
            WHERE site_id = ? AND feedback_id = ?
            ORDER BY rowid DESC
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
            submitted_at_utc=str(feedback_row["submitted_at_utc"]),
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
    ) -> MaintenanceFeedbackRecord:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access
        from src.storage.repository import (
            MaintenanceFeedbackRecord,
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

        conn = self._require_conn()
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        try:
            if norm_client_id is not None:
                existing = conn.execute(
                    """
                    SELECT * FROM maintenance_feedback
                    WHERE site_id = ? AND submitted_by_user_id = ? AND client_submission_id = ?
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
                    rec = self._load_feedback_with_reviews_sqlite(conn, existing)
                    conn.rollback()
                    return rec

            res_row = conn.execute(
                """
                SELECT result_id, site_id, snapshot_hash, asset_type, asset_id
                FROM analysis_results
                WHERE result_id = ?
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
                "SELECT site_id, asset_type, asset_id FROM analysis_snapshots WHERE snapshot_hash = ?",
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
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                "SELECT * FROM maintenance_feedback WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            conn.commit()
            return self._load_feedback_with_reviews_sqlite(conn, inserted)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "submit_maintenance_feedback") from exc
        except Exception:
            conn.rollback()
            raise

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
    ) -> FeedbackReviewRecord:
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

        conn = self._require_conn()
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        try:
            fb_row = conn.execute(
                "SELECT feedback_id, site_id, snapshot_hash, submitted_by_user_id FROM maintenance_feedback WHERE feedback_id = ?",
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
                    "SELECT review_id, site_id, feedback_id FROM feedback_reviews WHERE review_id = ?",
                    (norm_sup,),
                ).fetchone()
                if sup_row is None:
                    raise StorageIntegrityError(f"Target supersedes_review_id '{norm_sup}' does not exist.")
                if str(sup_row["site_id"]) != norm_site or str(sup_row["feedback_id"]) != norm_fb_id:
                    raise StorageIntegrityError(
                        "Cross-site or cross-feedback supersession rejected."
                    )
                already_sup = conn.execute(
                    "SELECT 1 FROM feedback_reviews WHERE supersedes_review_id = ?",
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
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                "SELECT rowid AS _rowid, * FROM feedback_reviews WHERE review_id = ?",
                (review_id,),
            ).fetchone()
            conn.commit()
            return self._row_to_review_record(inserted)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "add_feedback_review") from exc
        except Exception:
            conn.rollback()
            raise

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
    ) -> list[MaintenanceFeedbackRecord]:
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
        conn = self._require_conn()
        eff_limit = max(1, min(1000, int(limit)))
        clauses = ["site_id = ?"]
        params: list[Any] = [norm_site]
        if asset_type is not None:
            clauses.append("asset_type = ?")
            params.append(str(asset_type).strip().lower())
        if asset_id is not None:
            clauses.append("asset_id = ?")
            params.append(str(asset_id).strip())
        if result_id is not None:
            clauses.append("result_id = ?")
            params.append(int(result_id))
        params.append(eff_limit)
        rows = conn.execute(
            f"SELECT * FROM maintenance_feedback WHERE {' AND '.join(clauses)} "
            "ORDER BY submitted_at_utc DESC, rowid DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        return [self._load_feedback_with_reviews_sqlite(conn, r) for r in rows]

    @staticmethod
    def _row_to_dataset_version(row: sqlite3.Row) -> DatasetVersionRecord:
        return DatasetVersionRecord(
            dataset_id=str(row["dataset_id"]),
            site_id=str(row["site_id"]),
            dataset_name=str(row["dataset_name"]),
            version_tag=str(row["version_tag"]),
            asset_type=str(row["asset_type"]),
            asset_id=row["asset_id"],
            window_start_utc=row["window_start_utc"],
            window_end_utc=row["window_end_utc"],
            status=str(row["status"]),
            fingerprint_version=str(row["fingerprint_version"]),
            content_sha256=row["content_sha256"],
            row_count=int(row["row_count"]),
            inclusion_criteria=json.loads(row["inclusion_criteria_json"]),
            metadata=json.loads(row["metadata_json"]),
            created_by_user_id=str(row["created_by_user_id"]),
            created_by_username=str(row["created_by_username"]),
            created_at_utc=str(row["created_at_utc"]),
            frozen_at_utc=row["frozen_at_utc"],
            archived_at_utc=row["archived_at_utc"],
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
    ) -> DatasetVersionRecord:
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access
        from src.storage.repository import normalize_utc_timestamp_iso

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

        inc_json = json.dumps(inclusion_criteria or {}, sort_keys=True, separators=(",", ":"))
        meta_json = json.dumps(metadata or {}, sort_keys=True, separators=(",", ":"))
        dataset_id = str(uuid.uuid4())
        now_iso = datetime.now(timezone.utc).isoformat()

        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO dataset_versions (
                    dataset_id, site_id, dataset_name, version_tag, asset_type, asset_id,
                    window_start_utc, window_end_utc, status, fingerprint_version,
                    content_sha256, row_count, inclusion_criteria_json, metadata_json,
                    created_by_user_id, created_by_username, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'DRAFT', ?, NULL, 0, ?, ?, ?, ?, ?)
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
                    inc_json,
                    meta_json,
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
                "SELECT * FROM dataset_versions WHERE dataset_id = ?", (dataset_id,)
            ).fetchone()
            conn.commit()
            return self._row_to_dataset_version(row)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "create_dataset_version") from exc
        except Exception:
            conn.rollback()
            raise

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

        conn = self._require_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            ds = conn.execute(
                "SELECT * FROM dataset_versions WHERE dataset_id = ?", (norm_ds_id,)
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
                WHERE l.dataset_id = ?
                """,
                (norm_ds_id,),
            ).fetchall()
            seen_dedup = {str(r["scoped_dedup_key"]) for r in existing_dedup_rows}

            added = 0
            for rid in rec_ids:
                tr = conn.execute(
                    "SELECT id, site_id, asset_type, asset_id, scoped_dedup_key FROM telemetry_records WHERE id = ?",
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
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (norm_site, norm_ds_id, ds_atype, str(tr["asset_id"]), rid),
                )
                added += 1

            for sh in snap_list:
                snap = conn.execute(
                    "SELECT site_id, asset_type, asset_id FROM analysis_snapshots WHERE snapshot_hash = ?",
                    (sh,),
                ).fetchone()
                if snap is None:
                    raise StorageIntegrityError(f"Referenced snapshot '{sh}' does not exist.")
                if str(snap["site_id"]) != norm_site or str(snap["asset_type"]) != ds_atype:
                    raise StorageIntegrityError("Snapshot site/asset_type does not match dataset.")
                if ds_aid is not None and str(snap["asset_id"]) != str(ds_aid):
                    raise StorageIntegrityError("Snapshot asset_id does not match dataset.")
                conn.execute(
                    "INSERT INTO dataset_snapshot_links (site_id, dataset_id, snapshot_hash) VALUES (?, ?, ?)",
                    (norm_site, norm_ds_id, sh),
                )

            conn.commit()
            return added
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "add_dataset_telemetry_links") from exc
        except Exception:
            conn.rollback()
            raise

    def freeze_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> DatasetVersionRecord:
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
        conn = self._require_conn()
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        try:
            ds = conn.execute(
                "SELECT * FROM dataset_versions WHERE dataset_id = ?", (norm_ds_id,)
            ).fetchone()
            if ds is None:
                raise StorageIntegrityError(f"Dataset '{norm_ds_id}' does not exist.")
            if str(ds["site_id"]) != norm_site:
                raise StorageIntegrityError(f"Cross-site freeze rejected for dataset '{norm_ds_id}'.")
            if str(ds["status"]) == "FROZEN":
                rec = self._row_to_dataset_version(ds)
                conn.rollback()
                return rec
            if str(ds["status"]) != "DRAFT":
                raise StorageIntegrityError(
                    f"Cannot freeze dataset '{norm_ds_id}' from status '{ds['status']}'."
                )

            tel_rows = conn.execute(
                """
                SELECT tr.* FROM dataset_telemetry_links l
                JOIN telemetry_records tr ON tr.id = l.telemetry_record_id
                WHERE l.site_id = ? AND l.dataset_id = ?
                ORDER BY tr.source_timestamp_utc ASC, tr.id ASC
                """,
                (norm_site, norm_ds_id),
            ).fetchall()
            records = [self._row_to_record(r) for r in tel_rows]
            digest, row_cnt = compute_dataset_fingerprint_df_v1(
                site_id=norm_site,
                asset_type=str(ds["asset_type"]),
                asset_id=ds["asset_id"],
                window_start_utc=ds["window_start_utc"],
                window_end_utc=ds["window_end_utc"],
                inclusion_criteria=json.loads(ds["inclusion_criteria_json"]),
                records=records,
            )
            conn.execute(
                """
                UPDATE dataset_versions
                SET status = 'FROZEN', content_sha256 = ?, row_count = ?, frozen_at_utc = ?
                WHERE dataset_id = ?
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
                "SELECT * FROM dataset_versions WHERE dataset_id = ?", (norm_ds_id,)
            ).fetchone()
            conn.commit()
            return self._row_to_dataset_version(updated)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "freeze_dataset_version") from exc
        except Exception:
            conn.rollback()
            raise

    def archive_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> DatasetVersionRecord:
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
        conn = self._require_conn()
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        try:
            ds = conn.execute(
                "SELECT * FROM dataset_versions WHERE dataset_id = ?", (norm_ds_id,)
            ).fetchone()
            if ds is None:
                raise StorageIntegrityError(f"Dataset '{norm_ds_id}' does not exist.")
            if str(ds["site_id"]) != norm_site:
                raise StorageIntegrityError(f"Cross-site archive rejected for dataset '{norm_ds_id}'.")
            if str(ds["status"]) == "ARCHIVED":
                rec = self._row_to_dataset_version(ds)
                conn.rollback()
                return rec
            conn.execute(
                "UPDATE dataset_versions SET status = 'ARCHIVED', archived_at_utc = ? WHERE dataset_id = ?",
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
                "SELECT * FROM dataset_versions WHERE dataset_id = ?", (norm_ds_id,)
            ).fetchone()
            conn.commit()
            return self._row_to_dataset_version(updated)
        except sqlite3.Error as exc:
            conn.rollback()
            raise self._map_sqlite_write_error(exc, "archive_dataset_version") from exc
        except Exception:
            conn.rollback()
            raise

    def get_dataset_version(
        self,
        *,
        dataset_id: str,
        site_id: str = "default",
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> DatasetVersionRecord | None:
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
        conn = self._require_conn()
        row = conn.execute(
            "SELECT * FROM dataset_versions WHERE site_id = ? AND dataset_id = ?",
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
        conn = self._require_conn()
        eff_limit = max(1, min(10000, int(limit)))
        rows = conn.execute(
            """
            SELECT tr.* FROM dataset_telemetry_links l
            JOIN telemetry_records tr ON tr.id = l.telemetry_record_id
            WHERE l.site_id = ? AND l.dataset_id = ?
            ORDER BY tr.source_timestamp_utc ASC, tr.id ASC
            LIMIT ?
            """,
            (norm_site, str(dataset_id).strip(), eff_limit),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]
