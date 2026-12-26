"""Headless Industrial Telemetry Ingestion Worker (Phase 3D.1B & 3D.1C).

Runs independently of Streamlit, acquires an authoritative OS-level exclusive lock
for the canonical SQLite database, ingests telemetry from read-only MQTT and OPC UA
adapters through a bounded staging queue with reject_newest backpressure, persists
batches atomically to SQLite, and maintains heartbeat and adapter health state.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Callable, Iterable, Mapping
import uuid

from src.connectivity.base import BaseTelemetryAdapter
from src.connectivity.config import redact_endpoint_secrets, redact_error_message
from src.connectivity.models import NormalizedTelemetryRecord
from src.connectivity.worker_lock import (
    WorkerLockContentionError,
    WorkerLockError,
    WorkerProcessLock,
)
from src.storage.config import check_database_compatibility, resolve_database_config, resolve_db_backend
from src.storage.factory import create_repository
from src.storage.repository import (
    AdapterHealthRecord,
    DuplicateEntityError,
    StorageIntegrityError,
    StoragePersistenceError,
    StorageTransientError,
    TelemetryRepository,
    WorkerStatusRecord,
)


@dataclass(frozen=True)
class IngestionWorkerConfig:
    """Validated operational configuration for HeadlessIngestionWorker."""

    queue_capacity: int = 2000
    high_water_threshold: int = 1600
    low_water_threshold: int = 800
    batch_size: int = 100
    flush_interval_sec: float = 1.0
    polling_interval_sec: float = 1.0
    heartbeat_interval_sec: float = 5.0
    max_transient_retries: int = 3
    retry_delay_sec: float = 0.5
    shutdown_drain_timeout_sec: float = 5.0

    def __post_init__(self) -> None:
        if isinstance(self.queue_capacity, bool) or not isinstance(self.queue_capacity, int) or self.queue_capacity <= 0:
            raise ValueError("queue_capacity must be a positive integer.")
        if (
            isinstance(self.low_water_threshold, bool)
            or not isinstance(self.low_water_threshold, int)
            or self.low_water_threshold < 0
        ):
            raise ValueError("low_water_threshold must be a non-negative integer.")
        if (
            isinstance(self.high_water_threshold, bool)
            or not isinstance(self.high_water_threshold, int)
            or self.high_water_threshold <= self.low_water_threshold
        ):
            raise ValueError("high_water_threshold must be strictly greater than low_water_threshold.")
        if self.high_water_threshold > self.queue_capacity:
            raise ValueError("high_water_threshold cannot exceed queue_capacity.")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if float(self.flush_interval_sec) <= 0:
            raise ValueError("flush_interval_sec must be positive.")
        if float(self.polling_interval_sec) <= 0:
            raise ValueError("polling_interval_sec must be positive.")
        if float(self.heartbeat_interval_sec) <= 0:
            raise ValueError("heartbeat_interval_sec must be positive.")
        if (
            isinstance(self.max_transient_retries, bool)
            or not isinstance(self.max_transient_retries, int)
            or self.max_transient_retries < 0
        ):
            raise ValueError("max_transient_retries must be a non-negative integer.")
        if float(self.retry_delay_sec) <= 0:
            raise ValueError("retry_delay_sec must be positive.")
        if float(self.shutdown_drain_timeout_sec) <= 0:
            raise ValueError("shutdown_drain_timeout_sec must be positive.")


def _is_transient_db_error(exc: Exception) -> bool:
    """Classify transient database lock/busy/timeout errors vs permanent integrity/validation failures."""
    if isinstance(exc, (StorageIntegrityError, DuplicateEntityError, TypeError, ValueError)):
        return False
    return isinstance(exc, StorageTransientError)


class HeadlessIngestionWorker:
    """Dedicated headless ingestion worker with bounded staging, backpressure, and SQLite persistence."""

    def __init__(
        self,
        *,
        worker_name: str = "default",
        explicit_db_path: Path | str | None = None,
        base_dir: Path | None = None,
        environ: Mapping[str, str] | None = None,
        heartbeat_interval_sec: float | None = None,
        shutdown_timeout_sec: float | None = None,
        config: IngestionWorkerConfig | None = None,
        adapters: Iterable[BaseTelemetryAdapter] = (),
        repository_factory: Callable[[Path], TelemetryRepository] | None = None,
        site_id: str = "default",
    ) -> None:
        base_cfg = config or IngestionWorkerConfig()
        if heartbeat_interval_sec is not None or shutdown_timeout_sec is not None:
            base_cfg = IngestionWorkerConfig(
                queue_capacity=base_cfg.queue_capacity,
                high_water_threshold=base_cfg.high_water_threshold,
                low_water_threshold=base_cfg.low_water_threshold,
                batch_size=base_cfg.batch_size,
                flush_interval_sec=base_cfg.flush_interval_sec,
                polling_interval_sec=base_cfg.polling_interval_sec,
                heartbeat_interval_sec=(
                    float(heartbeat_interval_sec)
                    if heartbeat_interval_sec is not None
                    else base_cfg.heartbeat_interval_sec
                ),
                max_transient_retries=base_cfg.max_transient_retries,
                retry_delay_sec=base_cfg.retry_delay_sec,
                shutdown_drain_timeout_sec=(
                    float(shutdown_timeout_sec)
                    if shutdown_timeout_sec is not None
                    else base_cfg.shutdown_drain_timeout_sec
                ),
            )
        self.config = base_cfg
        self.heartbeat_interval_sec = self.config.heartbeat_interval_sec
        self.shutdown_timeout_sec = self.config.shutdown_drain_timeout_sec

        from src.security.models import normalize_site_id

        self.site_id = normalize_site_id(site_id)
        self.worker_name = str(worker_name or "default").strip() or "default"
        self.instance_id = str(uuid.uuid4())
        self.pid = os.getpid()
        self._explicit_db_path = explicit_db_path
        self._base_dir = base_dir
        self._environ = environ
        self._adapters = list(adapters)
        self._custom_repository_factory = repository_factory
        self._repository_factory = repository_factory or (
            lambda p: create_repository(
                explicit_db_path=p,
                environ=self._environ,
                timeout_sec=10.0,
                busy_timeout_ms=10000,
            )
        )

        self._lock: WorkerProcessLock | None = None
        self._repo: TelemetryRepository | None = None
        self._resolved_db_path: Path | None = None
        self._started_at_utc: str | None = None
        self._last_successful_commit_utc: str | None = None
        self._status: str = "STOPPED"
        self._stopping: bool = False
        self._polling_paused: bool = False
        self._permanent_failure: bool = False
        self._last_error_code: str | None = None
        self._last_error_summary: str | None = None
        self.heartbeat_healthy: bool = False

        # Bounded staging queue holding (NormalizedTelemetryRecord, previously_failed_bool)
        self._staging_mu = threading.Lock()
        self._staging_queue: deque[tuple[NormalizedTelemetryRecord, bool]] = deque()
        self._received_count: int = 0
        self._committed_count: int = 0
        self._duplicate_count: int = 0
        self._rejected_count: int = 0
        self._failed_count: int = 0
        self._recovered_count: int = 0

        self._lifecycle_mu = threading.Lock()
        self._stop_event = threading.Event()
        self._work_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._ingestion_thread: threading.Thread | None = None

    @property
    def status(self) -> str:
        return self._status

    @property
    def is_stopping(self) -> bool:
        return self._stopping

    @property
    def polling_paused(self) -> bool:
        return self._polling_paused

    @property
    def resolved_db_path(self) -> Path | None:
        return self._resolved_db_path

    @property
    def lock_owned(self) -> bool:
        return self._lock is not None and self._lock.is_owned

    def get_counters(self) -> dict[str, int]:
        """Return a thread-safe snapshot of all delivery accounting counters."""
        with self._staging_mu:
            return {
                "received_count": self._received_count,
                "staged_count": len(self._staging_queue),
                "committed_count": self._committed_count,
                "duplicate_count": self._duplicate_count,
                "rejected_count": self._rejected_count,
                "failed_count": self._failed_count,
                "recovered_count": self._recovered_count,
            }

    def submit_record(self, record: NormalizedTelemetryRecord) -> bool:
        """Thread-safe, non-blocking admission into bounded staging queue (reject_newest)."""
        with self._staging_mu:
            self._received_count += 1
            if not isinstance(record, NormalizedTelemetryRecord):
                self._rejected_count += 1
                return False
            if len(self._staging_queue) >= self.config.queue_capacity:
                self._rejected_count += 1
                self._evaluate_backpressure_locked()
                return False
            self._staging_queue.append((record, False))
            self._evaluate_backpressure_locked()
            self._work_event.set()
            return True

    def submit_records(self, records: Iterable[NormalizedTelemetryRecord]) -> int:
        """Submit a batch of records through the bounded staging boundary; returns accepted count."""
        accepted = 0
        for rec in records:
            if self.submit_record(rec):
                accepted += 1
        return accepted

    def _evaluate_backpressure_locked(self) -> None:
        q_len = len(self._staging_queue)
        if not self._polling_paused and q_len >= self.config.high_water_threshold:
            self._polling_paused = True
            self._pause_adapters()
            if self._status == "RUNNING":
                self._status = "PAUSED_BACKPRESSURE"
        elif self._polling_paused and not self._permanent_failure and q_len <= self.config.low_water_threshold:
            self._polling_paused = False
            self._resume_adapters()
            if self._status == "PAUSED_BACKPRESSURE":
                self._status = "RUNNING"

    def _pause_adapters(self) -> None:
        for adp in self._adapters:
            if hasattr(adp, "pause_polling"):
                try:
                    adp.pause_polling()
                except Exception as exc:
                    self._last_error_code = type(exc).__name__
                    self._last_error_summary = redact_error_message(str(exc))
                    self._status = "DEGRADED"

    def _resume_adapters(self) -> None:
        for adp in self._adapters:
            if hasattr(adp, "resume_polling"):
                try:
                    adp.resume_polling()
                except Exception as exc:
                    self._last_error_code = type(exc).__name__
                    self._last_error_summary = redact_error_message(str(exc))
                    self._status = "DEGRADED"

    def _build_status_record(self, status: str, *, now_iso: str | None = None) -> WorkerStatusRecord:
        ts = now_iso or datetime.now(timezone.utc).isoformat()
        with self._staging_mu:
            q_size = len(self._staging_queue)
            q_cap = self.config.queue_capacity
            util = round((q_size / q_cap) * 100.0, 2) if q_cap > 0 else 0.0
            rec_cnt = self._received_count
            com_cnt = self._committed_count
            dup_cnt = self._duplicate_count
            rej_cnt = self._rejected_count
            fail_cnt = self._failed_count
            rcov_cnt = self._recovered_count
        return WorkerStatusRecord(
            worker_name=self.worker_name,
            instance_id=self.instance_id,
            pid=self.pid,
            status=status,
            started_at_utc=self._started_at_utc or ts,
            last_heartbeat_utc=ts,
            heartbeat_interval_sec=self.heartbeat_interval_sec,
            last_successful_commit_utc=self._last_successful_commit_utc,
            staging_queue_size=q_size,
            staging_queue_capacity=q_cap,
            queue_utilization_pct=util,
            received_count=rec_cnt,
            staged_count=q_size,
            committed_count=com_cnt,
            duplicate_count=dup_cnt,
            rejected_count=rej_cnt,
            failed_count=fail_cnt,
            recovered_count=rcov_cnt,
            last_error_code=self._last_error_code,
            last_error_summary=self._last_error_summary,
            updated_at_utc=ts,
            site_id=self.site_id,
        )

    def _persist_adapter_health(self, adapter: BaseTelemetryAdapter) -> None:
        if self._repo is None:
            return
        snap = adapter.get_status()
        buf = getattr(adapter, "buffer", None)
        buf_metrics = buf.get_health_metrics() if buf is not None and hasattr(buf, "get_health_metrics") else {}
        state_val = snap.state.value if hasattr(snap.state, "value") else str(snap.state)
        self._repo.upsert_adapter_health(
            AdapterHealthRecord(
                connection_id=snap.connection_id,
                worker_instance_id=self.instance_id,
                protocol=snap.protocol,
                endpoint_redacted=redact_endpoint_secrets(snap.endpoint_id),
                connection_state=state_val,
                reconnect_attempts=int(snap.reconnection_count),
                last_message_utc=snap.last_successful_communication,
                last_failure_reason_redacted=(
                    redact_error_message(snap.last_error) if snap.last_error else None
                ),
                buffer_size=int(buf_metrics.get("current_size", 0)),
                buffer_capacity=int(buf_metrics.get("capacity", 0)),
                dropped_count=int(buf_metrics.get("dropped_count", 0)),
                duplicate_count=int(buf_metrics.get("duplicate_count", 0)),
                site_id=self.site_id,
            )
        )

    def start(
        self,
        *,
        start_heartbeat_thread: bool = True,
        start_ingestion_thread: bool = False,
    ) -> None:
        """Resolve canonical DB, acquire exclusive OS lock, initialize repo, and enter RUNNING."""
        with self._lifecycle_mu:
            if self._status == "RUNNING" and self.lock_owned:
                return
            self._stop_event.clear()
            self._work_event.clear()
            self._stopping = False
            self._polling_paused = False
            self._permanent_failure = False
            self._last_error_code = None
            self._last_error_summary = None

            if self._custom_repository_factory is None:
                backend = resolve_db_backend(environ=self._environ)
                if backend == "postgres":
                    from src.storage.config import UnsupportedBackendError

                    raise UnsupportedBackendError(
                        "PostgreSQL distributed worker locking is deferred to Stage 3D.3C.3."
                    )

            cfg = resolve_database_config(
                explicit_path=self._explicit_db_path,
                base_dir=self._base_dir,
                environ=self._environ,
            )
            check_database_compatibility(cfg.resolved_path, base_dir=self._base_dir)
            self._resolved_db_path = cfg.resolved_path

            lock = WorkerProcessLock(
                cfg.resolved_path,
                instance_id=self.instance_id,
                create_parent_dir=True,
                site_id=self.site_id,
            )
            lock.acquire()
            self._lock = lock

            connected_adapters: list[BaseTelemetryAdapter] = []
            try:
                repo = self._repository_factory(cfg.resolved_path)
                repo.initialize()
                self._repo = repo
                site_row = repo.get_site(self.site_id)
                if site_row is None or not bool(site_row.get("is_active", False)):
                    raise StorageIntegrityError(
                        f"Configured site_id '{self.site_id}' does not exist or is inactive."
                    )

                self._started_at_utc = datetime.now(timezone.utc).isoformat()
                self._status = "STARTING"
                self._repo.upsert_worker_status(self._build_status_record("STARTING", now_iso=self._started_at_utc))

                degraded = False
                for adp in self._adapters:
                    try:
                        ok = adp.connect()
                        if ok:
                            connected_adapters.append(adp)
                        else:
                            degraded = True
                    except Exception as exc:
                        degraded = True
                        self._last_error_code = type(exc).__name__
                        self._last_error_summary = redact_error_message(str(exc))
                    self._persist_adapter_health(adp)

                self._status = "DEGRADED" if degraded else "RUNNING"
                self._repo.upsert_worker_status(self._build_status_record(self._status))
                self.heartbeat_healthy = True

                if start_heartbeat_thread:
                    hb = threading.Thread(
                        target=self._heartbeat_loop,
                        name=f"worker-hb-{self.instance_id[:8]}",
                        daemon=True,
                    )
                    self._heartbeat_thread = hb
                    hb.start()

                if start_ingestion_thread:
                    ing = threading.Thread(
                        target=self._ingestion_loop,
                        name=f"worker-ing-{self.instance_id[:8]}",
                        daemon=True,
                    )
                    self._ingestion_thread = ing
                    ing.start()
            except Exception as exc:
                for adp in connected_adapters:
                    try:
                        adp.disconnect()
                    except Exception:
                        pass
                self._last_error_code = type(exc).__name__
                self._last_error_summary = redact_error_message(str(exc))
                self._status = "FAILED"
                self.heartbeat_healthy = False
                if self._repo is not None:
                    try:
                        self._repo.upsert_worker_status(self._build_status_record("FAILED"))
                    except Exception:
                        pass
                    try:
                        self._repo.close()
                    except Exception:
                        pass
                    self._repo = None
                self._lock.release()
                self._lock = None
                raise

    def poll_adapters_once(self) -> int:
        """Poll connected adapters once unless paused by backpressure; returns newly staged count."""
        if self._stopping or self._polling_paused or self._permanent_failure:
            return 0
        staged_total = 0
        for adp in self._adapters:
            if self._polling_paused or self._stopping:
                break
            try:
                recs = adp.read_telemetry()
                if recs:
                    staged_total += self.submit_records(recs)
            except Exception as exc:
                self._last_error_code = type(exc).__name__
                self._last_error_summary = redact_error_message(str(exc))
                self._status = "DEGRADED"
            try:
                self._persist_adapter_health(adp)
            except Exception:
                pass
        return staged_total

    def flush_batch_once(self) -> dict[str, int]:
        """Persist up to batch_size staged records with bounded transient retry handling."""
        if self._repo is None or self._permanent_failure:
            return {"inserted": 0, "duplicates": 0, "failed": 0}

        with self._staging_mu:
            if not self._staging_queue:
                self._evaluate_backpressure_locked()
                return {"inserted": 0, "duplicates": 0, "failed": 0}
            batch: list[tuple[NormalizedTelemetryRecord, bool]] = []
            for _ in range(min(self.config.batch_size, len(self._staging_queue))):
                batch.append(self._staging_queue.popleft())

        records_only = [rec for rec, _prev_fail in batch]
        prev_failed_in_batch = sum(1 for _rec, prev_fail in batch if prev_fail)

        attempt = 0
        while True:
            try:
                res = self._repo.save_telemetry_records(records_only, site_id=self.site_id)
                inserted = int(res.get("inserted", 0))
                duplicates = int(res.get("duplicates", 0))
                with self._staging_mu:
                    self._committed_count += inserted
                    self._duplicate_count += duplicates
                    if prev_failed_in_batch > 0 and inserted > 0:
                        self._recovered_count += min(prev_failed_in_batch, inserted)
                    self._evaluate_backpressure_locked()
                self._last_successful_commit_utc = datetime.now(timezone.utc).isoformat()
                if self._status == "DEGRADED" and not self._polling_paused:
                    self._status = "RUNNING"
                return {"inserted": inserted, "duplicates": duplicates, "failed": 0}
            except Exception as exc:
                is_transient = _is_transient_db_error(exc)
                if is_transient and attempt < self.config.max_transient_retries and not self._stopping:
                    attempt += 1
                    self._stop_event.wait(timeout=self.config.retry_delay_sec * attempt)
                    continue

                # Re-queue batch at head preserving failed flag (no double counting of failed_count)
                newly_failed = sum(1 for _rec, prev_fail in batch if not prev_fail)
                with self._staging_mu:
                    for rec, _pf in reversed(batch):
                        self._staging_queue.appendleft((rec, True))
                    self._failed_count += newly_failed
                    self._polling_paused = True
                self._pause_adapters()
                self._last_error_code = type(exc).__name__
                self._last_error_summary = redact_error_message(str(exc))
                if not is_transient:
                    self._permanent_failure = True
                    self._status = "FAILED"
                else:
                    self._status = "DEGRADED"
                self.heartbeat_healthy = False
                return {"inserted": 0, "duplicates": 0, "failed": len(batch)}

    def _ingestion_loop(self) -> None:
        last_poll = 0.0
        last_flush = 0.0
        while not self._stop_event.is_set() and not self._permanent_failure:
            now = time.monotonic()
            if (now - last_poll) >= self.config.polling_interval_sec:
                self.poll_adapters_once()
                last_poll = now
            if (now - last_flush) >= self.config.flush_interval_sec or self._work_event.is_set():
                self._work_event.clear()
                self.flush_batch_once()
                last_flush = now
            wait_sec = min(self.config.polling_interval_sec, self.config.flush_interval_sec, 0.25)
            self._stop_event.wait(timeout=wait_sec)

    def pulse_heartbeat(self) -> bool:
        """Persist one heartbeat update; returns False and marks unhealthy on repository failure."""
        if self._stopping or self._repo is None or not self.lock_owned:
            self.heartbeat_healthy = False
            return False
        try:
            self._repo.upsert_worker_status(self._build_status_record(self._status))
            self.heartbeat_healthy = True
            return True
        except Exception as exc:
            self.heartbeat_healthy = False
            self._last_error_code = type(exc).__name__
            self._last_error_summary = redact_error_message(str(exc))
            return False

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.heartbeat_interval_sec):
            if self._stopping:
                break
            self.pulse_heartbeat()

    def request_stop(self) -> None:
        """Signal-safe shutdown request (performs no repository or blocking I/O)."""
        self._stopping = True
        self._stop_event.set()
        self._work_event.set()

    def stop(self, *, failed: bool = False, error: Exception | None = None) -> None:
        """Stop producers, drain bounded queue within timeout, close repo, and release OS lock."""
        with self._lifecycle_mu:
            self._stopping = True
            self._stop_event.set()
            self._work_event.set()

            ing = self._ingestion_thread
            self._ingestion_thread = None
            if ing is not None and ing.is_alive() and ing is not threading.current_thread():
                ing.join(timeout=self.shutdown_timeout_sec)

            # 1. Stop producers before draining remaining staged records
            for adp in self._adapters:
                try:
                    adp.disconnect()
                except Exception as exc:
                    self._last_error_summary = redact_error_message(str(exc))
                try:
                    self._persist_adapter_health(adp)
                except Exception:
                    pass

            # 2. Drain bounded staging queue up to shutdown_drain_timeout_sec
            if self._repo is not None and not self._permanent_failure and not failed:
                deadline = time.monotonic() + self.config.shutdown_drain_timeout_sec
                while time.monotonic() < deadline:
                    with self._staging_mu:
                        empty = len(self._staging_queue) == 0
                    if empty:
                        break
                    res = self.flush_batch_once()
                    if res["failed"] > 0:
                        break
                with self._staging_mu:
                    unresolved = len(self._staging_queue)
                if unresolved > 0 and self._last_error_code is None:
                    self._last_error_code = "DRAIN_TIMEOUT"
                    self._last_error_summary = (
                        f"{unresolved} staged record(s) remained uncommitted at shutdown timeout."
                    )

            # 3. Stop heartbeat thread cleanly
            hb = self._heartbeat_thread
            self._heartbeat_thread = None
            if hb is not None and hb.is_alive() and hb is not threading.current_thread():
                hb.join(timeout=self.shutdown_timeout_sec)

            if error is not None:
                self._last_error_code = type(error).__name__
                self._last_error_summary = redact_error_message(str(error))

            final_state = "FAILED" if (failed or self._permanent_failure) else "STOPPED"
            self._status = final_state
            self.heartbeat_healthy = False

            if self._repo is not None:
                try:
                    self._repo.upsert_worker_status(self._build_status_record(final_state))
                except Exception:
                    pass
                try:
                    self._repo.close()
                except Exception:
                    pass
                self._repo = None

            if self._lock is not None:
                self._lock.release()
                self._lock = None

    def run_until_stopped(self, *, max_seconds: float | None = None) -> int:
        """Start worker, install signal handlers, run ingestion until stop or max_seconds."""
        def _handle_signal(_signum, _frame) -> None:
            self.request_stop()

        prev_handlers: dict[int, object] = {}
        if threading.current_thread() is threading.main_thread():
            for sig_name in ("SIGINT", "SIGTERM"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _handle_signal)

        try:
            self.start(start_heartbeat_thread=True, start_ingestion_thread=True)
            self._stop_event.wait(timeout=max_seconds)
            self.stop()
            return 0
        except WorkerLockContentionError:
            return 1
        except Exception as exc:
            self.stop(failed=True, error=exc)
            return 1
        finally:
            if threading.current_thread() is threading.main_thread():
                for sig, handler in prev_handlers.items():
                    try:
                        signal.signal(sig, handler)
                    except Exception:
                        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Headless Industrial Telemetry Ingestion Worker.")
    parser.add_argument("--db-path", default=None, help="Optional explicit SQLite DB path override.")
    parser.add_argument("--worker-name", default="default", help="Logical worker name.")
    parser.add_argument("--heartbeat-sec", type=float, default=5.0, help="Heartbeat interval in seconds.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional bounded runtime in seconds.")
    args = parser.parse_args(argv)

    worker = HeadlessIngestionWorker(
        worker_name=args.worker_name,
        explicit_db_path=args.db_path,
        heartbeat_interval_sec=args.heartbeat_sec,
    )
    return worker.run_until_stopped(max_seconds=args.max_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
