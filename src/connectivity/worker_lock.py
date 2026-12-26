"""OS-level exclusive process locking for the headless ingestion worker (Phase 3D.1B).

Uses non-blocking exclusive OS locks (msvcrt.locking on Windows, fcntl.flock on POSIX)
on byte 0 of `<canonical_db_path>.worker.lock` with a persistent open file handle.
Diagnostic metadata is stored at offset >= 1 and is never used for lock ownership.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any
import uuid

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class WorkerLockError(RuntimeError):
    """Base error for worker OS lock failures."""


class WorkerLockContentionError(WorkerLockError):
    """Raised when another active process already holds the exclusive worker OS lock."""


def read_lock_metadata(lock_path: Path | str) -> dict[str, Any] | None:
    """Read diagnostic metadata from offset >= 1 of a lock file (advisory only)."""
    p = Path(lock_path)
    if not p.exists():
        return None
    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    fd: int | None = None
    try:
        fd = os.open(str(p), open_flags)
        if os.fstat(fd).st_size <= 1:
            return None
        os.lseek(fd, 1, os.SEEK_SET)
        raw = os.read(fd, 8192)
    except OSError:
        return None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    text = raw.decode("utf-8", errors="replace").strip("\x00 \r\n\t")
    if not text:
        return None
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


class WorkerProcessLock:
    """Cross-platform OS-level exclusive process lock bound to a canonical database path."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        instance_id: str | None = None,
        create_parent_dir: bool = False,
        site_id: str = "default",
    ) -> None:
        from src.security.models import normalize_site_id

        self.db_path = Path(db_path)
        norm_site = normalize_site_id(site_id)
        if norm_site == "default":
            self.lock_path = self.db_path.with_name(f"{self.db_path.name}.worker.lock")
        else:
            self.lock_path = self.db_path.with_name(f"{self.db_path.name}.{norm_site}.worker.lock")
        self.site_id = norm_site
        self.instance_id = instance_id or str(uuid.uuid4())
        self._create_parent_dir = bool(create_parent_dir)
        self._fd: int | None = None
        self._owned: bool = False
        self._mu = threading.Lock()

    @property
    def is_owned(self) -> bool:
        with self._mu:
            return self._owned and self._fd is not None

    def acquire(self) -> None:
        """Acquire the non-blocking exclusive OS lock on byte 0 and keep handle open."""
        with self._mu:
            if self._owned and self._fd is not None:
                return

            if self._create_parent_dir:
                try:
                    self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise WorkerLockError(
                        f"Failed to prepare lock directory '{self.lock_path.parent}': {exc}"
                    ) from exc

            open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0)
            fd: int | None = None
            try:
                fd = os.open(str(self.lock_path), open_flags, 0o600)
                if os.fstat(fd).st_size == 0:
                    os.lseek(fd, 0, os.SEEK_SET)
                    os.write(fd, b"\x00")

                self._lock_byte_zero(fd)
            except WorkerLockContentionError:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                raise
            except OSError as exc:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                raise WorkerLockError(
                    f"I/O error acquiring worker lock '{self.lock_path}': {exc}"
                ) from exc

            # Write diagnostic metadata strictly at offset >= 1 while holding byte 0 lock.
            try:
                meta = {
                    "pid": os.getpid(),
                    "instance_id": self.instance_id,
                    "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                meta_bytes = (json.dumps(meta, separators=(",", ":")) + "\n").encode("utf-8")
                os.lseek(fd, 1, os.SEEK_SET)
                os.write(fd, meta_bytes)
                os.ftruncate(fd, 1 + len(meta_bytes))
            except OSError:
                # Metadata is strictly diagnostic; failure to write it does not revoke byte-0 lock.
                pass

            self._fd = fd
            self._owned = True

    def release(self) -> None:
        """Release the OS lock and close the persistent file handle (idempotent)."""
        with self._mu:
            fd = self._fd
            was_owned = self._owned
            self._fd = None
            self._owned = False
            if fd is None:
                return
            try:
                if was_owned:
                    self._unlock_byte_zero(fd)
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass

    @staticmethod
    def _lock_byte_zero(fd: int) -> None:
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise WorkerLockContentionError(
                    "Exclusive worker lock is already held by another process."
                ) from exc
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise WorkerLockContentionError(
                    "Exclusive worker lock is already held by another process."
                ) from exc
            except OSError as exc:
                if exc.errno in (11, 13, 35):  # EAGAIN / EACCES / EWOULDBLOCK
                    raise WorkerLockContentionError(
                        "Exclusive worker lock is already held by another process."
                    ) from exc
                raise

    @staticmethod
    def _unlock_byte_zero(fd: int) -> None:
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        else:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass

    def __enter__(self) -> WorkerProcessLock:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
