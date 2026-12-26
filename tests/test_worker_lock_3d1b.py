"""Phase 3D.1B: OS-Level Exclusive Worker Process Lock Tests (Real Subprocesses)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.worker_lock import (
    WorkerLockContentionError,
    WorkerLockError,
    WorkerProcessLock,
    read_lock_metadata,
)


def _spawn_lock_holder(db_path: Path, hold_seconds: float, ready_file: Path) -> subprocess.Popen:
    code = (
        "import sys, time\nfrom pathlib import Path\n"
        "from src.connectivity.worker_lock import WorkerProcessLock, WorkerLockContentionError\n"
        f"lock = WorkerProcessLock(Path(r'{db_path}'))\n"
        "try:\n"
        "    lock.acquire()\n"
        "except WorkerLockContentionError:\n"
        "    sys.exit(2)\n"
        f"Path(r'{ready_file}').write_text('READY', encoding='utf-8')\n"
        f"time.sleep({hold_seconds})\n"
        "lock.release()\n"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _wait_for_file(path: Path, timeout_sec: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.05)
    return False


class TestWorkerProcessLock(unittest.TestCase):
    def test_first_process_acquires_second_subprocess_blocked_and_release_allows_next(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hist.db"
            ready_1 = Path(tmp) / "ready1.flag"

            p1 = _spawn_lock_holder(db_path, hold_seconds=3.0, ready_file=ready_1)
            try:
                self.assertTrue(_wait_for_file(ready_1), "Subprocess 1 did not acquire lock in time")

                # Second process (and in-process lock) cannot acquire while p1 holds OS lock
                lock2 = WorkerProcessLock(db_path)
                with self.assertRaises(WorkerLockContentionError):
                    lock2.acquire()
                self.assertFalse(lock2.is_owned)

                # Subprocess 2 also fails with exit code 2
                p2 = _spawn_lock_holder(db_path, hold_seconds=0.5, ready_file=Path(tmp) / "ready2.flag")
                rc2 = p2.wait(timeout=5.0)
                self.assertEqual(rc2, 2)
            finally:
                p1.wait(timeout=5.0)

            # After p1 releases cleanly, another process acquires successfully
            with WorkerProcessLock(db_path) as lock3:
                self.assertTrue(lock3.is_owned)
                meta = read_lock_metadata(lock3.lock_path)
                self.assertIsNotNone(meta)
                self.assertEqual(meta["pid"], os.getpid())
                self.assertEqual(meta["instance_id"], lock3.instance_id)
            self.assertFalse(lock3.is_owned)

    def test_process_crash_releases_os_lock_automatically_and_stale_metadata_cannot_steal(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "crash.db"

            # 1. Subprocess acquires lock and terminates abruptly via os._exit(9) without releasing
            code = (
                "import os\nfrom pathlib import Path\n"
                "from src.connectivity.worker_lock import WorkerProcessLock\n"
                f"lock = WorkerProcessLock(Path(r'{db_path}'))\n"
                "lock.acquire()\n"
                "os._exit(9)\n"
            )
            p_crash = subprocess.Popen([sys.executable, "-c", code], cwd=str(PROJECT_ROOT))
            rc = p_crash.wait(timeout=10.0)
            self.assertEqual(rc, 9)

            # Lockfile still exists on disk with old PID metadata, but OS released the lock!
            lock_path = db_path.with_name(f"{db_path.name}.worker.lock")
            self.assertTrue(lock_path.exists())
            with WorkerProcessLock(db_path) as recovered:
                self.assertTrue(recovered.is_owned)

                # 2. Stale/corrupt/fake metadata cannot allow a second lock to steal ownership
                # Even if an external observer thinks metadata is stale, byte 0 OS lock blocks it
                stealer = WorkerProcessLock(db_path)
                with self.assertRaises(WorkerLockContentionError):
                    stealer.acquire()

    def test_concurrent_subprocess_acquisition_has_exact_single_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "race.db"
            procs = []
            for i in range(4):
                code = (
                    "import sys, time\nfrom pathlib import Path\n"
                    "from src.connectivity.worker_lock import WorkerProcessLock, WorkerLockContentionError\n"
                    f"lock = WorkerProcessLock(Path(r'{db_path}'))\n"
                    "try:\n"
                    "    lock.acquire()\n"
                    "except WorkerLockContentionError:\n"
                    "    sys.exit(2)\n"
                    "time.sleep(1.5)\n"
                    "lock.release()\n"
                    "sys.exit(0)\n"
                )
                procs.append(subprocess.Popen([sys.executable, "-c", code], cwd=str(PROJECT_ROOT)))

            rcs = [p.wait(timeout=10.0) for p in procs]
            self.assertEqual(rcs.count(0), 1, f"Expected exactly 1 winner, got exit codes {rcs}")
            self.assertEqual(rcs.count(2), 3, f"Expected 3 contention exits, got exit codes {rcs}")

    def test_lock_file_io_error_handled_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Point lock_path parent to a file (not a directory) or directory as lock_path
            bad_db = Path(tmp) / "file_as_dir"
            bad_db.write_text("not a dir", encoding="utf-8")
            lock = WorkerProcessLock(bad_db / "sub.db", create_parent_dir=True)
            with self.assertRaises(WorkerLockError):
                lock.acquire()
            self.assertFalse(lock.is_owned)


if __name__ == "__main__":
    unittest.main()
