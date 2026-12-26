"""Bounded in-memory telemetry buffer with explicit overflow & duplicate tracking (Phase 2F)."""

from __future__ import annotations

from collections import deque
from typing import Any

from src.connectivity.models import NormalizedTelemetryRecord


class BoundedTelemetryBuffer:
    """Thread-safe-style bounded FIFO buffer for NormalizedTelemetryRecord objects.

    Overflow policies:
    - 'drop_oldest': evicts the oldest buffered record when full and increments dropped_count.
    - 'reject_newest': keeps existing buffered records and rejects incoming record, incrementing dropped_count.
    """

    def __init__(self, max_capacity: int = 500, overflow_policy: str = "drop_oldest") -> None:
        if isinstance(max_capacity, bool) or not isinstance(max_capacity, int) or max_capacity <= 0:
            raise ValueError("max_capacity must be a positive integer.")
        if overflow_policy not in ("drop_oldest", "reject_newest"):
            raise ValueError("overflow_policy must be 'drop_oldest' or 'reject_newest'.")
        self.max_capacity = max_capacity
        self.overflow_policy = overflow_policy
        self._records: deque[NormalizedTelemetryRecord] = deque()
        self._recent_history: deque[NormalizedTelemetryRecord] = deque(maxlen=max_capacity)
        self._seen_message_ids: deque[str] = deque()
        self._seen_message_id_set: set[str] = set()
        self._max_seen_ids = max(max_capacity * 4, 1000)

        self.dropped_count: int = 0
        self.overflow_events: int = 0
        self.duplicate_count: int = 0
        self.total_accepted: int = 0

    def push(self, record: NormalizedTelemetryRecord) -> bool:
        """Insert a record into the bounded buffer; returns False on duplicate or reject_newest overflow."""
        if record.message_id:
            if record.message_id in self._seen_message_id_set:
                self.duplicate_count += 1
                return False
            self._seen_message_ids.append(record.message_id)
            self._seen_message_id_set.add(record.message_id)
            while len(self._seen_message_ids) > self._max_seen_ids:
                evicted_id = self._seen_message_ids.popleft()
                self._seen_message_id_set.discard(evicted_id)

        if len(self._records) >= self.max_capacity:
            self.overflow_events += 1
            self.dropped_count += 1
            if self.overflow_policy == "reject_newest":
                return False
            self._records.popleft()

        self._records.append(record)
        self._recent_history.append(record)
        self.total_accepted += 1
        return True

    def drain(self) -> list[NormalizedTelemetryRecord]:
        """Return all buffered records in arrival order and clear the buffer."""
        items = list(self._records)
        self._records.clear()
        return items

    def peek_all(self) -> list[NormalizedTelemetryRecord]:
        """Return all currently un-drained buffered records in order without removing them."""
        return list(self._records)

    def peek_recent(self, limit: int | None = None) -> list[NormalizedTelemetryRecord]:
        """Return up to `limit` recent records non-destructively (persists across drain())."""
        items = list(self._recent_history)
        if limit is not None and limit >= 0:
            return items[-int(limit):] if limit > 0 else []
        return items

    def clear(self) -> None:
        self._records.clear()
        self._recent_history.clear()

    def get_health_metrics(self) -> dict[str, Any]:
        """Return explicit buffer capacity, occupancy, overflow, and duplicate metrics."""
        return {
            "capacity": self.max_capacity,
            "current_size": len(self._records),
            "utilization_pct": round((len(self._records) / self.max_capacity) * 100.0, 2),
            "overflow_policy": self.overflow_policy,
            "overflow_events": self.overflow_events,
            "dropped_count": self.dropped_count,
            "duplicate_count": self.duplicate_count,
            "total_accepted": self.total_accepted,
        }
