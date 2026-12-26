"""Deterministic connection health monitoring separated from telemetry quality (Phase 2F)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.connectivity.config import redact_error_message
from src.connectivity.models import ConnectionState


class ConnectionHealthMonitor:
    """Tracks deterministic connection lifecycle and telemetry arrival health."""

    def __init__(self, max_reconnect_attempts: int = 3) -> None:
        self.max_reconnect_attempts = max(0, int(max_reconnect_attempts))
        self.state: ConnectionState = ConnectionState.DISCONNECTED
        self.last_successful_communication: datetime | None = None
        self.last_telemetry_received_at: datetime | None = None
        self.consecutive_failures: int = 0
        self.reconnection_attempts: int = 0
        self.invalid_messages: int = 0
        self.stale_messages: int = 0
        self.valid_messages: int = 0
        self.last_error: str | None = None
        self.last_error_category: str | None = None

    def mark_connecting(self) -> None:
        self.state = ConnectionState.CONNECTING

    def mark_connected(self, now: datetime | None = None) -> None:
        ts = now or datetime.now(timezone.utc)
        self.state = ConnectionState.CONNECTED
        self.last_successful_communication = ts
        self.consecutive_failures = 0
        self.last_error = None
        self.last_error_category = None

    def mark_disconnected(self) -> None:
        self.state = ConnectionState.DISCONNECTED

    def mark_reconnecting(self) -> bool:
        """Advance reconnection counter if within limit; transition to ERROR if exhausted."""
        if self.reconnection_attempts >= self.max_reconnect_attempts:
            self.state = ConnectionState.ERROR
            self.last_error_category = "reconnect_limit_exceeded"
            self.last_error = (
                f"Reconnection limit reached ({self.reconnection_attempts}/{self.max_reconnect_attempts})."
            )
            return False
        self.reconnection_attempts += 1
        self.state = ConnectionState.RECONNECTING
        return True

    def record_failure(self, category: str, error_message: str) -> None:
        self.consecutive_failures += 1
        self.last_error_category = str(category or "connection_error")
        self.last_error = redact_error_message(error_message)
        if self.state == ConnectionState.CONNECTED:
            self.state = ConnectionState.DEGRADED
        else:
            self.state = ConnectionState.ERROR

    def record_telemetry_outcome(
        self,
        *,
        is_valid: bool,
        is_stale: bool,
        now: datetime | None = None,
    ) -> None:
        ts = now or datetime.now(timezone.utc)
        self.last_successful_communication = ts
        self.last_telemetry_received_at = ts
        if is_stale:
            self.stale_messages += 1
        if is_valid and not is_stale:
            self.valid_messages += 1
            self.consecutive_failures = 0
            if self.state in (ConnectionState.DEGRADED, ConnectionState.CONNECTING, ConnectionState.RECONNECTING):
                self.state = ConnectionState.CONNECTED
        else:
            if not is_valid:
                self.invalid_messages += 1
            if self.state == ConnectionState.CONNECTED:
                self.state = ConnectionState.DEGRADED

    def time_since_last_telemetry_sec(self, now: datetime | None = None) -> float | None:
        if self.last_telemetry_received_at is None:
            return None
        ref = now or datetime.now(timezone.utc)
        return max(0.0, (ref - self.last_telemetry_received_at).total_seconds())

    def snapshot(self, now: datetime | None = None) -> dict[str, Any]:
        """Return health summary separating connection state from telemetry quality."""
        total_msgs = self.valid_messages + self.invalid_messages
        return {
            "state": self.state.value,
            "is_connected": self.state in (ConnectionState.CONNECTED, ConnectionState.DEGRADED),
            "is_receiving_telemetry": self.last_telemetry_received_at is not None,
            "is_telemetry_quality_ok": (
                self.valid_messages > 0 and self.invalid_messages == 0 and self.stale_messages == 0
            ),
            "last_successful_communication": (
                self.last_successful_communication.isoformat()
                if self.last_successful_communication
                else None
            ),
            "time_since_last_telemetry_sec": self.time_since_last_telemetry_sec(now=now),
            "consecutive_failures": self.consecutive_failures,
            "reconnection_attempts": self.reconnection_attempts,
            "valid_messages": self.valid_messages,
            "invalid_messages": self.invalid_messages,
            "stale_messages": self.stale_messages,
            "total_messages": total_msgs,
            "last_error": self.last_error,
            "last_error_category": self.last_error_category,
        }
