"""Abstract read-only industrial telemetry adapter contract (Phase 2F)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.connectivity.config import ConnectionConfig, validate_connection_config
from src.connectivity.models import ConnectionStatusSnapshot, NormalizedTelemetryRecord


class BaseTelemetryAdapter(ABC):
    """Read-only base contract for industrial protocol telemetry adapters.

    Subclasses MUST NOT implement write, publish-command, setpoint, or method-call
    operations against industrial equipment.
    """

    def __init__(self, config: ConnectionConfig) -> None:
        self._config = config

    @property
    def config(self) -> ConnectionConfig:
        return self._config

    def validate_config(self) -> tuple[bool, list[str]]:
        """Validate this adapter's ConnectionConfig."""
        return validate_connection_config(self._config)

    @abstractmethod
    def connect(self) -> bool:
        """Establish a read-only connection to the configured endpoint."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the connection cleanly."""

    @abstractmethod
    def get_status(self) -> ConnectionStatusSnapshot:
        """Return an immutable ConnectionStatusSnapshot."""

    @abstractmethod
    def read_telemetry(self) -> list[NormalizedTelemetryRecord]:
        """Read available telemetry records in read-only mode."""

    @abstractmethod
    def get_last_error(self) -> str | None:
        """Return the latest redacted error message, if any."""
