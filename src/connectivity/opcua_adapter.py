"""Read-only OPC UA telemetry adapter using dependency injection (Phase 2F)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from src.connectivity.base import BaseTelemetryAdapter
from src.connectivity.buffer import BoundedTelemetryBuffer
from src.connectivity.config import (
    ConnectionConfig,
    redact_error_message,
    resolve_adapter_provenance,
)
from src.connectivity.health import ConnectionHealthMonitor
from src.connectivity.models import (
    AssetSensorMapping,
    ConnectionProtocol,
    ConnectionStatusSnapshot,
    NormalizedTelemetryRecord,
)
from src.connectivity.normalizer import normalize_protocol_reading


class ReadOnlyOPCUAAdapter(BaseTelemetryAdapter):
    """Read-only OPC UA adapter reading strictly configured node IDs.

    No node writes, method calls, PLC control, or network scanning are implemented.
    Certificate verification is strictly enforced.
    """

    def __init__(
        self,
        config: ConnectionConfig,
        *,
        client: Any = None,
        client_factory: Callable[[ConnectionConfig], Any] | None = None,
    ) -> None:
        super().__init__(config)
        if str(config.protocol).strip().lower() != ConnectionProtocol.OPCUA.value:
            raise ValueError("ReadOnlyOPCUAAdapter requires protocol='opcua'.")
        self._injected_client = client
        self._client_factory = client_factory
        self._client: Any = None
        self.health = ConnectionHealthMonitor(max_reconnect_attempts=config.max_reconnect_attempts)
        self.buffer = BoundedTelemetryBuffer(
            max_capacity=config.buffer_capacity,
            overflow_policy=config.buffer_overflow_policy,
        )
        self._node_map: dict[str, AssetSensorMapping] = {
            m.source_key: m for m in config.asset_mappings
        }

    def connect(self) -> bool:
        """Validate config & certificate posture, then connect read-only to OPC UA server."""
        ok, errs = self.validate_config()
        if not ok:
            self.health.record_failure("invalid_config", "; ".join(errs))
            return False

        if not self._config.verify_certificates:
            self.health.record_failure(
                "security_policy_violation",
                "OPC UA certificate verification cannot be disabled.",
            )
            return False

        self.health.mark_connecting()
        try:
            client = self._injected_client
            if client is None and self._client_factory is not None:
                client = self._client_factory(self._config)
            if client is None:
                self.health.record_failure(
                    "client_unavailable",
                    "No OPC UA client or client_factory configured.",
                )
                return False

            if hasattr(client, "connect"):
                client.connect(self._config.endpoint, timeout=self._config.connect_timeout_sec)

            self._client = client
            self.health.mark_connected()
            return True
        except TimeoutError as exc:
            self.health.record_failure("connect_timeout", str(exc))
            return False
        except Exception as exc:
            self.health.record_failure("connection_failed", str(exc))
            return False

    def reconnect(self) -> bool:
        """Attempt bounded reconnection honoring max_reconnect_attempts."""
        if not self.health.mark_reconnecting():
            return False
        return self.connect()

    def disconnect(self) -> None:
        """Disconnect cleanly from the OPC UA session."""
        try:
            if self._client is not None and hasattr(self._client, "disconnect"):
                self._client.disconnect()
        except Exception as exc:
            self.health.record_failure("disconnect_error", str(exc))
        finally:
            self._client = None
            self.health.mark_disconnected()

    def read_telemetry(self, *, received_at: datetime | None = None) -> list[NormalizedTelemetryRecord]:
        """Read only explicitly configured OPC UA node IDs and normalize each result."""
        recv_dt = received_at or datetime.now(timezone.utc)
        if self._client is None:
            self.health.record_failure("session_disconnected", "OPC UA session is not connected.")
            return []

        for node_id, mapping in self._node_map.items():
            try:
                node_payload = self._client.read_node(node_id, timeout=self._config.read_timeout_sec)
            except TimeoutError as exc:
                self.health.record_failure("read_timeout", f"Timeout reading '{node_id}': {exc}")
                continue
            except KeyError:
                self.health.record_telemetry_outcome(is_valid=False, is_stale=False, now=recv_dt)
                self.health.record_failure("missing_node", f"Configured OPC UA node '{node_id}' not found.")
                continue
            except ConnectionError as exc:
                self._client = None
                self.health.record_failure("session_disconnected", str(exc))
                break
            except Exception as exc:
                self.health.record_failure("read_error", f"Error reading '{node_id}': {exc}")
                continue

            if not isinstance(node_payload, dict):
                self.health.record_telemetry_outcome(is_valid=False, is_stale=False, now=recv_dt)
                self.health.record_failure("missing_node", f"Empty or invalid node response for '{node_id}'.")
                continue

            record = normalize_protocol_reading(
                mapping=mapping,
                raw_value=node_payload.get("value"),
                source_timestamp=node_payload.get("source_timestamp"),
                source_protocol=ConnectionProtocol.OPCUA.value,
                source_endpoint_id=self._config.safe_endpoint_id(),
                source_quality=str(node_payload.get("status_code", "Unknown")),
                raw_unit=node_payload.get("unit"),
                message_id=node_payload.get("sequence_id"),
                received_at=recv_dt,
                stale_threshold_sec=self._config.stale_threshold_sec,
                source_provenance=resolve_adapter_provenance(self._config),
                unit_verified=bool(mapping.unit_verified),
                connection_id=self._config.connection_id,
            )
            self.health.record_telemetry_outcome(
                is_valid=record.is_valid,
                is_stale=record.is_stale,
                now=recv_dt,
            )
            self.buffer.push(record)

        return self.buffer.drain()

    def get_status(self) -> ConnectionStatusSnapshot:
        return ConnectionStatusSnapshot(
            connection_id=self._config.connection_id,
            protocol=self._config.protocol,
            endpoint_id=self._config.safe_endpoint_id(),
            state=self.health.state,
            last_successful_communication=(
                self.health.last_successful_communication.isoformat()
                if self.health.last_successful_communication
                else None
            ),
            last_error=self.health.last_error,
            reconnection_count=self.health.reconnection_attempts,
            asset_mappings=self._config.asset_mappings,
        )

    def get_last_error(self) -> str | None:
        return redact_error_message(self.health.last_error) if self.health.last_error else None
