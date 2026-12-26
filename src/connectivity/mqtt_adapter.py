"""Read-only MQTT telemetry adapter using dependency injection (Phase 2F)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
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
    ConnectionState,
    ConnectionStatusSnapshot,
    NormalizedTelemetryRecord,
)
from src.connectivity.normalizer import normalize_protocol_reading


class ReadOnlyMQTTAdapter(BaseTelemetryAdapter):
    """Read-only MQTT adapter subscribing strictly to explicitly configured topics.

    No publish, command, or control methods are implemented.
    """

    def __init__(
        self,
        config: ConnectionConfig,
        *,
        client: Any = None,
        client_factory: Callable[[ConnectionConfig], Any] | None = None,
    ) -> None:
        super().__init__(config)
        if str(config.protocol).strip().lower() != ConnectionProtocol.MQTT.value:
            raise ValueError("ReadOnlyMQTTAdapter requires protocol='mqtt'.")
        self._injected_client = client
        self._client_factory = client_factory
        self._client: Any = None
        self.health = ConnectionHealthMonitor(max_reconnect_attempts=config.max_reconnect_attempts)
        self.buffer = BoundedTelemetryBuffer(
            max_capacity=config.buffer_capacity,
            overflow_policy=config.buffer_overflow_policy,
        )
        self._topic_map: dict[str, AssetSensorMapping] = {
            m.source_key: m for m in config.asset_mappings
        }

    def connect(self) -> bool:
        """Validate config, establish read-only broker session, and subscribe to mapped topics."""
        ok, errs = self.validate_config()
        if not ok:
            self.health.record_failure("invalid_config", "; ".join(errs))
            return False

        self.health.mark_connecting()
        try:
            client = self._injected_client
            if client is None and self._client_factory is not None:
                client = self._client_factory(self._config)
            if client is None:
                self.health.record_failure(
                    "client_unavailable",
                    "No MQTT client or client_factory configured.",
                )
                return False

            if hasattr(client, "connect"):
                client.connect(self._config.endpoint, timeout=self._config.connect_timeout_sec)
            if hasattr(client, "subscribe"):
                for topic in self._topic_map:
                    client.subscribe(topic)

            self._client = client
            self.health.mark_connected()
            return True
        except Exception as exc:
            self.health.record_failure("connection_failed", str(exc))
            return False

    def reconnect(self) -> bool:
        """Attempt bounded reconnection honoring max_reconnect_attempts."""
        if not self.health.mark_reconnecting():
            return False
        return self.connect()

    def disconnect(self) -> None:
        """Disconnect cleanly from the MQTT client."""
        try:
            if self._client is not None and hasattr(self._client, "disconnect"):
                self._client.disconnect()
        except Exception as exc:
            self.health.record_failure("disconnect_error", str(exc))
        finally:
            self._client = None
            self.health.mark_disconnected()

    def handle_disconnection(self, reason: str = "Broker disconnected unexpectedly.") -> None:
        """Record unexpected broker disconnection."""
        self._client = None
        self.health.record_failure("broker_disconnected", reason)

    def ingest_raw_message(
        self,
        topic: str,
        payload: bytes | str | dict[str, Any],
        *,
        received_at: datetime | None = None,
    ) -> NormalizedTelemetryRecord | None:
        """Parse, validate, and buffer one incoming MQTT message without publishing anything."""
        recv_dt = received_at or datetime.now(timezone.utc)
        mapping = self._topic_map.get(str(topic))
        if mapping is None:
            self.health.record_telemetry_outcome(is_valid=False, is_stale=False, now=recv_dt)
            self.health.record_failure("unmapped_topic", f"Ignored unmapped MQTT topic '{topic}'.")
            return None

        if isinstance(payload, dict):
            data = payload
        else:
            try:
                text = payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else str(payload)
                data = json.loads(text)
            except Exception as exc:
                self.health.record_telemetry_outcome(is_valid=False, is_stale=False, now=recv_dt)
                self.health.record_failure("malformed_json", f"Invalid JSON on '{topic}': {exc}")
                return None

        if not isinstance(data, dict):
            self.health.record_telemetry_outcome(is_valid=False, is_stale=False, now=recv_dt)
            self.health.record_failure("invalid_payload", f"MQTT payload on '{topic}' must be a JSON object.")
            return None

        raw_value = data.get("value")
        source_ts = data.get("timestamp")
        raw_unit = data.get("unit")
        msg_id = str(data.get("message_id")).strip() if data.get("message_id") is not None else None
        source_quality = str(data.get("quality", "Good"))

        record = normalize_protocol_reading(
            mapping=mapping,
            raw_value=raw_value,
            source_timestamp=source_ts,
            source_protocol=ConnectionProtocol.MQTT.value,
            source_endpoint_id=self._config.safe_endpoint_id(),
            source_quality=source_quality,
            raw_unit=raw_unit,
            message_id=msg_id,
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
        return record

    def read_telemetry(self) -> list[NormalizedTelemetryRecord]:
        """Poll any queued messages from the injected MQTT client and drain buffered records."""
        if self._client is not None and hasattr(self._client, "poll_messages"):
            try:
                incoming = self._client.poll_messages(timeout=self._config.read_timeout_sec)
                for msg in incoming or []:
                    if isinstance(msg, tuple) and len(msg) >= 2:
                        self.ingest_raw_message(msg[0], msg[1])
                    elif isinstance(msg, dict):
                        self.ingest_raw_message(msg.get("topic", ""), msg.get("payload", b""))
            except TimeoutError as exc:
                self.health.record_failure("read_timeout", str(exc))
            except ConnectionError as exc:
                self.handle_disconnection(str(exc))
            except Exception as exc:
                self.health.record_failure("read_error", str(exc))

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
