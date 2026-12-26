"""Development-only synthetic MQTT telemetry publisher (Phase 2G.1).

Strictly isolated from ReadOnlyMQTTAdapter and PahoReadOnlyMQTTClient.
Restricted to explicitly configured localhost endpoints (127.0.0.1 / localhost / ::1)
for pilot testing only. Never sends equipment commands or connects to production brokers.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Callable
from urllib.parse import urlparse

import paho.mqtt.client as mqtt

from src.connectivity.config import redact_error_message

_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def build_simulated_mqtt_payload(
    *,
    asset_type: str,
    asset_id: str,
    sensor_name: str,
    value: float,
    sequence: int,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Construct a clearly marked simulated telemetry JSON payload for local pilot testing."""
    from src.asset_registry import get_asset_spec

    spec = get_asset_spec(asset_type)
    if sensor_name not in spec.sensor_channels:
        raise ValueError(f"Unknown sensor '{sensor_name}' for asset_type '{spec.asset_type}'.")
    ts = timestamp or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return {
        "asset_type": spec.asset_type,
        "asset_id": str(asset_id),
        "sensor": sensor_name,
        "value": float(value),
        "unit": spec.channel_units[sensor_name],
        "timestamp": ts.isoformat(),
        "quality": "Good",
        "message_id": f"sim-{spec.asset_type}-{asset_id}-{sensor_name}-{sequence}",
        "simulated": True,
        "source_type": "simulated_dev_publisher",
    }


def _default_pub_factory(client_id: str) -> Any:
    return mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
    )


class DevSimulatedMQTTPublisher:
    """Development-only synthetic telemetry publisher restricted to localhost."""

    def __init__(
        self,
        endpoint: str = "mqtt://127.0.0.1:1883",
        *,
        paho_client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        parsed = urlparse(endpoint)
        host = (parsed.hostname or "").lower()
        if host not in _ALLOWED_LOCAL_HOSTS:
            raise ValueError(
                f"DevSimulatedMQTTPublisher is restricted to localhost ({sorted(_ALLOWED_LOCAL_HOSTS)}); "
                f"refused host '{host or 'none'}'."
            )
        self.endpoint = endpoint
        self.host = host
        self.port = parsed.port or 1883
        self._factory = paho_client_factory or _default_pub_factory
        self._client: Any = None
        self._connected = False
        self._sequence = 0
        self.published_count = 0

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self._connected and self._client is not None:
            return
        client = self._factory("dev-sim-publisher")
        try:
            rc = client.connect(self.host, self.port, keepalive=30)
            if rc not in (0, None):
                raise ConnectionError(f"Local broker refused publisher connection (rc={rc}).")
            if hasattr(client, "loop_start"):
                client.loop_start()
            self._client = client
            self._connected = True
        except Exception as exc:
            raise ConnectionError(redact_error_message(str(exc))) from exc

    def publish_simulated_reading(
        self,
        *,
        topic: str,
        asset_type: str,
        asset_id: str,
        sensor_name: str,
        value: float,
    ) -> dict[str, Any]:
        """Publish one clearly marked simulated sensor reading to a localhost test topic."""
        if not self._connected or self._client is None:
            raise ConnectionError("Simulated publisher is not connected.")
        topic_str = str(topic or "").strip()
        if not topic_str or "#" in topic_str or "+" in topic_str:
            raise ValueError("Test topic must be a non-empty, non-wildcard topic.")

        self._sequence += 1
        payload = build_simulated_mqtt_payload(
            asset_type=asset_type,
            asset_id=asset_id,
            sensor_name=sensor_name,
            value=value,
            sequence=self._sequence,
        )
        self._client.publish(topic_str, json.dumps(payload), qos=0)
        self.published_count += 1
        return payload

    def disconnect(self) -> None:
        client = self._client
        self._client = None
        self._connected = False
        if client is not None:
            try:
                if hasattr(client, "loop_stop"):
                    client.loop_stop()
            finally:
                if hasattr(client, "disconnect"):
                    client.disconnect()
