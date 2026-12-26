"""Strictly read-only Paho MQTT client wrapper for ReadOnlyMQTTAdapter (Phase 2G.1).

Exposes only connect, subscribe, poll_messages, and disconnect operations.
No publish, command, or control methods exist on this class.
"""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import ssl
import threading
from typing import Any, Callable
from urllib.parse import urlparse

import paho.mqtt.client as mqtt

from src.connectivity.config import ConnectionConfig, redact_error_message, validate_connection_config


def _default_paho_factory(client_id: str) -> Any:
    return mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
    )


class PahoReadOnlyMQTTClient:
    """Thread-safe, strictly read-only wrapper around paho.mqtt.client.Client."""

    def __init__(
        self,
        config: ConnectionConfig,
        *,
        paho_client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        ok, errs = validate_connection_config(config)
        if not ok:
            raise ValueError(f"Invalid MQTT configuration: {'; '.join(errs)}")
        self._config = config
        self._paho_factory = paho_client_factory or _default_paho_factory
        self._lock = threading.Lock()
        self._inbound_queue: deque[tuple[str, bytes]] = deque(maxlen=max(config.buffer_capacity * 2, 1000))
        self._client: Any = None
        self._connected = False
        self._subscription_acked: dict[str, bool] = {}
        self._pending_mids: dict[int, str] = {}
        self._acked_mids: set[int] = set()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def subscription_status(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._subscription_acked)

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        with self._lock:
            self._connected = (reason_code == 0 or str(reason_code) == "Success")

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties=None) -> None:
        with self._lock:
            self._connected = False

    def _on_subscribe(self, client, userdata, mid, reason_code_list, properties=None) -> None:
        with self._lock:
            topic = self._pending_mids.pop(int(mid), None)
            if topic is not None:
                self._subscription_acked[topic] = True
            else:
                self._acked_mids.add(int(mid))

    def _on_message(self, client, userdata, msg) -> None:
        topic = str(getattr(msg, "topic", ""))
        payload = bytes(getattr(msg, "payload", b"") or b"")
        with self._lock:
            self._inbound_queue.append((topic, payload))

    def connect(self, endpoint: str, timeout: float = 5.0) -> None:
        """Establish a read-only MQTT connection to the explicitly configured endpoint."""
        with self._lock:
            if self._connected and self._client is not None:
                return

        parsed = urlparse(endpoint or self._config.endpoint)
        host = parsed.hostname
        if not host:
            raise ValueError("MQTT endpoint must include a valid host.")
        scheme = (parsed.scheme or "mqtt").lower()
        if self._config.require_secure_transport and scheme not in ("mqtts", "ssl"):
            raise ValueError("Plaintext MQTT rejected when require_secure_transport=True.")
        default_port = 8883 if scheme in ("mqtts", "ssl") else 1883
        port = parsed.port or default_port

        client_id = f"ro-{self._config.connection_id}"
        client = self._paho_factory(client_id)
        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_subscribe = self._on_subscribe
        client.on_message = self._on_message

        username, password = self._config.resolve_credentials_from_env()
        if username is not None:
            client.username_pw_set(username, password)

        if scheme in ("mqtts", "ssl"):
            if not self._config.verify_certificates:
                raise ValueError("Disabling TLS certificate verification is prohibited.")
            if self._config.ca_cert_path and not Path(self._config.ca_cert_path).is_file():
                raise ValueError("Configured MQTT CA certificate file does not exist.")
            keyfile: str | None = None
            if self._config.client_key_env_var:
                keyfile = os.environ.get(self._config.client_key_env_var)
            if self._config.client_cert_path:
                if not Path(self._config.client_cert_path).is_file():
                    raise ValueError("Configured MQTT client certificate file does not exist.")
                if not keyfile or not Path(keyfile).is_file():
                    raise ValueError(
                        "MQTT mutual TLS requires a valid client private key via client_key_env_var."
                    )
            client.tls_set(
                ca_certs=self._config.ca_cert_path,
                certfile=self._config.client_cert_path,
                keyfile=keyfile,
                cert_reqs=ssl.CERT_REQUIRED,
                tls_version=ssl.PROTOCOL_TLS_CLIENT,
            )
            if hasattr(client, "tls_insecure_set"):
                client.tls_insecure_set(False)

        try:
            if hasattr(client, "connect_timeout"):
                client.connect_timeout = float(timeout)
            rc = client.connect(host, port, keepalive=60)
            if rc not in (0, None):
                raise ConnectionError(f"MQTT broker refused connection (rc={rc}).")
            if hasattr(client, "loop_start"):
                client.loop_start()
            with self._lock:
                self._client = client
                self._connected = True
        except Exception as exc:
            raise ConnectionError(redact_error_message(str(exc))) from exc

    def subscribe(self, topic: str) -> None:
        """Subscribe only to an explicit non-wildcard telemetry topic."""
        topic_str = str(topic or "").strip()
        if not topic_str or "#" in topic_str or "+" in topic_str:
            raise ValueError(f"Wildcard or empty MQTT topic rejected: '{topic_str}'.")

        with self._lock:
            client = self._client
            if client is None or not self._connected:
                raise ConnectionError("Cannot subscribe while MQTT client is disconnected.")
            self._subscription_acked.setdefault(topic_str, False)

        result = client.subscribe(topic_str, qos=0)
        if isinstance(result, tuple) and len(result) >= 2:
            rc, mid = result[0], result[1]
            if rc != 0:
                raise ConnectionError(f"MQTT subscribe failed for '{topic_str}' (rc={rc}).")
            with self._lock:
                if int(mid) in self._acked_mids:
                    self._acked_mids.discard(int(mid))
                    self._subscription_acked[topic_str] = True
                else:
                    self._pending_mids[int(mid)] = topic_str

    def poll_messages(self, timeout: float = 5.0) -> list[tuple[str, bytes]]:
        """Drain queued inbound messages in arrival order."""
        with self._lock:
            items = list(self._inbound_queue)
            self._inbound_queue.clear()
        return items

    def disconnect(self) -> None:
        """Disconnect cleanly and stop network loop."""
        with self._lock:
            client = self._client
            self._client = None
            self._connected = False
            self._subscription_acked.clear()
            self._pending_mids.clear()
            self._acked_mids.clear()

        if client is not None:
            try:
                if hasattr(client, "loop_stop"):
                    client.loop_stop()
            finally:
                if hasattr(client, "disconnect"):
                    client.disconnect()
