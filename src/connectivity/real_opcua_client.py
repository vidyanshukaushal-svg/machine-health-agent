"""Strictly read-only real OPC UA client wrapper using asyncua.sync (Phase 2G.2).

Creates a fresh synchronous client per connection lifecycle, disables library-level
auto-reconnect, enforces explicit node allowlisting and certificate verification,
and exposes zero write, method-call, or discovery operations.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import threading
from typing import Any, Callable
from urllib.parse import urlparse

from asyncua import ua
from asyncua.crypto.truststore import TrustStore
from asyncua.crypto.validator import CertificateValidator, CertificateValidatorOptions
from asyncua.sync import Client as SyncOPCUAClient
from cryptography import x509

from src.connectivity.config import ConnectionConfig, redact_error_message, validate_connection_config


def _default_sync_opcua_factory(endpoint: str, timeout: float = 5.0) -> Any:
    return SyncOPCUAClient(url=endpoint, timeout=float(timeout))


def build_opcua_certificate_validator(
    ca_cert_path: Path | str,
    *,
    tloop: Any = None,
) -> CertificateValidator:
    """Build and load an asyncua CertificateValidator backed by a CA TrustStore."""
    ca_path = Path(ca_cert_path)
    if ca_path.is_dir():
        store = TrustStore([ca_path], [])
        if tloop is not None and hasattr(tloop, "post"):
            tloop.post(store.load())
        else:
            asyncio.run(store.load())
    elif ca_path.is_file():
        raw = ca_path.read_bytes()
        try:
            cert = x509.load_pem_x509_certificate(raw)
        except ValueError:
            cert = x509.load_der_x509_certificate(raw)
        store = TrustStore([], [])
        store._trust_store = x509.verification.Store([cert])
    else:
        raise ValueError("OPC UA CA certificate path does not exist.")

    options = (
        CertificateValidatorOptions.TIME_RANGE
        | CertificateValidatorOptions.URI
        | CertificateValidatorOptions.TRUSTED
        | CertificateValidatorOptions.PEER_SERVER
    )
    return CertificateValidator(options=options, trust_store=store)


class RealReadOnlyOPCUAClient:
    """Thread-safe, strictly read-only wrapper around asyncua.sync.Client."""

    def __init__(
        self,
        config: ConnectionConfig,
        *,
        sync_client_factory: Callable[..., Any] | None = None,
        private_key_env_var: str | None = None,
    ) -> None:
        ok, errs = validate_connection_config(config)
        if not ok:
            raise ValueError(f"Invalid OPC UA configuration: {'; '.join(errs)}")
        if not config.verify_certificates:
            raise ValueError("OPC UA certificate verification cannot be disabled.")

        self._config = config
        self._client_factory = sync_client_factory or _default_sync_opcua_factory
        self._private_key_env_var = private_key_env_var
        self._allowed_nodes = {m.source_key: m for m in config.asset_mappings}
        self._lock = threading.Lock()
        self._client: Any = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def connect(self, endpoint: str, timeout: float = 5.0) -> None:
        """Create a fresh sync OPC UA client and connect read-only."""
        if not self._config.verify_certificates:
            raise ValueError("Disabling OPC UA certificate verification is prohibited.")

        target = str(endpoint or self._config.endpoint).strip()
        parsed = urlparse(target)
        if (parsed.scheme or "").lower() != "opc.tcp" or not parsed.hostname:
            raise ValueError(f"Invalid OPC UA endpoint: '{target}'.")

        # Always ensure any prior client/thread is closed before starting a new lifecycle
        self.disconnect()

        client = self._client_factory(target, timeout=float(timeout))
        try:
            # Disable library-level auto-reconnect; ReadOnlyOPCUAAdapter owns reconnect limits
            if hasattr(client, "set_auto_reconnect"):
                client.set_auto_reconnect(False)

            username, password = self._config.resolve_credentials_from_env()
            if username is not None and hasattr(client, "set_user"):
                client.set_user(username)
            if password is not None and hasattr(client, "set_password"):
                client.set_password(password)

            # Configure certificate security when explicit cert/CA/server_cert paths are supplied or required;
            # never treat ca_cert_path as a pinned server_certificate and never disable validation.
            key_env = self._private_key_env_var or self._config.client_key_env_var
            server_cert = self._config.server_cert_path
            if self._config.require_secure_transport and not (
                self._config.client_cert_path
                and (self._config.ca_cert_path or server_cert)
                and key_env
            ):
                raise ValueError(
                    "OPC UA secure transport requires client_cert_path, ca_cert_path (or server_cert_path), "
                    "and private key env var."
                )

            if self._config.ca_cert_path:
                ca_file = Path(self._config.ca_cert_path)
                if not ca_file.is_file():
                    raise ValueError("OPC UA CA certificate file does not exist.")
                if hasattr(client, "aio_obj"):
                    client.aio_obj.certificate_validator = build_opcua_certificate_validator(
                        ca_file,
                        tloop=getattr(client, "tloop", None),
                    )

            if self._config.client_cert_path or server_cert:
                key_path = os.environ.get(key_env) if key_env else None
                if not self._config.client_cert_path or not key_path:
                    raise ValueError(
                        "OPC UA certificate security requires client_cert_path and "
                        "private_key_env_var pointing to a valid private key."
                    )
                for p_val, lbl in (
                    (self._config.client_cert_path, "OPC UA client certificate"),
                    (key_path, "OPC UA client private key"),
                ):
                    if not Path(p_val).is_file():
                        raise ValueError(f"{lbl} file does not exist.")
                if server_cert and not Path(server_cert).is_file():
                    raise ValueError("OPC UA pinned server certificate file does not exist.")

                policy = self._config.security_policy or "Basic256Sha256"
                mode = self._config.security_mode or "SignAndEncrypt"
                if server_cert:
                    client.set_security_string(
                        f"{policy},{mode},{self._config.client_cert_path},{key_path},{server_cert}"
                    )
                else:
                    client.set_security_string(
                        f"{policy},{mode},{self._config.client_cert_path},{key_path}"
                    )

            client.connect()
            with self._lock:
                self._client = client
                self._connected = True
        except (TimeoutError, asyncio.TimeoutError) as exc:
            self._safe_close_client(client)
            raise TimeoutError(f"OPC UA connection timed out: {redact_error_message(str(exc))}") from exc
        except ValueError:
            self._safe_close_client(client)
            raise
        except Exception as exc:
            self._safe_close_client(client)
            raise ConnectionError(redact_error_message(str(exc))) from exc

    def read_node(self, node_id: str, timeout: float = 5.0) -> dict[str, Any]:
        """Read a single explicitly allowlisted OPC UA node (Value, SourceTimestamp, StatusCode)."""
        if node_id not in self._allowed_nodes:
            raise KeyError(f"OPC UA node '{node_id}' is not in the explicit allowlist.")

        with self._lock:
            client = self._client
            connected = self._connected

        if not connected or client is None:
            raise ConnectionError("OPC UA session is disconnected.")

        try:
            node = client.get_node(node_id)
            dv = node.read_data_value()
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise TimeoutError(f"OPC UA read timeout on '{node_id}': {redact_error_message(str(exc))}") from exc
        except ConnectionError:
            self.disconnect()
            raise
        except Exception as exc:
            msg = str(exc)
            lower = msg.lower()
            if "badnodeidunknown" in lower or "nodeidunknown" in lower or "does not exist" in lower:
                raise KeyError(f"OPC UA node '{node_id}' not found.") from exc
            if "timeout" in lower:
                raise TimeoutError(f"OPC UA read timeout on '{node_id}'.") from exc
            if "disconnect" in lower or "closed" in lower or "connection" in lower:
                self.disconnect()
                raise ConnectionError(redact_error_message(msg)) from exc
            raise

        raw_val = dv.Value.Value if getattr(dv, "Value", None) is not None else None
        src_ts = getattr(dv, "SourceTimestamp", None)
        src_ts_iso = src_ts.isoformat() if src_ts is not None else None

        sc = getattr(dv, "StatusCode", None)
        if sc is None:
            sc = getattr(dv, "StatusCode_", None)
        if sc is None:
            status_str = "Unknown"
        elif hasattr(sc, "is_good") and sc.is_good():
            status_str = "Good"
        elif hasattr(sc, "is_bad") and sc.is_bad():
            name = getattr(sc, "name", None) or str(sc)
            status_str = name if str(name).startswith("Bad") else f"Bad({name})"
        else:
            name = getattr(sc, "name", None) or str(sc)
            status_str = name if str(name).startswith("Uncertain") else f"Uncertain({name})"

        return {
            "value": raw_val,
            "source_timestamp": src_ts_iso,
            "status_code": status_str,
            "unit": None,
            "sequence_id": None,
        }

    @staticmethod
    def _safe_close_client(client: Any) -> None:
        if client is None:
            return
        try:
            if hasattr(client, "disconnect"):
                client.disconnect()
        except Exception:
            pass

    def disconnect(self) -> None:
        """Disconnect cleanly and shut down the underlying sync client event-loop thread."""
        with self._lock:
            client = self._client
            self._client = None
            self._connected = False
        self._safe_close_client(client)
