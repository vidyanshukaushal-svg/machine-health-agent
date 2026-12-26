"""Configuration models, strict validation, and credential redaction (Phase 2F)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from typing import Any
from urllib.parse import urlparse

from src.connectivity.models import (
    AssetSensorMapping,
    ConnectionProtocol,
    TelemetryProvenance,
    classify_provenance_simulation,
)

_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+@)")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|token|secret|api_key|apikey|private_key)\s*[:=]\s*([^\s,;]+)"
)
_SUPPORTED_SCHEMES = {
    ConnectionProtocol.MQTT.value: {"mqtt", "mqtts", "tcp", "ssl"},
    ConnectionProtocol.OPCUA.value: {"opc.tcp"},
}


def redact_endpoint_secrets(text: str | None) -> str:
    """Strip inline credentials, tokens, and secret query/KV values from endpoint strings."""
    if not text:
        return ""
    cleaned = _USERINFO_RE.sub(r"\1***:***@", str(text))
    cleaned = _SECRET_KV_RE.sub(r"\1=***", cleaned)
    return cleaned


def redact_error_message(message: str | None) -> str:
    """Redact potential secrets from error strings before logging or UI rendering."""
    if not message:
        return ""
    return redact_endpoint_secrets(str(message))


@dataclass(frozen=True)
class ConnectionConfig:
    """Immutable, read-only connection configuration for MQTT or OPC UA."""

    connection_id: str
    protocol: str
    endpoint: str
    connect_timeout_sec: float = 5.0
    read_timeout_sec: float = 5.0
    max_reconnect_attempts: int = 3
    polling_interval_sec: float = 5.0
    stale_threshold_sec: float = 300.0
    asset_mappings: tuple[AssetSensorMapping, ...] = field(default_factory=tuple)
    tls_enabled: bool = True
    verify_certificates: bool = True
    client_cert_path: str | None = None
    ca_cert_path: str | None = None
    username_env_var: str | None = None
    password_env_var: str | None = None
    simulation_mode: bool = False
    external_source_verified: bool = False
    source_provenance: str | None = None
    buffer_capacity: int = 500
    buffer_overflow_policy: str = "drop_oldest"
    client_key_env_var: str | None = None
    server_cert_path: str | None = None
    security_policy: str | None = None
    security_mode: str | None = None
    require_secure_transport: bool = False

    def safe_endpoint_id(self) -> str:
        """Return endpoint identifier with any userinfo or secrets redacted."""
        return redact_endpoint_secrets(self.endpoint)

    def resolve_credentials_from_env(self) -> tuple[str | None, str | None]:
        """Resolve optional credentials solely from environment variables (never hardcoded)."""
        user = os.environ.get(self.username_env_var) if self.username_env_var else None
        pwd = os.environ.get(self.password_env_var) if self.password_env_var else None
        return user, pwd


def resolve_adapter_provenance(config: ConnectionConfig) -> TelemetryProvenance:
    """Determine explicit TelemetryProvenance from trustworthy adapter config; never guess external."""
    if not isinstance(config, ConnectionConfig):
        return TelemetryProvenance.UNKNOWN

    proto = str(config.protocol or "").strip().lower()
    if config.source_provenance is not None:
        try:
            prov, is_sim = classify_provenance_simulation(config.source_provenance)
        except ValueError:
            return TelemetryProvenance.UNKNOWN
        if prov == TelemetryProvenance.UNKNOWN:
            return TelemetryProvenance.UNKNOWN
        if is_sim is not bool(config.simulation_mode):
            return TelemetryProvenance.UNKNOWN
        if proto == ConnectionProtocol.MQTT.value and prov in (
            TelemetryProvenance.SIMULATED_MQTT,
            TelemetryProvenance.EXTERNAL_MQTT,
        ):
            if prov == TelemetryProvenance.EXTERNAL_MQTT and not config.external_source_verified:
                return TelemetryProvenance.UNKNOWN
            return prov
        if proto == ConnectionProtocol.OPCUA.value and prov in (
            TelemetryProvenance.SIMULATED_OPCUA,
            TelemetryProvenance.EXTERNAL_OPCUA,
        ):
            if prov == TelemetryProvenance.EXTERNAL_OPCUA and not config.external_source_verified:
                return TelemetryProvenance.UNKNOWN
            return prov
        return TelemetryProvenance.UNKNOWN

    if config.simulation_mode is True:
        if proto == ConnectionProtocol.MQTT.value:
            return TelemetryProvenance.SIMULATED_MQTT
        if proto == ConnectionProtocol.OPCUA.value:
            return TelemetryProvenance.SIMULATED_OPCUA
        return TelemetryProvenance.UNKNOWN

    if config.simulation_mode is False and config.external_source_verified is True:
        if proto == ConnectionProtocol.MQTT.value:
            return TelemetryProvenance.EXTERNAL_MQTT
        if proto == ConnectionProtocol.OPCUA.value:
            return TelemetryProvenance.EXTERNAL_OPCUA

    return TelemetryProvenance.UNKNOWN


def validate_connection_config(config: ConnectionConfig) -> tuple[bool, list[str]]:
    """Validate connection configuration, security posture, and asset mappings."""
    errors: list[str] = []
    if not isinstance(config, ConnectionConfig):
        return False, ["Configuration must be a ConnectionConfig instance."]

    if not isinstance(config.connection_id, str) or not config.connection_id.strip():
        errors.append("connection_id must be a non-empty string.")

    proto = str(config.protocol or "").strip().lower()
    if proto not in _SUPPORTED_SCHEMES:
        errors.append(
            f"Unsupported protocol '{config.protocol}'. Expected one of: {sorted(_SUPPORTED_SCHEMES)}."
        )

    endpoint = str(config.endpoint or "").strip()
    if not endpoint:
        errors.append("endpoint must be a non-empty URI.")
    else:
        if _USERINFO_RE.search(endpoint) or _SECRET_KV_RE.search(endpoint):
            errors.append(
                "Inline credentials or secrets are forbidden in endpoint strings; use environment variables."
            )
        parsed = urlparse(endpoint)
        scheme = (parsed.scheme or "").lower()
        if proto in _SUPPORTED_SCHEMES and scheme not in _SUPPORTED_SCHEMES[proto]:
            errors.append(
                f"Invalid endpoint scheme '{scheme or 'none'}' for protocol '{proto}'."
            )
        if not parsed.netloc or not parsed.hostname:
            errors.append("Endpoint must include a valid host.")

    if not config.verify_certificates:
        errors.append("Disabling TLS/certificate verification is prohibited.")

    if config.require_secure_transport:
        if proto == ConnectionProtocol.MQTT.value and scheme not in ("mqtts", "ssl"):
            errors.append("require_secure_transport=True prohibits plaintext mqtt://; use mqtts:// or ssl://.")
        if proto == ConnectionProtocol.OPCUA.value:
            if config.security_policy not in ("Basic256Sha256", "Aes128_Sha256_RsaOaep", "Aes256_Sha256_RsaPss"):
                errors.append("require_secure_transport=True requires an approved OPC UA security_policy.")
            if config.security_mode != "SignAndEncrypt":
                errors.append("require_secure_transport=True requires OPC UA security_mode='SignAndEncrypt'.")

    if config.security_policy is not None and config.security_policy not in (
        "Basic256Sha256",
        "Aes128_Sha256_RsaOaep",
        "Aes256_Sha256_RsaPss",
    ):
        errors.append(f"Unsupported or insecure security_policy '{config.security_policy}'.")

    if config.security_mode is not None and config.security_mode not in ("Sign", "SignAndEncrypt"):
        errors.append(f"Unsupported or insecure security_mode '{config.security_mode}'.")

    for field_name, val in (
        ("connect_timeout_sec", config.connect_timeout_sec),
        ("read_timeout_sec", config.read_timeout_sec),
        ("polling_interval_sec", config.polling_interval_sec),
        ("stale_threshold_sec", config.stale_threshold_sec),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0:
            errors.append(f"{field_name} must be a positive number.")

    if isinstance(config.max_reconnect_attempts, bool) or not isinstance(
        config.max_reconnect_attempts, int
    ) or config.max_reconnect_attempts < 0:
        errors.append("max_reconnect_attempts must be a non-negative integer.")

    if isinstance(config.buffer_capacity, bool) or not isinstance(config.buffer_capacity, int) or config.buffer_capacity <= 0:
        errors.append("buffer_capacity must be a positive integer.")

    if config.buffer_overflow_policy not in ("drop_oldest", "reject_newest"):
        errors.append("buffer_overflow_policy must be 'drop_oldest' or 'reject_newest'.")

    if not config.asset_mappings:
        errors.append("At least one explicit AssetSensorMapping is required.")
    else:
        seen_keys: set[str] = set()
        for mapping in config.asset_mappings:
            if not isinstance(mapping, AssetSensorMapping):
                errors.append("All asset_mappings entries must be AssetSensorMapping instances.")
                continue
            key = str(mapping.source_key or "").strip()
            if not key:
                errors.append("AssetSensorMapping.source_key must be non-empty.")
            elif "#" in key or "+" in key:
                if proto == ConnectionProtocol.MQTT.value:
                    errors.append(
                        f"Wildcard MQTT topic '{key}' is prohibited; use explicit topic subscriptions."
                    )
            if key in seen_keys:
                errors.append(f"Duplicate mapping source_key '{key}'.")
            seen_keys.add(key)

            if not str(mapping.asset_id or "").strip():
                errors.append(f"Mapping '{key}' is missing asset_id.")

            try:
                from src.asset_registry import get_asset_spec

                spec = get_asset_spec(mapping.asset_type)
            except (KeyError, ValueError):
                errors.append(f"Mapping '{key}' references unknown asset_type '{mapping.asset_type}'.")
                continue

            if mapping.sensor_name not in spec.sensor_channels:
                errors.append(
                    f"Mapping '{key}' sensor '{mapping.sensor_name}' is not registered for '{spec.asset_type}'."
                )
            else:
                expected = spec.channel_units.get(mapping.sensor_name, "")
                if mapping.expected_unit != expected:
                    errors.append(
                        f"Mapping '{key}' expected_unit '{mapping.expected_unit}' does not match "
                        f"registered unit '{expected}' for '{mapping.sensor_name}'."
                    )

    return (len(errors) == 0), errors
