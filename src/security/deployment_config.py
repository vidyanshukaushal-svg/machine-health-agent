"""Validated deployment configuration for development, testing, and production (Phase 3D.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

from src.connectivity.config import redact_error_message
from src.storage.config import resolve_database_config


class DeploymentEnvironment(str, Enum):
    """Supported deployment environment profiles."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class DeploymentConfigError(ValueError):
    """Raised when deployment or security configuration is invalid or incomplete."""


_ALLOWED_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})
_ALLOWED_OPCUA_POLICIES = frozenset({"Basic256Sha256", "Aes128_Sha256_RsaOaep", "Aes256_Sha256_RsaPss"})
_ALLOWED_OPCUA_MODES = frozenset({"Sign", "SignAndEncrypt"})


def _parse_bool_env(val: str | None, default: bool) -> bool:
    if val is None or not str(val).strip():
        return default
    norm = str(val).strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise DeploymentConfigError(f"Invalid boolean setting value: '{val}'.")


def _parse_pos_float(val: str | None, default: float, name: str) -> float:
    if val is None or not str(val).strip():
        return default
    try:
        num = float(str(val).strip())
    except ValueError as exc:
        raise DeploymentConfigError(f"{name} must be a positive number.") from exc
    if num <= 0:
        raise DeploymentConfigError(f"{name} must be positive.")
    return num


def _parse_nonneg_int(val: str | None, default: int, name: str) -> int:
    if val is None or not str(val).strip():
        return default
    try:
        num = int(str(val).strip())
    except ValueError as exc:
        raise DeploymentConfigError(f"{name} must be a non-negative integer.") from exc
    if num < 0:
        raise DeploymentConfigError(f"{name} must be non-negative.")
    return num


def _opt_path(val: str | None) -> Path | None:
    if val is None or not str(val).strip():
        return None
    return Path(str(val).strip()).expanduser().resolve(strict=False)


def _validate_existing_file(path: Path | None, label: str, *, check_private_perms: bool = False) -> None:
    if path is None:
        return
    if not path.exists() or not path.is_file():
        raise DeploymentConfigError(f"{label} file does not exist: '{path.name}'.")
    if check_private_perms and os.name != "nt":
        mode = path.stat().st_mode & 0o077
        if mode != 0:
            raise DeploymentConfigError(
                f"{label} '{path.name}' has overly permissive file permissions; restrict to owner only (0600)."
            )


@dataclass(frozen=True)
class DeploymentConfig:
    """Validated deployment and security configuration (never holds plaintext secrets)."""

    environment: DeploymentEnvironment
    db_path: Path
    log_level: str = "INFO"
    connect_timeout_sec: float = 5.0
    read_timeout_sec: float = 5.0
    mqtt_endpoint: str | None = None
    mqtt_tls_enabled: bool = True
    mqtt_ca_cert_path: Path | None = None
    mqtt_client_cert_path: Path | None = None
    mqtt_client_key_env_var: str | None = None
    opcua_endpoint: str | None = None
    opcua_security_policy: str | None = None
    opcua_security_mode: str | None = None
    opcua_ca_cert_path: Path | None = None
    opcua_client_cert_path: Path | None = None
    opcua_client_key_env_var: str | None = None
    audit_forward_url: str | None = None
    audit_forward_ca_cert_path: Path | None = None
    audit_forward_token_env_var: str | None = None
    audit_forward_timeout_sec: float = 5.0
    audit_forward_max_retries: int = 2
    audit_forward_retry_delay_sec: float = 0.5


def validate_deployment_config(
    config: DeploymentConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> DeploymentConfig:
    """Validate deployment settings and fail closed on incomplete production security."""
    env = environ if environ is not None else os.environ
    if not isinstance(config.environment, DeploymentEnvironment):
        raise DeploymentConfigError(f"Unsupported deployment environment: '{config.environment}'.")
    if config.log_level not in _ALLOWED_LOG_LEVELS:
        raise DeploymentConfigError(
            f"Invalid log_level '{config.log_level}'. Allowed: {sorted(_ALLOWED_LOG_LEVELS)}."
        )
    for name, val in (
        ("connect_timeout_sec", config.connect_timeout_sec),
        ("read_timeout_sec", config.read_timeout_sec),
        ("audit_forward_timeout_sec", config.audit_forward_timeout_sec),
        ("audit_forward_retry_delay_sec", config.audit_forward_retry_delay_sec),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0:
            raise DeploymentConfigError(f"{name} must be positive.")
    if config.audit_forward_max_retries < 0:
        raise DeploymentConfigError("audit_forward_max_retries must be non-negative.")

    # Validate certificate/key files when configured
    _validate_existing_file(config.mqtt_ca_cert_path, "MQTT CA certificate")
    _validate_existing_file(config.mqtt_client_cert_path, "MQTT client certificate")
    if config.mqtt_client_key_env_var:
        raw_mqtt_key = env.get(config.mqtt_client_key_env_var)
        if raw_mqtt_key:
            _validate_existing_file(Path(raw_mqtt_key), "MQTT client private key", check_private_perms=True)

    _validate_existing_file(config.opcua_ca_cert_path, "OPC UA CA certificate")
    _validate_existing_file(config.opcua_client_cert_path, "OPC UA client certificate")
    if config.opcua_client_key_env_var:
        raw_opc_key = env.get(config.opcua_client_key_env_var)
        if raw_opc_key:
            _validate_existing_file(Path(raw_opc_key), "OPC UA client private key", check_private_perms=True)

    _validate_existing_file(config.audit_forward_ca_cert_path, "Audit forwarder CA certificate")

    if config.opcua_security_policy is not None and config.opcua_security_policy not in _ALLOWED_OPCUA_POLICIES:
        raise DeploymentConfigError(
            f"Unsupported OPC UA security policy '{config.opcua_security_policy}'. "
            f"Allowed: {sorted(_ALLOWED_OPCUA_POLICIES)}."
        )
    if config.opcua_security_mode is not None and config.opcua_security_mode not in _ALLOWED_OPCUA_MODES:
        raise DeploymentConfigError(
            f"Unsupported OPC UA security mode '{config.opcua_security_mode}'. "
            f"Allowed: {sorted(_ALLOWED_OPCUA_MODES)}."
        )

    if config.audit_forward_url:
        parsed_aud = urlparse(config.audit_forward_url)
        if (parsed_aud.scheme or "").lower() != "https" or not parsed_aud.hostname:
            raise DeploymentConfigError("External audit forwarding URL must use https:// with a valid host.")
        if parsed_aud.username or parsed_aud.password:
            raise DeploymentConfigError("Audit forwarding URL must not embed credentials.")

    # Fail closed on incomplete production security requirements
    if config.environment == DeploymentEnvironment.PRODUCTION:
        if not config.mqtt_tls_enabled:
            raise DeploymentConfigError("Production environment prohibits disabling MQTT TLS.")
        if config.mqtt_endpoint:
            scheme = (urlparse(config.mqtt_endpoint).scheme or "").lower()
            if scheme not in ("mqtts", "ssl"):
                raise DeploymentConfigError(
                    "Production MQTT endpoint must use mqtts:// or ssl:// (no plaintext mqtt://)."
                )
            if config.mqtt_ca_cert_path is None:
                raise DeploymentConfigError("Production MQTT TLS requires MHI_MQTT_CA_CERT_PATH.")
            if config.mqtt_client_cert_path is not None:
                key_val = env.get(config.mqtt_client_key_env_var) if config.mqtt_client_key_env_var else None
                if not key_val:
                    raise DeploymentConfigError(
                        "Production MQTT mutual TLS requires private key path via MHI_MQTT_CLIENT_KEY_ENV_VAR."
                    )

        if config.opcua_endpoint:
            if config.opcua_security_policy not in _ALLOWED_OPCUA_POLICIES:
                raise DeploymentConfigError("Production OPC UA requires an approved secure security policy.")
            if config.opcua_security_mode != "SignAndEncrypt":
                raise DeploymentConfigError("Production OPC UA requires SignAndEncrypt message security mode.")
            if config.opcua_ca_cert_path is None or config.opcua_client_cert_path is None:
                raise DeploymentConfigError(
                    "Production OPC UA requires CA certificate and application client certificate paths."
                )
            opc_key = env.get(config.opcua_client_key_env_var) if config.opcua_client_key_env_var else None
            if not opc_key:
                raise DeploymentConfigError(
                    "Production OPC UA requires client private key path via MHI_OPCUA_CLIENT_KEY_ENV_VAR."
                )

        if config.audit_forward_url:
            tok = env.get(config.audit_forward_token_env_var) if config.audit_forward_token_env_var else None
            if not tok:
                raise DeploymentConfigError(
                    "Production external audit forwarding requires a bearer token environment variable."
                )

    return config


def load_deployment_config(
    *,
    environ: Mapping[str, str] | None = None,
    base_dir: Path | None = None,
) -> DeploymentConfig:
    """Load and validate DeploymentConfig from environment variables without printing secrets."""
    env = environ if environ is not None else os.environ
    raw_env = str(env.get("MHI_ENV", "development")).strip().lower()
    try:
        env_enum = DeploymentEnvironment(raw_env)
    except ValueError as exc:
        raise DeploymentConfigError(
            f"Invalid MHI_ENV '{raw_env}'. Expected one of: development, testing, production."
        ) from exc

    db_cfg = resolve_database_config(base_dir=base_dir, environ=env)
    log_level = str(env.get("MHI_LOG_LEVEL", "INFO")).strip().upper() or "INFO"

    cfg = DeploymentConfig(
        environment=env_enum,
        db_path=db_cfg.resolved_path,
        log_level=log_level,
        connect_timeout_sec=_parse_pos_float(env.get("MHI_CONNECT_TIMEOUT_SEC"), 5.0, "MHI_CONNECT_TIMEOUT_SEC"),
        read_timeout_sec=_parse_pos_float(env.get("MHI_READ_TIMEOUT_SEC"), 5.0, "MHI_READ_TIMEOUT_SEC"),
        mqtt_endpoint=str(env.get("MHI_MQTT_ENDPOINT", "")).strip() or None,
        mqtt_tls_enabled=_parse_bool_env(env.get("MHI_MQTT_TLS_ENABLED"), True),
        mqtt_ca_cert_path=_opt_path(env.get("MHI_MQTT_CA_CERT_PATH")),
        mqtt_client_cert_path=_opt_path(env.get("MHI_MQTT_CLIENT_CERT_PATH")),
        mqtt_client_key_env_var=str(env.get("MHI_MQTT_CLIENT_KEY_ENV_VAR", "")).strip() or None,
        opcua_endpoint=str(env.get("MHI_OPCUA_ENDPOINT", "")).strip() or None,
        opcua_security_policy=str(env.get("MHI_OPCUA_SECURITY_POLICY", "")).strip() or None,
        opcua_security_mode=str(env.get("MHI_OPCUA_SECURITY_MODE", "")).strip() or None,
        opcua_ca_cert_path=_opt_path(env.get("MHI_OPCUA_CA_CERT_PATH")),
        opcua_client_cert_path=_opt_path(env.get("MHI_OPCUA_CLIENT_CERT_PATH")),
        opcua_client_key_env_var=str(env.get("MHI_OPCUA_CLIENT_KEY_ENV_VAR", "")).strip() or None,
        audit_forward_url=str(env.get("MHI_AUDIT_FORWARD_URL", "")).strip() or None,
        audit_forward_ca_cert_path=_opt_path(env.get("MHI_AUDIT_FORWARD_CA_CERT_PATH")),
        audit_forward_token_env_var=str(env.get("MHI_AUDIT_FORWARD_TOKEN_ENV_VAR", "")).strip() or None,
        audit_forward_timeout_sec=_parse_pos_float(
            env.get("MHI_AUDIT_FORWARD_TIMEOUT_SEC"), 5.0, "MHI_AUDIT_FORWARD_TIMEOUT_SEC"
        ),
        audit_forward_max_retries=_parse_nonneg_int(
            env.get("MHI_AUDIT_FORWARD_MAX_RETRIES"), 2, "MHI_AUDIT_FORWARD_MAX_RETRIES"
        ),
        audit_forward_retry_delay_sec=_parse_pos_float(
            env.get("MHI_AUDIT_FORWARD_RETRY_DELAY_SEC"), 0.5, "MHI_AUDIT_FORWARD_RETRY_DELAY_SEC"
        ),
    )
    try:
        return validate_deployment_config(cfg, environ=env)
    except DeploymentConfigError as exc:
        raise DeploymentConfigError(redact_error_message(str(exc))) from exc
