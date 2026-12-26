"""Phase 3D.2: Deployment Security, MQTT/OPC UA TLS & External Audit Forwarding Tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import asyncio
import http.server
import json
import os
from pathlib import Path
import ssl
import subprocess
import tempfile
import threading
import unittest
import urllib.error
from unittest.mock import MagicMock

from asyncua import ua

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.config import AssetSensorMapping, ConnectionConfig, validate_connection_config
from src.connectivity.models import ConnectionProtocol
from src.connectivity.paho_mqtt_client import PahoReadOnlyMQTTClient
from src.connectivity.real_opcua_client import (
    RealReadOnlyOPCUAClient,
    build_opcua_certificate_validator,
)
from src.security import (
    AuditAction,
    AuditLogService,
    DeploymentConfigError,
    DeploymentEnvironment,
    ExternalAuditForwarder,
    load_deployment_config,
)
from src.storage import SQLiteTelemetryRepository


def _write_test_cert(
    cert_path: Path,
    key_path: Path,
    *,
    common_name: str = "127.0.0.1",
    san_ip: str = "127.0.0.1",
    days_valid: int = 30,
    expired: bool = False,
) -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    if expired:
        not_before = now - timedelta(days=10)
        not_after = now - timedelta(days=1)
    else:
        not_before = now - timedelta(days=1)
        not_after = now + timedelta(days=days_valid)

    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    import ipaddress

    san = x509.SubjectAlternativeName(
        [
            x509.DNSName(common_name),
            x509.IPAddress(ipaddress.ip_address(san_ip)),
        ]
    )
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(san, critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    if os.name != "nt":
        key_path.chmod(0o600)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


class TestStage3D2DeploymentConfigAndTLS(unittest.TestCase):
    def test_deployment_config_dev_prod_and_fail_closed_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ca = base / "ca.pem"
            cli_cert = base / "cli.pem"
            cli_key = base / "cli.key"
            _write_test_cert(ca, base / "ca.key")
            _write_test_cert(cli_cert, cli_key)

            # Valid development config
            cfg_dev = load_deployment_config(environ={"MHI_ENV": "development"}, base_dir=base)
            self.assertEqual(cfg_dev.environment, DeploymentEnvironment.DEVELOPMENT)

            # Valid production config
            prod_env = {
                "MHI_ENV": "production",
                "MHI_DB_PATH": str(base / "prod.db"),
                "MHI_MQTT_ENDPOINT": "mqtts://127.0.0.1:8883",
                "MHI_MQTT_CA_CERT_PATH": str(ca),
                "MHI_MQTT_CLIENT_CERT_PATH": str(cli_cert),
                "MHI_MQTT_CLIENT_KEY_ENV_VAR": "TEST_MQTT_KEY",
                "TEST_MQTT_KEY": str(cli_key),
                "MHI_OPCUA_ENDPOINT": "opc.tcp://127.0.0.1:4840",
                "MHI_OPCUA_SECURITY_POLICY": "Basic256Sha256",
                "MHI_OPCUA_SECURITY_MODE": "SignAndEncrypt",
                "MHI_OPCUA_CA_CERT_PATH": str(ca),
                "MHI_OPCUA_CLIENT_CERT_PATH": str(cli_cert),
                "MHI_OPCUA_CLIENT_KEY_ENV_VAR": "TEST_OPC_KEY",
                "TEST_OPC_KEY": str(cli_key),
                "MHI_AUDIT_FORWARD_URL": "https://127.0.0.1:8443/events",
                "MHI_AUDIT_FORWARD_CA_CERT_PATH": str(ca),
                "MHI_AUDIT_FORWARD_TOKEN_ENV_VAR": "TEST_AUD_TOK",
                "TEST_AUD_TOK": "super-secret-bearer-token",
            }
            cfg_prod = load_deployment_config(environ=prod_env, base_dir=base)
            self.assertEqual(cfg_prod.environment, DeploymentEnvironment.PRODUCTION)

            # Missing production MQTT CA fails closed
            bad_no_ca = dict(prod_env)
            bad_no_ca.pop("MHI_MQTT_CA_CERT_PATH")
            with self.assertRaises(DeploymentConfigError):
                load_deployment_config(environ=bad_no_ca, base_dir=base)

            # Plaintext mqtt:// in production fails closed
            bad_plain = dict(prod_env, MHI_MQTT_ENDPOINT="mqtt://127.0.0.1:1883")
            with self.assertRaises(DeploymentConfigError):
                load_deployment_config(environ=bad_plain, base_dir=base)

            # Invalid env, timeout, and missing cert path fail closed
            with self.assertRaises(DeploymentConfigError):
                load_deployment_config(environ={"MHI_ENV": "staging"}, base_dir=base)
            with self.assertRaises(DeploymentConfigError):
                load_deployment_config(environ={"MHI_CONNECT_TIMEOUT_SEC": "-1"}, base_dir=base)
            with self.assertRaises(DeploymentConfigError):
                load_deployment_config(environ={"MHI_MQTT_CA_CERT_PATH": str(base / "missing.pem")}, base_dir=base)

    def test_mqtt_tls_mtls_and_no_insecure_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ca = base / "ca.pem"
            cli_cert = base / "cli.pem"
            cli_key = base / "cli.key"
            _write_test_cert(ca, base / "ca.key")
            _write_test_cert(cli_cert, cli_key)

            mapping = (
                AssetSensorMapping("m/1/temp", "motor", "Motor_01", "temperature", "°C"),
            )

            # require_secure_transport rejects plaintext mqtt://
            cfg_plain = ConnectionConfig(
                connection_id="mqtt_plain",
                protocol=ConnectionProtocol.MQTT.value,
                endpoint="mqtt://127.0.0.1:1883",
                asset_mappings=mapping,
                require_secure_transport=True,
            )
            ok, errs = validate_connection_config(cfg_plain)
            self.assertFalse(ok)
            self.assertTrue(any("require_secure_transport" in e for e in errs))

            # Valid mqtts:// with mTLS configures tls_set + tls_insecure_set(False)
            mock_paho = MagicMock()
            mock_paho.connect.return_value = 0
            mock_paho.subscribe.return_value = (0, 1)

            cfg_tls = ConnectionConfig(
                connection_id="mqtt_tls",
                protocol=ConnectionProtocol.MQTT.value,
                endpoint="mqtts://127.0.0.1:8883",
                asset_mappings=mapping,
                ca_cert_path=str(ca),
                client_cert_path=str(cli_cert),
                client_key_env_var="TEST_PAHO_MTLS_KEY",
                require_secure_transport=True,
            )
            with unittest.mock.patch.dict(os.environ, {"TEST_PAHO_MTLS_KEY": str(cli_key)}):
                client = PahoReadOnlyMQTTClient(cfg_tls, paho_client_factory=lambda _cid: mock_paho)
                client.connect("mqtts://127.0.0.1:8883")
                mock_paho.tls_set.assert_called_once()
                call_kw = mock_paho.tls_set.call_args.kwargs
                self.assertEqual(call_kw["ca_certs"], str(ca))
                self.assertEqual(call_kw["certfile"], str(cli_cert))
                self.assertEqual(call_kw["keyfile"], str(cli_key))
                self.assertEqual(call_kw["cert_reqs"], ssl.CERT_REQUIRED)
                mock_paho.tls_insecure_set.assert_called_once_with(False)

            # Missing mTLS key fails closed
            with unittest.mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TEST_PAHO_MTLS_KEY", None)
                client2 = PahoReadOnlyMQTTClient(cfg_tls, paho_client_factory=lambda _cid: mock_paho)
                with self.assertRaises(ValueError):
                    client2.connect("mqtts://127.0.0.1:8883")

    def test_opcua_secure_policy_validation_and_rejection_of_insecure_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ca = base / "opc_ca.pem"
            cli_cert = base / "opc_cli.pem"
            cli_key = base / "opc_cli.key"
            _write_test_cert(ca, base / "opc_ca.key")
            _write_test_cert(cli_cert, cli_key)
            mapping = (
                AssetSensorMapping("ns=2;s=M1.Temp", "motor", "Motor_01", "temperature", "°C"),
            )

            # Unsupported/insecure policy rejected
            cfg_bad_pol = ConnectionConfig(
                connection_id="opc_bad",
                protocol=ConnectionProtocol.OPCUA.value,
                endpoint="opc.tcp://127.0.0.1:4840",
                asset_mappings=mapping,
                security_policy="Basic128Rsa15",
                security_mode="SignAndEncrypt",
            )
            ok, errs = validate_connection_config(cfg_bad_pol)
            self.assertFalse(ok)
            self.assertTrue(any("security_policy" in e for e in errs))

            # require_secure_transport without certs fails closed
            cfg_missing_certs = ConnectionConfig(
                connection_id="opc_nocert",
                protocol=ConnectionProtocol.OPCUA.value,
                endpoint="opc.tcp://127.0.0.1:4840",
                asset_mappings=mapping,
                security_policy="Basic256Sha256",
                security_mode="SignAndEncrypt",
                require_secure_transport=True,
            )
            client_nc = RealReadOnlyOPCUAClient(cfg_missing_certs, sync_client_factory=lambda u, timeout=5.0: MagicMock())
            with self.assertRaises(ValueError):
                client_nc.connect("opc.tcp://127.0.0.1:4840")

            # Valid secure OPC UA sets security string cleanly
            mock_sync = MagicMock()
            cfg_ok = ConnectionConfig(
                connection_id="opc_ok",
                protocol=ConnectionProtocol.OPCUA.value,
                endpoint="opc.tcp://127.0.0.1:4840",
                asset_mappings=mapping,
                ca_cert_path=str(ca),
                client_cert_path=str(cli_cert),
                client_key_env_var="TEST_OPC_KEY",
                security_policy="Basic256Sha256",
                security_mode="SignAndEncrypt",
                require_secure_transport=True,
            )
            with unittest.mock.patch.dict(os.environ, {"TEST_OPC_KEY": str(cli_key)}):
                client_ok = RealReadOnlyOPCUAClient(cfg_ok, sync_client_factory=lambda u, timeout=5.0: mock_sync)
                client_ok.connect("opc.tcp://127.0.0.1:4840")
                mock_sync.set_security_string.assert_called_once()
                sec_str = mock_sync.set_security_string.call_args.args[0]
                self.assertTrue(sec_str.startswith("Basic256Sha256,SignAndEncrypt,"))
                self.assertEqual(len(sec_str.split(",")), 4)
                mock_sync.connect.assert_called_once()


class TestStage3D2ExternalAuditForwarding(unittest.TestCase):
    def test_real_https_audit_forwarding_tls_verification_retries_and_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            srv_cert = base / "srv.pem"
            srv_key = base / "srv.key"
            other_ca = base / "other.pem"
            _write_test_cert(srv_cert, srv_key, common_name="127.0.0.1", san_ip="127.0.0.1")
            _write_test_cert(other_ca, base / "other.key", common_name="other.local", san_ip="127.0.0.1")

            repo = SQLiteTelemetryRepository(base / "aud.db")
            repo.initialize()
            try:
                audit = AuditLogService(repo)
                ev_id = audit.record_event(
                    action=AuditAction.SECURITY_CONFIG_CHANGED,
                    resource_type="config",
                    resource_id="tls",
                    outcome="SUCCESS",
                    metadata={"password": "should_be_scrubbed", "note": "ok"},
                )

                received_payloads: list[dict] = []
                received_headers: list[dict] = []

                class _Handler(http.server.BaseHTTPRequestHandler):
                    def do_POST(self):
                        length = int(self.headers.get("Content-Length", "0"))
                        body = self.rfile.read(length)
                        received_payloads.append(json.loads(body.decode("utf-8")))
                        received_headers.append(dict(self.headers))
                        self.send_response(200)
                        self.end_headers()

                    def log_message(self, format, *args):
                        return

                httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
                srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                srv_ctx.load_cert_chain(certfile=str(srv_cert), keyfile=str(srv_key))
                httpd.socket = srv_ctx.wrap_socket(httpd.socket, server_side=True)
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    url = f"https://127.0.0.1:{port}/audit"

                    # 1. Untrusted CA fails closed (SSL error, NOT retried, NOT marked delivered)
                    fwd_untrusted = ExternalAuditForwarder(
                        audit,
                        destination_url=url,
                        ca_cert_path=other_ca,
                        max_retries=2,
                        retry_delay_sec=0.01,
                    )
                    rep_bad = fwd_untrusted.forward_pending_events()
                    self.assertEqual(rep_bad.delivered, 0)
                    self.assertEqual(rep_bad.failed, 1)

                    # 2. Trusted CA succeeds, sends Idempotency-Key + Bearer token, scrubs secrets
                    with unittest.mock.patch.dict(os.environ, {"TEST_AUD_TOKEN": "tok-123"}):
                        fwd_ok = ExternalAuditForwarder(
                            audit,
                            destination_url=url,
                            token_env_var="TEST_AUD_TOKEN",
                            ca_cert_path=srv_cert,
                        )
                        rep_ok = fwd_ok.forward_pending_events()
                        self.assertEqual(rep_ok.delivered, 1)
                        self.assertEqual(rep_ok.delivered_event_ids, (ev_id,))
                        self.assertEqual(received_headers[0].get("Idempotency-Key"), ev_id)
                        self.assertEqual(received_headers[0].get("Authorization"), "Bearer tok-123")
                        self.assertNotIn("password", received_payloads[0]["metadata"])

                        # Re-running in same session skips already-delivered event
                        rep_second = fwd_ok.forward_pending_events()
                        self.assertEqual(rep_second.attempted, 0)
                finally:
                    httpd.shutdown()
                    httpd.server_close()

                # Local audit_events remain intact and append-only
                events = audit.query_events()
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0].event_id, ev_id)
            finally:
                repo.close()

    def test_transient_retries_vs_permanent_http_errors_and_no_local_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "ret.db")
            repo.initialize()
            try:
                audit = AuditLogService(repo)
                ev_id = audit.record_event(
                    action=AuditAction.LOGIN_SUCCESS,
                    resource_type="session",
                    resource_id="s1",
                    outcome="SUCCESS",
                )

                # Transient 503 retries max_retries=2 times then succeeds on 3rd attempt
                calls = {"n": 0}

                def _transient_then_ok(req, timeout, ctx):
                    calls["n"] += 1
                    if calls["n"] <= 2:
                        raise urllib.error.HTTPError(req.full_url, 503, "Busy", None, None)
                    return 202

                fwd_t = ExternalAuditForwarder(
                    audit,
                    destination_url="https://audit.example.internal/events",
                    max_retries=2,
                    retry_delay_sec=0.01,
                    transport=_transient_then_ok,
                )
                rep_t = fwd_t.forward_pending_events()
                self.assertEqual(calls["n"], 3)
                self.assertEqual(rep_t.delivered, 1)

                # Permanent 401 does NOT retry
                calls_perm = {"n": 0}

                def _perm_401(req, timeout, ctx):
                    calls_perm["n"] += 1
                    raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", None, None)

                fwd_p = ExternalAuditForwarder(
                    audit,
                    destination_url="https://audit.example.internal/events",
                    max_retries=3,
                    retry_delay_sec=0.01,
                    transport=_perm_401,
                )
                rep_p = fwd_p.forward_pending_events()
                self.assertEqual(calls_perm["n"], 1)
                self.assertEqual(rep_p.failed, 1)
                self.assertEqual(rep_p.failed_event_ids, (ev_id,))
            finally:
                repo.close()


def _write_ca_cert(ca_cert_path: Path, cn: str = "Test Industrial Root CA"):
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_cert_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    return ca_cert, ca_key


def _write_signed_leaf_cert(
    ca_cert: x509.Certificate,
    ca_key,
    leaf_cert_path: Path,
    *,
    app_uri: str = "urn:test:opcua:server",
    expired: bool = False,
) -> x509.Certificate:
    now = datetime.now(timezone.utc)
    leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    leaf_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "opcua.test.local")])
    not_before = now - timedelta(days=10) if expired else now - timedelta(days=1)
    not_after = now - timedelta(days=1) if expired else now + timedelta(days=30)
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(ca_cert.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.UniformResourceIdentifier(app_uri), x509.DNSName("opcua.test.local")]
            ),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    leaf_cert_path.write_bytes(leaf_cert.public_bytes(serialization.Encoding.PEM))
    return leaf_cert


class TestStage3D2Remediation(unittest.TestCase):
    def test_fresh_subprocess_imports_have_no_circular_dependency(self):
        import_commands = [
            "import src.storage.migrations",
            "import src.storage",
            "import src.connectivity",
            "from src.storage.config import check_database_compatibility",
            "from src.connectivity.ingestion_worker import HeadlessIngestionWorker",
            "import src.storage; import src.connectivity; from src.connectivity import HeadlessIngestionWorker",
            "import src.connectivity; import src.storage; from src.storage.migrations import CURRENT_SCHEMA_VERSION",
        ]
        for cmd in import_commands:
            with self.subTest(cmd=cmd):
                res = subprocess.run(
                    [sys.executable, "-c", cmd],
                    cwd=str(PROJECT_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                self.assertEqual(res.returncode, 0, f"Failed '{cmd}': {res.stderr}")

    def test_real_asyncua_truststore_validates_ca_chain_expiry_and_uri(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ca_path = base / "trusted_ca.pem"
            other_ca_path = base / "other_ca.pem"
            ca_cert, ca_key = _write_ca_cert(ca_path, "Test Trusted Root CA")
            other_ca_cert, other_ca_key = _write_ca_cert(other_ca_path, "Untrusted Root CA")
            valid_leaf = _write_signed_leaf_cert(ca_cert, ca_key, base / "valid_leaf.pem")
            expired_leaf = _write_signed_leaf_cert(ca_cert, ca_key, base / "expired_leaf.pem", expired=True)
            untrusted_leaf = _write_signed_leaf_cert(other_ca_cert, other_ca_key, base / "untrusted_leaf.pem")
            wrong_uri_leaf = _write_signed_leaf_cert(
                ca_cert, ca_key, base / "wrong_uri.pem", app_uri="urn:wrong:server"
            )

            validator = build_opcua_certificate_validator(ca_path)
            app_desc = ua.ApplicationDescription(
                ApplicationUri="urn:test:opcua:server",
                ApplicationType=ua.ApplicationType.Server,
            )

            # 1. Valid CA-signed leaf cert accepted
            asyncio.run(validator.validate(valid_leaf, app_desc))

            # 2. Untrusted issuer rejected
            with self.assertRaises(ua.UaError):
                asyncio.run(validator.validate(untrusted_leaf, app_desc))

            # 3. Expired cert rejected
            with self.assertRaises(ua.UaError):
                asyncio.run(validator.validate(expired_leaf, app_desc))

            # 4. ApplicationUri mismatch rejected
            with self.assertRaises(ua.UaError):
                asyncio.run(validator.validate(wrong_uri_leaf, app_desc))

    def test_audit_keyset_pagination_over_1000_events_concurrent_insert_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "pag.db")
            repo.initialize()
            try:
                audit = AuditLogService(repo)
                total = 1150
                created_ids: list[str] = []
                for i in range(total):
                    ev_id = audit.record_event(
                        action=AuditAction.SECURITY_CONFIG_CHANGED,
                        resource_type="test",
                        resource_id=f"r-{i:04d}",
                        outcome="SUCCESS",
                        occurred_at_utc=f"2026-12-24T00:{(i // 60):02d}:{(i % 60):02d}+00:00",
                    )
                    created_ids.append(ev_id)

                perm_fail_id = created_ids[5]
                transient_id = created_ids[10]
                transient_seen = {"n": 0}
                concurrent_inserted = {"done": False}
                delivered_order: list[str] = []
                idem_keys: list[str] = []

                def _transport(req, timeout, ctx):
                    idem = req.headers.get("Idempotency-key") or req.headers.get("Idempotency-Key")
                    body = json.loads(req.data.decode("utf-8"))
                    ev_id = body["event_id"]

                    # Concurrent insert of a newer event mid-pagination
                    if not concurrent_inserted["done"] and len(delivered_order) == 250:
                        concurrent_inserted["done"] = True
                        extra_id = audit.record_event(
                            action=AuditAction.LOGIN_SUCCESS,
                            resource_type="session",
                            resource_id="concurrent",
                            outcome="SUCCESS",
                            occurred_at_utc="2026-12-24T23:59:59+00:00",
                        )
                        created_ids.append(extra_id)

                    if ev_id == perm_fail_id:
                        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", None, None)
                    if ev_id == transient_id and transient_seen["n"] == 0:
                        transient_seen["n"] += 1
                        raise urllib.error.HTTPError(req.full_url, 503, "Busy", None, None)

                    delivered_order.append(ev_id)
                    idem_keys.append(idem)
                    return 200

                fwd = ExternalAuditForwarder(
                    audit,
                    destination_url="https://audit.example.internal/events",
                    max_retries=1,
                    retry_delay_sec=0.001,
                    transport=_transport,
                )
                rep = fwd.forward_pending_events(limit=200)

                # All 1150 original + 1 concurrent = 1151 total, 1 permanent fail -> 1150 delivered!
                self.assertEqual(rep.attempted, 1151)
                self.assertEqual(rep.delivered, 1150)
                self.assertEqual(rep.failed, 1)
                self.assertEqual(rep.failed_event_ids, (perm_fail_id,))
                self.assertEqual(len(delivered_order), 1150)
                self.assertEqual(delivered_order, idem_keys)

                # Local audit_events intact & untouched
                row_cnt = repo._require_conn().execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]
                self.assertEqual(int(row_cnt), 1151)

                # Simulated restart (new forwarder instance): replays from beginning (at-least-once)
                restarted_delivered: list[str] = []

                def _restart_transport(req, timeout, ctx):
                    restarted_delivered.append(json.loads(req.data.decode("utf-8"))["event_id"])
                    return 200

                fwd_restarted = ExternalAuditForwarder(
                    audit,
                    destination_url="https://audit.example.internal/events",
                    transport=_restart_transport,
                )
                rep2 = fwd_restarted.forward_pending_events(limit=500)
                self.assertEqual(rep2.delivered, 1151)
            finally:
                repo.close()


if __name__ == "__main__":
    unittest.main()
