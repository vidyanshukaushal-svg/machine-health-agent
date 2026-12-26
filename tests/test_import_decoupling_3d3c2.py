"""Stage 3D.3C.2: Safe Import Decoupling & Public API Compatibility Tests."""

from __future__ import annotations

import importlib.abc
from pathlib import Path
import subprocess
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestSafeImportDecoupling(unittest.TestCase):
    def test_fresh_subprocess_imports_with_pump_modules_blocked(self):
        code = """
import sys, importlib.abc, unittest

class _PumpBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith("src.pump_"):
            raise ModuleNotFoundError(f"Blocked in isolation test: {fullname}")
        return None

sys.meta_path.insert(0, _PumpBlocker())

import src.storage
import src.storage.factory
import src.storage.postgres_repository
import src.storage.sqlite_repository
import src.security
import src.connectivity.ingestion_worker
import src.connectivity.conflict_resolver
import src.telemetry_hub
import src.telemetry_trust
import src.unified_dashboard_view

suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_backend_config_and_factory_3d3c1")
res = unittest.TextTestRunner(verbosity=0).run(suite)
assert res.wasSuccessful(), f"C.1 tests failed under pump isolation: {res.failures} {res.errors}"
print("PUMP_ISOLATED_OK", res.testsRun)
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
        self.assertIn("PUMP_ISOLATED_OK 5", res.stdout)

    def test_fresh_subprocess_core_storage_and_resolver_without_asset_registry(self):
        code = """
import sys, importlib.abc

class _RegistryBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "src.asset_registry" or fullname.startswith("src.pump_"):
            raise ModuleNotFoundError(f"Blocked in isolation test: {fullname}")
        return None

sys.meta_path.insert(0, _RegistryBlocker())

import src.storage.config
import src.storage.repository
import src.connectivity.models
import src.connectivity.conflict_resolver
import src.telemetry_trust

from src.connectivity.conflict_resolver import build_scoped_dedup_key, record_source_identity_key
from src.connectivity.models import NormalizedTelemetryRecord, TelemetryProvenance

rec = NormalizedTelemetryRecord(
    asset_type="motor",
    asset_id="Motor_01",
    sensor_name="temperature",
    sensor_value=60.0,
    expected_unit="C",
    raw_unit="C",
    source_timestamp="2026-12-24T00:00:00+00:00",
    received_timestamp="2026-12-24T00:00:00+00:00",
    source_protocol="mqtt",
    source_endpoint_id="mqtt://127.0.0.1:1883",
    source_quality="Good",
    message_id="m-1",
    source_provenance=TelemetryProvenance.SIMULATED_MQTT.value,
    is_simulated=True,
    unit_verified=True,
    source_timestamp_utc="2026-12-24T00:00:00+00:00",
    timezone_status="aware_utc_normalized",
)
assert len(build_scoped_dedup_key(rec)) > 0
assert "mqtt" in record_source_identity_key(rec)
print("CORE_REGISTRY_ISOLATED_OK")
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
        self.assertIn("CORE_REGISTRY_ISOLATED_OK", res.stdout)

    def test_connectivity_wildcard_and_named_imports_compatible(self):
        code = """
import sys
from importlib.abc import MetaPathFinder

class _ProtectedBlocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "src.asset_registry" or fullname.startswith("src.pump_"):
            raise ModuleNotFoundError(f"Blocked in clean-clone isolation test: {fullname}")
        return None

sys.meta_path.insert(0, _ProtectedBlocker())

import src.connectivity as conn_pkg
from src.connectivity import *  # noqa: F403
from src.connectivity import (
    ConnectionConfig,
    HeadlessIngestionWorker,
    ReadOnlyMQTTAdapter,
    align_asset_records,
    build_scoped_dedup_key,
)
for name in conn_pkg.__all__:
    assert hasattr(conn_pkg, name), f"Missing exported symbol: {name}"
assert "src.asset_registry" not in sys.modules

try:
    normalize_protocol_reading(
        mapping=AssetSensorMapping(
            source_key="motor/temp",
            asset_type="motor",
            asset_id="Motor_01",
            sensor_name="temperature",
            expected_unit="C",
        ),
        raw_value=60.0,
        source_timestamp="2026-12-24T00:00:00+00:00",
        source_protocol="mqtt",
        source_endpoint_id="mqtt://127.0.0.1:1883",
    )
    raise AssertionError("Expected ModuleNotFoundError when src.asset_registry is blocked")
except ModuleNotFoundError as exc:
    assert "asset_registry" in str(exc)

print("WILDCARD_OK", len(conn_pkg.__all__))
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
        self.assertIn("WILDCARD_OK", res.stdout)

    def test_full_clean_clone_isolation_for_c1_c2_security_and_reports(self):
        code = """
import sys, importlib.abc, unittest

class _ProtectedBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "src.asset_registry" or fullname.startswith("src.pump_"):
            raise ModuleNotFoundError(f"Blocked in clean-clone isolation test: {fullname}")
        return None

sys.meta_path.insert(0, _ProtectedBlocker())

import src.security
import src.storage
import src.storage.factory
import src.storage.postgres_repository
import src.storage.sqlite_repository
import src.report_generator
from src.connectivity.config import ConnectionConfig, validate_connection_config
from src.connectivity.models import AssetSensorMapping

# Non-mapping connection validation works without asset_registry
ok_no_map, errs_no_map = validate_connection_config(
    ConnectionConfig(
        connection_id="c1",
        protocol="mqtt",
        endpoint="mqtt://127.0.0.1:1883",
        tls_enabled=False,
        simulation_mode=True,
    )
)
assert not ok_no_map
assert any("AssetSensorMapping" in e for e in errs_no_map)

# Asset-mapping validation still requires canonical asset_registry
try:
    validate_connection_config(
        ConnectionConfig(
            connection_id="c2",
            protocol="mqtt",
            endpoint="mqtt://127.0.0.1:1883",
            tls_enabled=False,
            simulation_mode=True,
            asset_mappings=(
                AssetSensorMapping(
                    source_key="motor/temp",
                    asset_type="motor",
                    asset_id="Motor_01",
                    sensor_name="temperature",
                    expected_unit="C",
                ),
            ),
        )
    )
    raise AssertionError("Expected ModuleNotFoundError when validating asset_mappings without asset_registry")
except ModuleNotFoundError as exc:
    assert "asset_registry" in str(exc)

# Core C.1/C.2 storage, factory, and PG contract tests pass with asset_registry & pump_* blocked
from src.storage import (
    PostgresTelemetryRepository,
    SQLiteTelemetryRepository,
    create_repository,
    resolve_db_backend,
)
assert resolve_db_backend(environ={}) == "sqlite"
pg_repo = create_repository(
    environ={
        "MHI_DB_BACKEND": "postgres",
        "MHI_PG_HOST": "127.0.0.1",
        "MHI_PG_DBNAME": "mhi",
        "MHI_PG_USER": "mhi_app",
        "MHI_PG_PASSWORD": "pw",
    }
)
assert isinstance(pg_repo, PostgresTelemetryRepository)

suite = unittest.defaultTestLoader.loadTestsFromName(
    "tests.test_postgres_repository_3d3c2.TestPostgresRepositoryContractAndErrors"
)
res = unittest.TextTestRunner(verbosity=0).run(suite)
assert res.wasSuccessful(), f"C.2 contract tests failed under full isolation: {res.failures} {res.errors}"
print("FULL_CLEAN_CLONE_OK", res.testsRun)
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
        self.assertIn("FULL_CLEAN_CLONE_OK 1", res.stdout)

    def test_csv_normalizer_and_unified_dashboard_without_asset_registry(self):
        code = """
import sys
import unittest
from importlib.abc import MetaPathFinder

BLOCKED = {
    "src.asset_registry",
    "src.pump_analysis",
    "src.pump_statistics",
    "src.pump_visualization",
}

class _ProtectedBlocker(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in BLOCKED or any(fullname.startswith(b + ".") for b in BLOCKED):
            raise ImportError(f"Blocked protected module: {fullname}")
        return None

sys.meta_path.insert(0, _ProtectedBlocker())

import src.connectivity.csv_normalizer
import src.unified_dashboard_view
from src.connectivity import load_builtin_csv_as_records, normalize_csv_dataframe
assert normalize_csv_dataframe is src.connectivity.csv_normalizer.normalize_csv_dataframe
assert load_builtin_csv_as_records is src.connectivity.csv_normalizer.load_builtin_csv_as_records

import pandas as pd
try:
    src.connectivity.csv_normalizer.normalize_csv_dataframe(
        pd.DataFrame(),
        asset_type="motor",
        source_provenance="simulated_csv",
        source_endpoint_id="builtin:test",
        dataset_fingerprint="fp-test",
    )
    raise AssertionError("Expected ImportError when src.asset_registry is blocked")
except ImportError as exc:
    assert "src.asset_registry" in str(exc)

try:
    src.connectivity.csv_normalizer.load_builtin_csv_as_records("motor")
    raise AssertionError("Expected ImportError when src.asset_registry is blocked")
except ImportError as exc:
    assert "src.asset_registry" in str(exc)

suite = unittest.defaultTestLoader.loadTestsFromNames([
    "tests.test_backend_config_and_factory_3d3c1",
    "tests.test_postgres_repository_3d3c2.TestPostgresRepositoryContractAndErrors",
])
result = unittest.TextTestRunner(verbosity=0).run(suite)
assert result.wasSuccessful(), (result.errors, result.failures)
assert result.testsRun >= 6, result.testsRun
print("CSV_AND_UNIFIED_CLEAN_OK", result.testsRun)
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + res.stdout)
        self.assertIn("CSV_AND_UNIFIED_CLEAN_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
