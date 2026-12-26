"""Canonical protocol telemetry normalization compatible with asset_registry (Phase 2F)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any

import pandas as pd

from src.connectivity.models import (
    AssetSensorMapping,
    NormalizedTelemetryRecord,
    TelemetryProvenance,
    classify_provenance_simulation,
)
from src.data_quality import _is_missing_value, _parse_finite_float, _parse_timestamp_value


def normalize_protocol_reading(
    *,
    mapping: AssetSensorMapping,
    raw_value: Any,
    source_timestamp: Any,
    source_protocol: str,
    source_endpoint_id: str,
    source_quality: str = "Good",
    raw_unit: str | None = None,
    message_id: str | None = None,
    received_at: datetime | None = None,
    stale_threshold_sec: float = 300.0,
    source_provenance: TelemetryProvenance | str = TelemetryProvenance.UNKNOWN,
    unit_verified: bool = False,
    connection_id: str | None = None,
) -> NormalizedTelemetryRecord:
    """Normalize a single protocol reading without inventing timestamps or converting units."""
    prov, is_sim = classify_provenance_simulation(source_provenance)
    recv_dt = received_at or datetime.now(timezone.utc)
    if recv_dt.tzinfo is None:
        recv_dt = recv_dt.replace(tzinfo=timezone.utc)
    recv_iso = recv_dt.isoformat()

    from src.asset_registry import get_asset_spec

    spec = get_asset_spec(mapping.asset_type)
    expected_unit = spec.channel_units.get(mapping.sensor_name, mapping.expected_unit)
    issues: list[str] = []

    # 1. Numeric validation (never coerce bad strings to 0)
    parsed_val: float | None = None
    if _is_missing_value(raw_value):
        issues.append("missing_sensor_value")
    else:
        parsed_val = _parse_finite_float(raw_value)
        if parsed_val is None or not math.isfinite(parsed_val):
            parsed_val = None
            issues.append("invalid_numeric_value")

    # 2. Unit validation (never silently convert or silently mark verified)
    unit_mismatch = False
    if raw_unit is not None and str(raw_unit).strip() != expected_unit:
        unit_mismatch = True
        issues.append(f"unit_mismatch:{raw_unit}!={expected_unit}")

    # 3. Source timestamp validation (never invent missing timestamps)
    src_ts_str: str | None = None
    src_ts_utc: str | None = None
    tz_status = "missing"
    is_stale = False
    if _is_missing_value(source_timestamp):
        issues.append("missing_source_timestamp")
    else:
        parsed_ts = _parse_timestamp_value(source_timestamp)
        if parsed_ts is None or pd.isna(parsed_ts):
            tz_status = "invalid"
            issues.append("invalid_source_timestamp")
        else:
            src_ts_str = str(source_timestamp).strip()
            ts_py = parsed_ts.to_pydatetime()
            if ts_py.tzinfo is None or ts_py.utcoffset() is None:
                tz_status = "naive_unverified"
                ts_cmp = ts_py.replace(tzinfo=timezone.utc)
            else:
                tz_status = "aware_utc_normalized"
                ts_cmp = ts_py.astimezone(timezone.utc)
                src_ts_utc = ts_cmp.isoformat()
            age_sec = (recv_dt - ts_cmp).total_seconds()
            if age_sec > stale_threshold_sec:
                is_stale = True
                issues.append("stale_telemetry")

    # 4. Source quality / status preservation
    qual_norm = str(source_quality or "Unknown").strip()
    qual_lower = qual_norm.lower()
    if qual_lower.startswith("bad") or qual_lower in ("error", "invalid", "failed"):
        issues.append(f"bad_source_quality:{qual_norm}")
    elif qual_lower.startswith("uncertain") or qual_lower in ("unknown", "questionable"):
        issues.append(f"uncertain_source_quality:{qual_norm}")

    is_valid = (
        parsed_val is not None
        and src_ts_str is not None
        and not any(
            i.startswith(("unit_mismatch", "bad_source_quality", "uncertain_source_quality"))
            for i in issues
        )
    )
    # Parsing success alone never makes external telemetry trusted before quality/recovery checks
    is_trusted = is_valid and not is_stale and qual_lower == "good"

    return NormalizedTelemetryRecord(
        asset_type=spec.asset_type,
        asset_id=mapping.asset_id,
        sensor_name=mapping.sensor_name,
        sensor_value=parsed_val,
        expected_unit=expected_unit,
        source_timestamp=src_ts_str,
        received_timestamp=recv_iso,
        source_protocol=str(source_protocol),
        source_endpoint_id=str(source_endpoint_id),
        source_quality=qual_norm,
        message_id=message_id,
        is_valid=is_valid,
        is_stale=is_stale,
        is_trusted=is_trusted,
        validation_issues=tuple(issues),
        raw_unit=raw_unit,
        source_provenance=prov.value,
        is_simulated=is_sim,
        unit_verified=bool(unit_verified) and (not unit_mismatch) and (not _is_missing_value(raw_unit)),
        source_timestamp_utc=src_ts_utc,
        timezone_status=tz_status,
        connection_id=connection_id,
    )


def normalized_records_to_wide_dataframe(
    records: list[NormalizedTelemetryRecord],
    asset_type: str,
) -> pd.DataFrame:
    """Pivot NormalizedTelemetryRecord list into an asset-registry-compatible wide DataFrame.

    Rows without a source_timestamp are preserved with None timestamp so downstream
    data_quality / telemetry_ingestion checks never silently drop missing-timestamp rows.
    """
    from src.asset_registry import get_asset_spec

    spec = get_asset_spec(asset_type)
    cols = ["timestamp", spec.id_column, *spec.sensor_channels]
    filtered = [r for r in records if r.asset_type == spec.asset_type]
    if not filtered:
        return pd.DataFrame(columns=cols)

    grouped: dict[tuple[str | None, str], dict[str, Any]] = {}
    for rec in filtered:
        key = (rec.source_timestamp, rec.asset_id)
        if key not in grouped:
            row: dict[str, Any] = {"timestamp": rec.source_timestamp, spec.id_column: rec.asset_id}
            for ch in spec.sensor_channels:
                row[ch] = None
            grouped[key] = row
        grouped[key][rec.sensor_name] = rec.sensor_value

    return pd.DataFrame(list(grouped.values()), columns=cols)
