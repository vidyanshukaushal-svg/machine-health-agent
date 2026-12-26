"""CSV-to-canonical NormalizedTelemetryRecord conversion layer (Phase 2H Stage 2).

Supports built-in simulated CSV datasets and validated user-uploaded CSV
results from `src/telemetry_ingestion.py` without duplicating validation logic
or bypassing unit/approval gates.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
from typing import Any

import pandas as pd

from src.connectivity.models import (
    AssetSensorMapping,
    NormalizedTelemetryRecord,
    TelemetryProvenance,
    classify_provenance_simulation,
)
from src.data_quality import _is_missing_value, _parse_timestamp_value
from src.timestamp_utils import resolve_source_timezone

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def normalize_csv_dataframe(
    df: pd.DataFrame,
    *,
    asset_type: str,
    source_provenance: TelemetryProvenance | str,
    source_endpoint_id: str,
    dataset_fingerprint: str,
    unit_verified: bool = False,
    received_at: datetime | None = None,
    connection_id: str | None = None,
    source_timezone: str | None = None,
) -> list[NormalizedTelemetryRecord]:
    """Convert an asset-schema CSV DataFrame into canonical NormalizedTelemetryRecords."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint.strip():
        raise ValueError("dataset_fingerprint must be a non-empty string.")

    tz_obj, invalid_tz = resolve_source_timezone(source_timezone)
    if invalid_tz:
        raise ValueError(f"Invalid source_timezone: '{source_timezone}'.")

    from src.asset_registry import get_asset_spec, resolve_asset_id_column
    from src.connectivity.normalizer import normalize_protocol_reading

    prov, _ = classify_provenance_simulation(source_provenance)
    spec = get_asset_spec(asset_type)
    id_col = resolve_asset_id_column(df, spec.asset_type)
    if df.empty:
        return []
    if id_col not in df.columns:
        raise ValueError(f"Missing required asset ID column '{id_col}' for '{spec.asset_type}'.")
    if "timestamp" not in df.columns:
        raise ValueError("Missing required 'timestamp' column.")

    recv_dt = received_at or datetime.now(timezone.utc)
    if recv_dt.tzinfo is None:
        recv_dt = recv_dt.replace(tzinfo=timezone.utc)

    records: list[NormalizedTelemetryRecord] = []
    for row_idx, (_, row) in enumerate(df.iterrows()):
        raw_id = row.get(id_col)
        asset_id = "" if _is_missing_value(raw_id) else str(raw_id).strip()
        raw_ts = row.get("timestamp")
        ts_arg = None if _is_missing_value(raw_ts) else str(raw_ts).strip()

        # Optional explicit timezone localization for naive CSV timestamps (never assume UTC)
        localized_utc_iso: str | None = None
        localized_status: str | None = None
        extra_issue: str | None = None
        if tz_obj is not None and ts_arg is not None:
            parsed_ts = _parse_timestamp_value(ts_arg)
            if parsed_ts is not None and not pd.isna(parsed_ts):
                ts_py = parsed_ts.to_pydatetime()
                if ts_py.tzinfo is None or ts_py.utcoffset() is None:
                    try:
                        loc = pd.Timestamp(ts_py).tz_localize(tz_obj, ambiguous="NaT", nonexistent="NaT")
                    except (TypeError, ValueError):
                        loc = pd.NaT
                    if pd.isna(loc):
                        localized_status = "ambiguous_or_nonexistent_dst"
                        extra_issue = "ambiguous_or_nonexistent_dst_timestamp"
                    else:
                        localized_utc_iso = loc.tz_convert(timezone.utc).isoformat()
                        localized_status = "localized_from_user_timezone"

        for ch in spec.sensor_channels:
            if ch not in df.columns:
                continue
            mapping = AssetSensorMapping(
                source_key=f"csv:{spec.asset_type}:{ch}",
                asset_type=spec.asset_type,
                asset_id=asset_id,
                sensor_name=ch,
                expected_unit=spec.channel_units[ch],
            )
            msg_id = f"csv:{dataset_fingerprint.strip()}:row:{row_idx}:{ch}"
            rec = normalize_protocol_reading(
                mapping=mapping,
                raw_value=row.get(ch),
                source_timestamp=ts_arg,
                source_protocol="csv",
                source_endpoint_id=source_endpoint_id,
                source_quality="Good",
                raw_unit=spec.channel_units[ch] if unit_verified else None,
                message_id=msg_id,
                received_at=recv_dt,
                stale_threshold_sec=float("inf"),
                source_provenance=prov,
                unit_verified=bool(unit_verified),
                connection_id=connection_id,
            )
            if localized_status == "localized_from_user_timezone" and localized_utc_iso is not None:
                rec = NormalizedTelemetryRecord(
                    asset_type=rec.asset_type,
                    asset_id=rec.asset_id,
                    sensor_name=rec.sensor_name,
                    sensor_value=rec.sensor_value,
                    expected_unit=rec.expected_unit,
                    source_timestamp=rec.source_timestamp,
                    received_timestamp=rec.received_timestamp,
                    source_protocol=rec.source_protocol,
                    source_endpoint_id=rec.source_endpoint_id,
                    source_quality=rec.source_quality,
                    message_id=rec.message_id,
                    is_valid=rec.is_valid,
                    is_stale=rec.is_stale,
                    is_trusted=rec.is_trusted,
                    validation_issues=rec.validation_issues,
                    raw_unit=rec.raw_unit,
                    metadata=(*rec.metadata, ("source_timezone", str(source_timezone).strip())),
                    source_provenance=rec.source_provenance,
                    is_simulated=rec.is_simulated,
                    unit_verified=rec.unit_verified,
                    source_timestamp_utc=localized_utc_iso,
                    timezone_status="localized_from_user_timezone",
                    connection_id=rec.connection_id,
                )
            elif localized_status == "ambiguous_or_nonexistent_dst" and extra_issue is not None:
                rec = NormalizedTelemetryRecord(
                    asset_type=rec.asset_type,
                    asset_id=rec.asset_id,
                    sensor_name=rec.sensor_name,
                    sensor_value=rec.sensor_value,
                    expected_unit=rec.expected_unit,
                    source_timestamp=rec.source_timestamp,
                    received_timestamp=rec.received_timestamp,
                    source_protocol=rec.source_protocol,
                    source_endpoint_id=rec.source_endpoint_id,
                    source_quality=rec.source_quality,
                    message_id=rec.message_id,
                    is_valid=False,
                    is_stale=rec.is_stale,
                    is_trusted=False,
                    validation_issues=(*rec.validation_issues, extra_issue),
                    raw_unit=rec.raw_unit,
                    metadata=(*rec.metadata, ("source_timezone", str(source_timezone).strip())),
                    source_provenance=rec.source_provenance,
                    is_simulated=rec.is_simulated,
                    unit_verified=rec.unit_verified,
                    source_timestamp_utc=None,
                    timezone_status="ambiguous_or_nonexistent_dst",
                    connection_id=rec.connection_id,
                )
            records.append(rec)

    return records


def load_builtin_csv_as_records(
    asset_type: str,
    *,
    csv_path: Path | str | None = None,
    received_at: datetime | None = None,
    source_timezone: str | None = None,
) -> list[NormalizedTelemetryRecord]:
    """Load a built-in simulated motor or pump CSV into canonical simulated records."""
    from src.asset_registry import get_asset_spec

    spec = get_asset_spec(asset_type)
    target_path = Path(csv_path) if csv_path is not None else (PROJECT_ROOT / spec.default_data_path)
    if not target_path.exists():
        raise FileNotFoundError(f"Built-in CSV dataset not found: {target_path}")

    raw_bytes = target_path.read_bytes()
    fp = hashlib.sha256(raw_bytes + f"|{spec.asset_type}".encode("utf-8")).hexdigest()[:16]
    df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, keep_default_na=False)

    return normalize_csv_dataframe(
        df,
        asset_type=spec.asset_type,
        source_provenance=TelemetryProvenance.SIMULATED_CSV,
        source_endpoint_id=f"builtin:{spec.default_data_path}",
        dataset_fingerprint=fp,
        unit_verified=True,
        received_at=received_at,
        source_timezone=source_timezone,
    )


def normalize_uploaded_csv_result(
    ingestion_result: dict[str, Any],
    *,
    units_confirmed: bool = False,
    received_at: datetime | None = None,
    source_timezone: str | None = None,
) -> list[NormalizedTelemetryRecord]:
    """Convert a validated `inspect_uploaded_telemetry_csv` result into USER_CSV records."""
    if not isinstance(ingestion_result, dict) or not ingestion_result.get("is_valid"):
        raise ValueError("Cannot normalize an invalid or missing CSV ingestion result.")

    working_df = ingestion_result.get("working_df")
    if not isinstance(working_df, pd.DataFrame):
        raise ValueError("CSV ingestion result is missing 'working_df'.")

    prov = ingestion_result.get("provenance") if isinstance(ingestion_result.get("provenance"), dict) else {}
    fp = str(prov.get("fingerprint") or "").strip()
    if not fp:
        raise ValueError("CSV ingestion result provenance is missing 'fingerprint'.")

    filename = str(prov.get("filename") or "uploaded.csv").strip()
    effective_units_confirmed = bool(units_confirmed) or bool(prov.get("confirmed_units", False))

    return normalize_csv_dataframe(
        working_df,
        asset_type=str(ingestion_result["asset_type"]),
        source_provenance=TelemetryProvenance.USER_CSV,
        source_endpoint_id=f"upload:{filename}",
        dataset_fingerprint=fp,
        unit_verified=effective_units_confirmed,
        received_at=received_at,
        source_timezone=source_timezone,
    )
