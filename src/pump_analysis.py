"""Industrial Pump telemetry loading, analysis, and maintenance integration.

Analyzes simulated centrifugal pump telemetry independently per pump_id while
reusing shared timestamp integrity, data quality, recovery, anomaly detection,
trend dynamics, persistence detection, and deterministic maintenance decisions.
All thresholds and outputs are illustrative simulated aids—not OEM limits or RUL.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.anomaly_detection import detect_percentage_anomaly
from src.asset_registry import (
    PUMP_SPEC,
    _normalize_id_value,
    normalize_asset_id_frame,
    resolve_asset_id_column,
)
from src.data_quality import assess_asset_data_quality
from src.historical_monitoring import assess_sensor_trend
from src.maintenance_decision import build_maintenance_decision
from src.motor_analysis import (
    apply_latest_validity_overrides,
    extract_spike_positions_by_sensor,
)
from src.persistence_detection import detect_persistent_warning
from src.pump_statistics import calculate_pump_statistics_from_df
from src.timestamp_utils import prepare_chronological_records
from src.trend_detection import analyze_channel_dynamics

PUMP_REQUIRED_COLUMNS: tuple[str, ...] = ("timestamp", "pump_id") + PUMP_SPEC.sensor_channels

PUMP_ANALYSIS_DISCLAIMER = (
    "Simulated telemetry analysis using illustrative thresholds only; "
    "never calibrated OEM limits, NPSH curves, or failure-probability predictions."
)


def load_pump_sensor_data(
    file_path: str | Path,
    strict: bool = True,
) -> pd.DataFrame:
    """Load, validate required schema, and optionally coerce/sort pump telemetry CSV."""
    df = pd.read_csv(file_path)
    missing_cols = [
        col for col in ("timestamp", *PUMP_SPEC.sensor_channels) if col not in df.columns
    ]
    has_native_id = PUMP_SPEC.id_column in df.columns
    has_alias_id = "asset_id" in df.columns
    if not has_native_id and not has_alias_id:
        missing_cols.insert(1 if "timestamp" not in missing_cols else 2, PUMP_SPEC.id_column)
    if missing_cols:
        raise ValueError(f"Missing required pump telemetry columns: {missing_cols}")

    if has_native_id and has_alias_id:
        for native_val, alias_val in zip(df[PUMP_SPEC.id_column].tolist(), df["asset_id"].tolist()):
            if _normalize_id_value(native_val) != _normalize_id_value(alias_val):
                raise ValueError(
                    f"Conflicting '{PUMP_SPEC.id_column}' and 'asset_id' values in pump telemetry CSV."
                )

    if not strict:
        return normalize_asset_id_frame(df, "pump")

    work = df.copy()
    try:
        work["timestamp"] = pd.to_datetime(work["timestamp"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Failed to parse pump 'timestamp' column: {exc}") from exc
    if work["timestamp"].isna().any():
        raise ValueError("Pump 'timestamp' column contains missing or invalid dates.")

    id_col = resolve_asset_id_column(work, "pump")
    normalized_ids = [_normalize_id_value(v) for v in work[id_col].tolist()]
    if any(v is None for v in normalized_ids):
        raise ValueError(f"Pump '{id_col}' column contains missing or blank identifiers.")
    work[id_col] = normalized_ids

    for col in PUMP_SPEC.sensor_channels:
        try:
            work[col] = pd.to_numeric(work[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Failed to convert pump column '{col}' to numeric: {exc}") from exc
        if work[col].isna().any():
            raise ValueError(f"Pump column '{col}' contains missing or non-numeric values.")

    work = work.sort_values(by=[id_col, "timestamp"]).reset_index(drop=True)
    return normalize_asset_id_frame(work, "pump")


def _derive_overall_status(sensor_results: dict[str, str], data_quality: dict[str, Any]) -> str:
    """Derive deterministic pump overall_status from per-channel classifications."""
    if not isinstance(data_quality, dict):
        return "Insufficient Data"
    ti = data_quality.get("timestamp_integrity")
    if isinstance(ti, dict) and ti.get("integrity_passed") is False:
        return "Insufficient Data"

    statuses = list(sensor_results.values())
    if not statuses or any(
        st in {"Insufficient Data", "Zero Baseline", "Conflicting Duplicate"} for st in statuses
    ):
        return "Insufficient Data"

    anomaly_count = sum(1 for st in statuses if st == "Anomaly Detected")
    if anomaly_count >= 2:
        return "Critical"
    if anomaly_count == 1:
        return "Warning"
    return "Normal"


def _filter_pump_rows(df: pd.DataFrame, pump_id: str) -> pd.DataFrame:
    """Return isolated rows matching pump_id without mutating df."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=df.columns if isinstance(df, pd.DataFrame) else None)
    id_col = resolve_asset_id_column(df, "pump")
    if id_col not in df.columns:
        return pd.DataFrame(columns=df.columns)
    target = str(pump_id).strip()
    mask = df[id_col].notna() & (df[id_col].astype(str).str.strip() == target)
    return df[mask].copy()


def _resolve_pump_id(df: pd.DataFrame, pump_id: str | None) -> str:
    """Resolve explicit or single-pump identifier without inventing a fake ID."""
    norm_arg = _normalize_id_value(pump_id)
    if norm_arg is not None:
        return norm_arg
    if isinstance(df, pd.DataFrame) and not df.empty:
        id_col = resolve_asset_id_column(df, "pump")
        if id_col in df.columns:
            for val in df[id_col].tolist():
                norm_val = _normalize_id_value(val)
                if norm_val is not None:
                    return norm_val
    return "Unknown Pump"


def _extract_pump_ordered_channel_series(
    pump_df: pd.DataFrame,
    sensor_name: str,
    plausibility_bounds: tuple[float, float] | None = None,
    source_timezone: str | None = None,
    exclude_prior_spike_positions: set[int] | None = None,
    prepared_records: dict[str, Any] | None = None,
) -> tuple[list[float], bool]:
    """Extract chronologically ordered valid finite readings for one pump channel."""
    if not isinstance(pump_df, pd.DataFrame) or pump_df.empty or sensor_name not in pump_df.columns:
        return [], False
    if "timestamp" not in pump_df.columns:
        return [], False

    prep = (
        prepared_records
        if prepared_records is not None
        else prepare_chronological_records(
            pump_df,
            numeric_columns=PUMP_SPEC.sensor_channels,
            source_timezone=source_timezone,
        )
    )
    ts_meta = prep.get("timestamp_meta") if isinstance(prep, dict) else None
    ordered_records = prep.get("ordered_records") if isinstance(prep, dict) else None
    if not isinstance(ts_meta, dict) or ts_meta.get("integrity_passed") is not True or not ordered_records:
        return [], False

    latest_rec = ordered_records[-1]
    latest_val = latest_rec["sensors"].get(sensor_name)
    latest_is_valid = (
        latest_val is not None
        and not latest_rec.get("is_conflicting", False)
        and (
            plausibility_bounds is None
            or (plausibility_bounds[0] <= latest_val <= plausibility_bounds[1])
        )
    )

    excluded = {
        pos for pos in (exclude_prior_spike_positions or ())
        if isinstance(pos, int) and not isinstance(pos, bool)
    }

    readings: list[float] = []
    for rec in ordered_records[:-1]:
        if rec.get("row_position") in excluded:
            continue
        val = rec["sensors"].get(sensor_name)
        if val is None or rec.get("is_conflicting", False):
            continue
        if plausibility_bounds is not None and not (plausibility_bounds[0] <= val <= plausibility_bounds[1]):
            continue
        readings.append(val)

    if latest_is_valid:
        readings.append(latest_val)

    return readings, latest_is_valid


def analyze_single_pump(
    pump_df: pd.DataFrame,
    pump_id: str | None = None,
    config: dict[str, Any] | None = None,
    reference_time: Any = None,
) -> dict[str, Any]:
    """Run full deterministic quality, anomaly, trend, persistence, and decision analysis for one pump."""
    resolved_id = _resolve_pump_id(pump_df, pump_id)
    sub = _filter_pump_rows(pump_df, resolved_id) if resolved_id != "Unknown Pump" else pd.DataFrame()

    data_quality = assess_asset_data_quality(
        sub,
        asset_type="pump",
        asset_id=resolved_id,
        config=config,
        reference_time=reference_time,
    )
    ti = dict(data_quality.get("timestamp_integrity", {}))
    source_tz = config.get("source_timezone") if isinstance(config, dict) else None
    spike_positions = extract_spike_positions_by_sensor(data_quality)

    limits = data_quality.get("plausibility_limits", dict(PUMP_SPEC.plausibility_limits))
    thresholds = dict(PUMP_SPEC.deviation_thresholds_pct)
    if isinstance(config, dict) and isinstance(config.get("deviation_thresholds_pct"), dict):
        thresholds.update(config["deviation_thresholds_pct"])

    raw_sensor_results: dict[str, str] = {}
    latest_valid_by_sensor: dict[str, bool] = {}
    trend_results: dict[str, dict[str, Any]] = {}
    sensor_persistence: dict[str, dict[str, Any]] = {}
    anomaly_counts_by_sensor: dict[str, int] = {}
    persistent_sensors: list[str] = []

    prep = (
        prepare_chronological_records(
            sub,
            numeric_columns=PUMP_SPEC.sensor_channels,
            source_timezone=source_tz,
        )
        if isinstance(sub, pd.DataFrame) and not sub.empty and "timestamp" in sub.columns
        else None
    )
    ordered_records = prep.get("ordered_records", []) if isinstance(prep, dict) else []
    integrity_ok = bool(ti.get("integrity_passed") is True and ordered_records)

    for ch in PUMP_SPEC.sensor_channels:
        ordered_readings, latest_valid = _extract_pump_ordered_channel_series(
            sub,
            ch,
            plausibility_bounds=limits.get(ch),
            source_timezone=source_tz,
            exclude_prior_spike_positions=spike_positions.get(ch),
            prepared_records=prep,
        )
        latest_valid_by_sensor[ch] = latest_valid
        raw_sensor_results[ch] = detect_percentage_anomaly(ordered_readings, thresholds[ch])

        if integrity_ok:
            chrono_vals: list[float] = []
            chrono_timestamps: list[Any] = []
            for rec in ordered_records:
                if rec.get("is_conflicting", False):
                    continue
                val = rec["sensors"].get(ch)
                if val is not None:
                    chrono_vals.append(val)
                    chrono_timestamps.append(rec["timestamp"])
            trend_summary = assess_sensor_trend(
                chrono_vals,
                ch,
                plausibility_limits=limits,
            )
            dyn_summary = analyze_channel_dynamics(chrono_vals, timestamps=chrono_timestamps)
        else:
            trend_summary = assess_sensor_trend([], ch, plausibility_limits=limits)
            dyn_summary = analyze_channel_dynamics([], timestamps=None)

        trend_results[ch] = {**trend_summary, "dynamics": dyn_summary}

        # Chronological per-step status scan for persistence detection
        step_statuses: list[str] = []
        valid_prefix: list[float] = []
        bounds = limits.get(ch)
        if integrity_ok:
            for rec in ordered_records:
                if rec.get("is_conflicting", False):
                    step_statuses.append("Conflicting Duplicate")
                    continue
                num = rec["sensors"].get(ch)
                if num is None or (bounds is not None and (num < bounds[0] or num > bounds[1])):
                    step_statuses.append("Insufficient Data")
                    continue
                valid_prefix.append(num)
                step_statuses.append(detect_percentage_anomaly(valid_prefix, thresholds[ch]))

        anomaly_count = sum(1 for st in step_statuses if st == "Anomaly Detected")
        anomaly_counts_by_sensor[ch] = anomaly_count
        pers_verdict = detect_persistent_warning(step_statuses, required_count=3)
        is_pers = pers_verdict == "Persistent Warning"
        if is_pers:
            persistent_sensors.append(ch)
        sensor_persistence[ch] = {
            "status": pers_verdict,
            "is_persistent": is_pers,
            "required_count": 3,
            "anomaly_count": anomaly_count,
        }

    sensor_results = apply_latest_validity_overrides(
        raw_sensor_results,
        latest_valid_by_sensor,
        data_quality=data_quality,
    )
    overall_status = _derive_overall_status(sensor_results, data_quality)
    has_persistent_warning = bool(persistent_sensors)
    persistence_results = {
        "pump_id": resolved_id,
        "asset_id": resolved_id,
        "required_count": 3,
        "has_persistent_warning": has_persistent_warning,
        "overall_persistence_status": (
            "Persistent Warning" if has_persistent_warning else "No Persistent Warning"
        ),
        "persistent_sensors": persistent_sensors,
        "sensor_persistence": sensor_persistence,
    }

    statistics = calculate_pump_statistics_from_df(sub).get(resolved_id, {})
    analysis_payload = {
        "asset_type": "pump",
        "asset_id": resolved_id,
        "pump_id": resolved_id,
        "overall_status": overall_status,
        "reading_count": len(sub),
        "sensor_results": sensor_results,
        "data_quality": data_quality,
        "timestamp_integrity": ti,
    }
    history_payload = {
        "asset_id": resolved_id,
        "motor_id": resolved_id,
        "reading_count": len(sub),
        "total_anomalies": sum(anomaly_counts_by_sensor.values()),
        "anomaly_counts_by_sensor": anomaly_counts_by_sensor,
        "sensor_trends": {ch: trend_results[ch] for ch in PUMP_SPEC.sensor_channels},
        "timestamp_integrity": ti,
    }
    dynamics_payload = {
        "asset_id": resolved_id,
        "reading_count": len(sub),
        "channel_dynamics": {
            ch: trend_results[ch]["dynamics"] for ch in PUMP_SPEC.sensor_channels
        },
    }

    maintenance_decision = build_maintenance_decision(
        motor_analysis=analysis_payload,
        history=history_payload,
        trend_dynamics=dynamics_payload,
        persistence=persistence_results,
        data_quality=data_quality,
        asset_type="pump",
        expected_sensors=PUMP_SPEC.sensor_channels,
    )

    return {
        "asset_type": "pump",
        "asset_id": resolved_id,
        "pump_id": resolved_id,
        "overall_status": overall_status,
        "sensor_results": sensor_results,
        "statistics": statistics,
        "data_quality": data_quality,
        "timestamp_integrity": ti,
        "trend_results": trend_results,
        "persistence_results": persistence_results,
        "maintenance_decision": maintenance_decision,
        "disclaimer": PUMP_ANALYSIS_DISCLAIMER,
    }


def analyze_pump_fleet(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    reference_time: Any = None,
) -> dict[str, dict[str, Any]]:
    """Independently analyze every non-blank pump_id present in df."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {}
    id_col = resolve_asset_id_column(df, "pump")
    if id_col not in df.columns:
        return {}

    pump_ids = sorted(
        {
            norm_id
            for norm_id in (_normalize_id_value(pid) for pid in df[id_col].tolist())
            if norm_id is not None
        }
    )
    return {
        pid: analyze_single_pump(df, pump_id=pid, config=config, reference_time=reference_time)
        for pid in pump_ids
    }
