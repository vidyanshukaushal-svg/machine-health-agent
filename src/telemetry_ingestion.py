"""External Industrial Telemetry Ingestion Foundation (Phase 2E).

Provides non-destructive, in-memory CSV validation, schema & unit verification,
timestamp-format and timezone inspection, data-provenance tracking, and explicit
human-approval gating before handing telemetry to existing motor or pump engines.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.asset_registry import AssetSpec, get_asset_spec
from src.data_audit import (
    ALLOWED_EXTENSIONS,
    MAX_AUDIT_ROWS,
    MAX_UPLOAD_BYTES,
    _decode_uploaded_bytes,
    _detect_csv_delimiter,
    _normalize_header_token,
    _read_bytes_payload,
    sanitize_filename,
)
from src.data_quality import (
    _is_missing_value,
    _parse_finite_float,
    assess_asset_data_quality,
    get_default_quality_config,
)
from src.historical_monitoring import analyze_motor_history
from src.maintenance_decision import build_maintenance_decision
from src.motor_analysis import analyze_motor_with_quality
from src.motor_statistics import calculate_motor_statistics_from_df
from src.pump_analysis import analyze_pump_fleet
from src.pump_statistics import (
    calculate_pump_statistics_from_df,
    calculate_pump_statistics_table_from_df,
)
from src.timestamp_utils import prepare_chronological_records

_TZ_OFFSET_RE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?")
_SLASH_DATE_RE = re.compile(r"^\d{1,4}/\d{1,2}/\d{1,4}")
_EUROPEAN_DOT_RE = re.compile(r"^\d{1,2}\.\d{1,2}\.\d{2,4}")


def _classify_timestamp_format(raw_ts: str) -> str:
    """Classify a raw timestamp string into a coarse format family."""
    text = raw_ts.strip()
    if not text:
        return "empty"
    if _ISO_DATE_RE.match(text):
        return "iso8601_tz" if _TZ_OFFSET_RE.search(text) else "iso8601_naive"
    if _SLASH_DATE_RE.match(text):
        return "slash_date"
    if _EUROPEAN_DOT_RE.match(text):
        return "dot_date"
    return "other"


def _inspect_timestamps(
    df: pd.DataFrame,
    timestamp_col: str,
    sensor_channels: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Inspect raw timestamp formats, timezone presence, and canonical integrity."""
    if timestamp_col not in df.columns or df.empty:
        return {
            "total_rows": int(len(df)),
            "valid_count": 0,
            "invalid_count": 0,
            "missing_count": int(len(df)),
            "format_families": [],
            "mixed_formats_detected": False,
            "timezone_info": {
                "has_timezone_aware": False,
                "has_timezone_naive": False,
                "has_mixed_timezone": False,
                "summary": "No timestamp column or empty dataset.",
            },
            "timestamp_range": None,
            "integrity_passed": False,
            "integrity_meta": {},
        }

    raw_values = [str(v).strip() for v in df[timestamp_col].tolist()]
    format_families: set[str] = set()
    missing_count = 0
    tz_aware_count = 0
    tz_naive_count = 0

    for val in raw_values:
        if _is_missing_value(val):
            missing_count += 1
            continue
        fam = _classify_timestamp_format(val)
        format_families.add(fam)
        if _TZ_OFFSET_RE.search(val):
            tz_aware_count += 1
        else:
            tz_naive_count += 1

    prep = prepare_chronological_records(df, numeric_columns=tuple(sensor_channels))
    meta = prep.get("timestamp_meta", {}) if isinstance(prep, dict) else {}
    ordered_records = prep.get("ordered_records", []) if isinstance(prep, dict) else []

    valid_timestamps: list[pd.Timestamp] = [
        rec["timestamp"]
        for rec in ordered_records
        if isinstance(rec, dict) and pd.notna(rec.get("timestamp"))
    ]
    valid_count = int(meta.get("valid_count", len(valid_timestamps)))
    invalid_count = max(0, len(raw_values) - missing_count - valid_count)
    ts_range = None
    if valid_timestamps:
        ts_range = {
            "min": str(min(valid_timestamps)),
            "max": str(max(valid_timestamps)),
        }

    has_mixed_tz = bool(meta.get("has_mixed_tz", False)) or (
        tz_aware_count > 0 and tz_naive_count > 0
    )
    mixed_formats = len(format_families - {"empty"}) > 1

    if has_mixed_tz:
        tz_summary = "Mixed timezone-aware and timezone-naive timestamps detected."
    elif tz_aware_count > 0:
        tz_summary = f"Timezone-aware timestamps ({tz_aware_count} rows)."
    elif tz_naive_count > 0:
        tz_summary = f"Timezone-naive timestamps ({tz_naive_count} rows); source timezone unverified."
    else:
        tz_summary = "No valid timestamps detected."

    return {
        "total_rows": int(len(df)),
        "valid_count": valid_count,
        "invalid_count": int(invalid_count),
        "missing_count": int(missing_count),
        "format_families": sorted(format_families - {"empty"}),
        "mixed_formats_detected": bool(mixed_formats),
        "timezone_info": {
            "has_timezone_aware": tz_aware_count > 0,
            "has_timezone_naive": tz_naive_count > 0,
            "has_mixed_timezone": has_mixed_tz,
            "summary": tz_summary,
        },
        "timestamp_range": ts_range,
        "integrity_passed": bool(meta.get("integrity_passed", False)) and not mixed_formats,
        "integrity_meta": meta,
    }


def _normalize_asset_headers(
    original_columns: list[str],
    spec: AssetSpec,
) -> dict[str, Any]:
    """Normalize whitespace/case on headers matching registered asset columns only.

    Unexpected columns are preserved verbatim and never mapped onto sensor channels.
    """
    required_cols = ["timestamp", spec.id_column, *spec.sensor_channels]
    token_to_canonical = {_normalize_header_token(col): col for col in required_cols}

    resolved_columns: list[str] = []
    header_mapping: dict[str, str] = {}
    canonical_sources: dict[str, str] = {}
    seen_extra: dict[str, str] = {}

    for orig_col in original_columns:
        orig_text = str(orig_col)
        token = _normalize_header_token(orig_text)
        canonical = token_to_canonical.get(token)

        if canonical is not None:
            if canonical in canonical_sources:
                prev_col = canonical_sources[canonical]
                return {
                    "is_valid": False,
                    "error": (
                        f"Ambiguous CSV headers: columns '{prev_col}' and '{orig_text}' "
                        f"both resolve to required field '{canonical}'."
                    ),
                    "normalized_columns": None,
                    "header_mapping": {},
                    "normalization_performed": False,
                }
            canonical_sources[canonical] = orig_text
            resolved_columns.append(canonical)
            header_mapping[orig_text] = canonical
            continue

        stripped_extra = orig_text.strip() or orig_text
        if stripped_extra in seen_extra:
            prev_extra = seen_extra[stripped_extra]
            return {
                "is_valid": False,
                "error": (
                    f"Duplicate CSV header detected: columns '{prev_extra}' and '{orig_text}' "
                    f"both normalize to '{stripped_extra}'."
                ),
                "normalized_columns": None,
                "header_mapping": {},
                "normalization_performed": False,
            }
        seen_extra[stripped_extra] = orig_text
        resolved_columns.append(stripped_extra)
        header_mapping[orig_text] = stripped_extra

    norm_performed = any(
        str(o) != str(n) for o, n in zip(original_columns, resolved_columns)
    )
    return {
        "is_valid": True,
        "error": None,
        "normalized_columns": resolved_columns,
        "header_mapping": header_mapping,
        "normalization_performed": norm_performed,
    }


def _detect_unit_documentation(
    df: pd.DataFrame,
    spec: AssetSpec,
) -> dict[str, Any]:
    """Check whether source CSV documents expected sensor units explicitly."""
    expected_units = dict(spec.channel_units)
    # Without explicit standardized unit metadata in the CSV, units are unverified.
    lower_cols = {str(c).strip().lower() for c in df.columns}
    has_unit_columns = any(c in lower_cols for c in ("unit", "units"))
    return {
        "expected_units": expected_units,
        "units_verified_in_source": False,
        "has_unit_column_hint": has_unit_columns,
        "status_label": (
            "Unverified — unit column present in CSV, manual confirmation still required"
            if has_unit_columns
            else "Unverified — no unit metadata in CSV; user confirmation required"
        ),
    }


def inspect_uploaded_telemetry_csv(
    file_bytes: bytes | bytearray | memoryview,
    filename: str,
    asset_type: str,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_rows: int = MAX_AUDIT_ROWS,
    quality_config: dict[str, Any] | None = None,
    reference_time: Any = None,
) -> dict[str, Any]:
    """Validate and preview an uploaded external CSV strictly in memory without altering data."""
    spec = get_asset_spec(asset_type)
    timestamp_col = "timestamp"
    required_columns = [timestamp_col, spec.id_column, *spec.sensor_channels]
    safe_name = sanitize_filename(filename)
    import_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def _fail(
        error_msg: str,
        *,
        warnings: list[str] | None = None,
        size_bytes: int = 0,
        encoding: str | None = None,
        delimiter: str | None = None,
        raw_cols: list[str] | None = None,
        normalized_cols: list[str] | None = None,
        raw_df: pd.DataFrame | None = None,
        missing_cols: list[str] | None = None,
        unexpected_cols: list[str] | None = None,
    ) -> dict[str, Any]:
        fp = hashlib.sha256(
            f"{spec.asset_type}:{safe_name}:{size_bytes}:{error_msg}".encode("utf-8", errors="ignore")
        ).hexdigest()[:16]
        return {
            "is_valid": False,
            "errors": [error_msg],
            "warnings": list(warnings or []),
            "asset_type": spec.asset_type,
            "asset_display_name": spec.display_name,
            "schema": {
                "detected_columns": list(raw_cols or []),
                "normalized_columns": list(normalized_cols or raw_cols or []),
                "required_columns": required_columns,
                "missing_columns": list(missing_cols or []),
                "unexpected_columns": list(unexpected_cols or []),
                "encoding": encoding,
                "delimiter": delimiter,
            },
            "preview_df": raw_df.head(10).copy(deep=True) if isinstance(raw_df, pd.DataFrame) else pd.DataFrame(),
            "raw_df": raw_df.copy(deep=True) if isinstance(raw_df, pd.DataFrame) else pd.DataFrame(),
            "working_df": pd.DataFrame(),
            "sensor_availability": {},
            "timestamp_integrity": {},
            "quality_findings": {},
            "duplicate_summary": {"exact_duplicate_rows": 0, "duplicate_id_timestamp_rows": 0},
            "missing_id_count": 0,
            "unit_check": {
                "expected_units": dict(spec.channel_units),
                "units_verified_in_source": False,
                "status_label": "Unverified — validation failed",
            },
            "provenance": {
                "filename": safe_name,
                "asset_type": spec.asset_type,
                "import_timestamp": import_ts,
                "row_count": int(len(raw_df)) if isinstance(raw_df, pd.DataFrame) else 0,
                "equipment_ids": [],
                "confirmed_units": False,
                "expected_units": dict(spec.channel_units),
                "units_verified_in_source": False,
                "timezone_info": {},
                "validation_status": "validation_failed",
                "source_type": "user_provided",
                "is_simulated": False,
                "fingerprint": fp,
            },
        }

    if not safe_name:
        return _fail("No filename provided for uploaded CSV.")

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return _fail(f"Unsupported file type '{ext or 'none'}'. Please upload a .csv file.")

    try:
        raw_bytes = _read_bytes_payload(file_bytes)
    except TypeError as exc:
        return _fail(f"Could not read uploaded payload: {exc}")

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        return _fail("Uploaded CSV file is empty (0 bytes).", size_bytes=0)

    if size_bytes > max_bytes:
        return _fail(
            f"Uploaded file size ({size_bytes:,} bytes) exceeds {max_bytes:,} bytes limit.",
            size_bytes=size_bytes,
        )

    if b"\x00" in raw_bytes:
        return _fail(
            "Uploaded file contains binary NUL bytes and is not a valid text CSV.",
            size_bytes=size_bytes,
        )

    warnings: list[str] = []
    decoded_text, detected_encoding, fallback_used, encoding_notice = _decode_uploaded_bytes(raw_bytes)
    if decoded_text is None:
        return _fail(
            encoding_notice or "Unable to decode uploaded CSV text.",
            size_bytes=size_bytes,
            encoding=detected_encoding,
        )
    if fallback_used and encoding_notice:
        warnings.append(encoding_notice)

    if not decoded_text.strip():
        return _fail(
            "Uploaded CSV file contains only whitespace.",
            warnings=warnings,
            size_bytes=size_bytes,
            encoding=detected_encoding,
        )

    detected_delim, delim_label, delim_error = _detect_csv_delimiter(decoded_text)
    if delim_error is not None:
        return _fail(
            delim_error,
            warnings=warnings,
            size_bytes=size_bytes,
            encoding=detected_encoding,
        )
    if detected_delim != ",":
        warnings.append(f"Detected non-comma CSV delimiter: {delim_label}.")

    try:
        header_line = next(line for line in decoded_text.splitlines() if line.strip())
        raw_header_cols = next(csv.reader([header_line], delimiter=detected_delim))
        original_df = pd.read_csv(
            io.StringIO(decoded_text),
            sep=detected_delim,
            dtype=str,
            keep_default_na=False,
        )
    except (StopIteration, csv.Error, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        return _fail(
            f"Malformed CSV structure: {exc}",
            warnings=warnings,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            delimiter=detected_delim,
        )

    original_df = original_df.reset_index(drop=True)
    header_check = _normalize_asset_headers(raw_header_cols, spec)
    if not header_check["is_valid"]:
        return _fail(
            str(header_check["error"]),
            warnings=warnings,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            delimiter=detected_delim,
            raw_cols=raw_header_cols,
            raw_df=original_df,
        )

    normalized_cols = header_check["normalized_columns"]
    working_df = original_df.copy(deep=True)
    working_df.columns = normalized_cols

    missing_cols = [c for c in required_columns if c not in working_df.columns]
    unexpected_cols = [c for c in working_df.columns if c not in required_columns]

    if missing_cols:
        return _fail(
            f"Missing required {spec.asset_type} CSV columns: {', '.join(missing_cols)}.",
            warnings=warnings,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            delimiter=detected_delim,
            raw_cols=raw_header_cols,
            normalized_cols=normalized_cols,
            raw_df=original_df,
            missing_cols=missing_cols,
            unexpected_cols=unexpected_cols,
        )

    if working_df.empty:
        return _fail(
            "Uploaded CSV contains headers but zero data rows.",
            warnings=warnings,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            delimiter=detected_delim,
            raw_cols=raw_header_cols,
            normalized_cols=normalized_cols,
            raw_df=original_df,
            unexpected_cols=unexpected_cols,
        )

    if len(working_df) > max_rows:
        return _fail(
            f"Uploaded CSV row count ({len(working_df):,}) exceeds {max_rows:,} row limit.",
            warnings=warnings,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            delimiter=detected_delim,
            raw_cols=raw_header_cols,
            normalized_cols=normalized_cols,
            raw_df=original_df,
            unexpected_cols=unexpected_cols,
        )

    if unexpected_cols:
        warnings.append(
            f"Unexpected non-schema columns detected (ignored by analysis, not treated as sensors): {', '.join(unexpected_cols)}."
        )

    # Equipment IDs & missing IDs
    raw_ids = [str(v).strip() for v in working_df[spec.id_column].tolist()]
    missing_id_count = sum(1 for v in raw_ids if _is_missing_value(v))
    equipment_ids = sorted({v for v in raw_ids if not _is_missing_value(v)})
    if missing_id_count > 0:
        warnings.append(f"{missing_id_count} row(s) are missing '{spec.id_column}'.")
    if not equipment_ids:
        warnings.append(f"No non-empty equipment IDs found in '{spec.id_column}'.")

    # Sensor availability & invalid numeric detection (non-destructive)
    sensor_availability: dict[str, dict[str, Any]] = {}
    total_rows = len(working_df)
    for ch in spec.sensor_channels:
        valid_c = 0
        missing_c = 0
        invalid_c = 0
        for val in working_df[ch].tolist():
            if _is_missing_value(val):
                missing_c += 1
            elif _parse_finite_float(val) is not None:
                valid_c += 1
            else:
                invalid_c += 1
        avail_pct = round((valid_c / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        sensor_availability[ch] = {
            "unit": spec.channel_units.get(ch, ""),
            "valid_count": valid_c,
            "missing_count": missing_c,
            "invalid_numeric_count": invalid_c,
            "total_rows": total_rows,
            "availability_pct": avail_pct,
        }
        if invalid_c > 0:
            warnings.append(f"Channel '{ch}' contains {invalid_c} invalid non-numeric value(s).")
        if missing_c > 0:
            warnings.append(f"Channel '{ch}' is missing {missing_c} observation(s).")

    # Duplicate detection
    exact_dup_count = int(working_df.duplicated(keep="first").sum())
    id_ts_dup_count = int(
        working_df.duplicated(subset=[spec.id_column, timestamp_col], keep="first").sum()
    )
    if exact_dup_count > 0:
        warnings.append(f"Detected {exact_dup_count} exact duplicate row(s).")
    if id_ts_dup_count > exact_dup_count:
        warnings.append(
            f"Detected {id_ts_dup_count} duplicate ({spec.id_column}, {timestamp_col}) record(s)."
        )

    # Timestamp format, timezone & canonical integrity
    ts_info = _inspect_timestamps(working_df, timestamp_col, sensor_channels=spec.sensor_channels)
    if ts_info["invalid_count"] > 0 or ts_info["missing_count"] > 0:
        warnings.append(
            f"Timestamp check: {ts_info['invalid_count']} invalid and {ts_info['missing_count']} missing timestamp(s)."
        )
    if ts_info["mixed_formats_detected"]:
        warnings.append(
            f"Mixed timestamp formats detected: {', '.join(ts_info['format_families'])}."
        )
    if ts_info["timezone_info"].get("has_mixed_timezone"):
        warnings.append("Mixed timezone-aware and timezone-naive timestamps detected.")

    # Initial non-destructive data-quality assessment across the uploaded frame
    effective_cfg = quality_config if isinstance(quality_config, dict) else get_default_quality_config()
    quality_findings = assess_asset_data_quality(
        working_df,
        asset_type=spec.asset_type,
        config=effective_cfg,
        reference_time=reference_time,
    )

    unit_check = _detect_unit_documentation(working_df, spec)
    fp = hashlib.sha256(
        raw_bytes + f"|{spec.asset_type}|{safe_name}".encode("utf-8")
    ).hexdigest()[:16]

    return {
        "is_valid": True,
        "errors": [],
        "warnings": warnings,
        "asset_type": spec.asset_type,
        "asset_display_name": spec.display_name,
        "schema": {
            "detected_columns": raw_header_cols,
            "normalized_columns": normalized_cols,
            "required_columns": required_columns,
            "missing_columns": [],
            "unexpected_columns": unexpected_cols,
            "header_normalization_performed": header_check["normalization_performed"],
            "header_mapping": header_check["header_mapping"],
            "encoding": detected_encoding,
            "delimiter": detected_delim,
        },
        "preview_df": original_df.head(10).copy(deep=True),
        "raw_df": original_df.copy(deep=True),
        "working_df": working_df,
        "sensor_availability": sensor_availability,
        "timestamp_integrity": ts_info,
        "quality_findings": quality_findings,
        "duplicate_summary": {
            "exact_duplicate_rows": exact_dup_count,
            "duplicate_id_timestamp_rows": id_ts_dup_count,
        },
        "missing_id_count": missing_id_count,
        "unit_check": unit_check,
        "provenance": {
            "filename": safe_name,
            "asset_type": spec.asset_type,
            "import_timestamp": import_ts,
            "row_count": total_rows,
            "equipment_ids": equipment_ids,
            "confirmed_units": False,
            "expected_units": dict(spec.channel_units),
            "units_verified_in_source": unit_check["units_verified_in_source"],
            "timezone_info": ts_info["timezone_info"],
            "validation_status": "valid_structure",
            "source_type": "user_provided",
            "is_simulated": False,
            "fingerprint": fp,
        },
    }


def approve_and_analyze_uploaded_telemetry(
    ingestion_result: dict[str, Any],
    *,
    units_confirmed: bool,
    analysis_approved: bool,
) -> dict[str, Any]:
    """Run existing motor or pump analysis ONLY after unit confirmation and explicit approval."""
    if not isinstance(ingestion_result, dict) or not ingestion_result.get("is_valid"):
        raise ValueError("Cannot analyze invalid or missing CSV ingestion result.")
    if not units_confirmed:
        raise ValueError("Unit confirmation is required before analyzing uploaded telemetry.")
    if not analysis_approved:
        raise ValueError("Explicit user approval is required before running telemetry analysis.")

    spec = get_asset_spec(ingestion_result["asset_type"])
    working_df = ingestion_result["working_df"].copy(deep=True)
    provenance = dict(ingestion_result["provenance"])
    provenance["confirmed_units"] = True
    provenance["validation_status"] = "approved_for_analysis"

    dataset_label = f"User-Provided CSV: {provenance['filename']}"

    if spec.asset_type == "pump":
        pump_analyses = analyze_pump_fleet(working_df)
        pump_stats = calculate_pump_statistics_from_df(working_df)
        stats_table = calculate_pump_statistics_table_from_df(working_df)
        return {
            "asset_type": "pump",
            "error": None,
            "source_df": working_df,
            "pump_ids": sorted(pump_analyses.keys()),
            "pump_analyses": pump_analyses,
            "pump_statistics": pump_stats,
            "stats_table": stats_table,
            "dataset_label": dataset_label,
            "provenance": provenance,
            "is_simulated": False,
        }

    # Motor integration using existing motor_analysis + motor_statistics + maintenance_decision
    motor_ids = sorted(
        {
            str(v).strip()
            for v in working_df[spec.id_column].tolist()
            if not _is_missing_value(v)
        }
    )
    motor_analyses: dict[str, dict[str, Any]] = {}
    motor_decisions: dict[str, dict[str, Any]] = {}
    for mid in motor_ids:
        sub = working_df[working_df[spec.id_column].astype(str).str.strip() == mid].copy()
        ma = analyze_motor_with_quality(sub, motor_id=mid)
        hist = analyze_motor_history(sub, mid)
        dec = build_maintenance_decision(
            motor_analysis=ma,
            history=hist,
            data_quality=ma.get("data_quality"),
            asset_type="motor",
        )
        ma["maintenance_decision"] = dec
        motor_analyses[mid] = ma
        motor_decisions[mid] = dec

    stats_df = calculate_motor_statistics_from_df(working_df)
    return {
        "asset_type": "motor",
        "error": None,
        "source_df": working_df,
        "motor_ids": motor_ids,
        "motor_analyses": motor_analyses,
        "motor_decisions": motor_decisions,
        "stats_df": stats_df,
        "dataset_label": dataset_label,
        "provenance": provenance,
        "is_simulated": False,
    }
