"""Non-destructive Dirty Data Audit & Recovery backend for uploaded sensor CSVs.

Reuses src.data_quality and src.data_loader schemas to inspect uploaded CSV
datasets safely in memory without mutating raw uploads or overwriting the
project dataset. Requires explicit human approval for every correction and
maintains an immutable audit trail.
"""

import codecs
from copy import deepcopy
import csv
import hashlib
import io
from pathlib import Path
import re

import pandas as pd

from src.data_loader import NUMERIC_COLUMNS, REQUIRED_COLUMNS
from src.data_quality import (
    QUALITY_SETTINGS_DISCLAIMER,
    _is_missing_value,
    _parse_finite_float,
    _parse_timestamp_value,
    assess_fleet_data_quality,
    get_default_quality_config,
)
from src.sensor_analysis import calculate_average, calculate_percentage_deviation

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB upload ceiling
MAX_AUDIT_ROWS = 50_000  # 50,000-row upload ceiling
ALLOWED_EXTENSIONS = {".csv"}
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PLAIN_NEGATIVE_FLOAT_RE = re.compile(r"^-\d+(?:\.\d+)?$")

SUPPORTED_DELIMITERS = (",", ";", "\t")
DELIMITER_LABELS = {
    ",": "comma (,)",
    ";": "semicolon (;)",
    "\t": "tab (\\t)",
}
UNSUPPORTED_DELIMITER_PROBES = ("|", "^", "~")
MAX_DELIMITER_SAMPLE_CHARS = 32_768
MAX_DELIMITER_SAMPLE_LINES = 25

HEADER_ALIAS_MAP = {
    # timestamp
    "timestamp": "timestamp",
    "time_stamp": "timestamp",
    "ts": "timestamp",
    "date_time": "timestamp",
    "datetime": "timestamp",
    "time": "timestamp",
    "sample_time": "timestamp",
    "recorded_at": "timestamp",
    "reading_time": "timestamp",
    # motor_id
    "motor_id": "motor_id",
    "motorid": "motor_id",
    "motor": "motor_id",
    "asset_id": "motor_id",
    "machine_id": "motor_id",
    "equipment_id": "motor_id",
    "unit_id": "motor_id",
    "motor_name": "motor_id",
    # temperature
    "temperature": "temperature",
    "temp": "temperature",
    "temp_c": "temperature",
    "temperature_c": "temperature",
    "motor_temp": "temperature",
    "motor_temperature": "temperature",
    "winding_temp": "temperature",
    "deg_c": "temperature",
    # vibration
    "vibration": "vibration",
    "vib": "vibration",
    "vibration_mms": "vibration",
    "vibration_mm_s": "vibration",
    "vib_mms": "vibration",
    "motor_vibration": "vibration",
    "rms_vibration": "vibration",
    # rpm
    "rpm": "rpm",
    "speed": "rpm",
    "speed_rpm": "rpm",
    "motor_rpm": "rpm",
    "shaft_speed": "rpm",
    "rotational_speed": "rpm",
}

# Illustrative relative contextual validation thresholds (never hardcodes motor speeds)
DEFAULT_CORRECTION_VALIDATION_CONFIG = {
    "min_historical_readings": 2,
    "contextual_pct_thresholds": {
        "temperature": 25.0,
        "vibration": 40.0,
        "rpm": 20.0,
    },
    "neighbor_min_abs_delta": {
        "temperature": 5.0,
        "vibration": 1.0,
        "rpm": 50.0,
    },
    "warn_on_score_decrease": True,
    "warn_on_new_issues": True,
}


def sanitize_filename(filename):
    """Extract a safe basename for display without trusting directory components."""
    raw = str(filename or "").strip()
    if not raw:
        return ""
    return Path(raw).name


def escape_csv_formula_cell(value, allow_negative_numbers=False):
    """Neutralize spreadsheet formula prefixes during CSV export only.

    Internal DataFrames remain unescaped so original raw values stay intact.
    """
    if value is None:
        return ""
    text = str(value)
    if text == "":
        return ""

    stripped = text.lstrip()
    if not stripped:
        return text

    starts_dangerous = text[0] in FORMULA_PREFIXES or stripped[0] in FORMULA_PREFIXES
    if not starts_dangerous:
        return text

    if allow_negative_numbers and _PLAIN_NEGATIVE_FLOAT_RE.match(stripped):
        return text

    return "'" + text


def _read_bytes_payload(file_bytes):
    """Normalize bytes, bytearray, or readable file-like object into raw bytes."""
    if isinstance(file_bytes, (bytes, bytearray)):
        return bytes(file_bytes)
    if hasattr(file_bytes, "getvalue"):
        data = file_bytes.getvalue()
        return bytes(data) if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")
    if hasattr(file_bytes, "read"):
        data = file_bytes.read()
        return bytes(data) if isinstance(data, (bytes, bytearray)) else str(data).encode("utf-8")
    raise TypeError("file_bytes must be bytes, bytearray, or a binary file-like object.")


def _decode_uploaded_bytes(raw_bytes):
    """Decode uploaded CSV bytes strictly using safe encoding fallback order."""
    if raw_bytes.startswith(codecs.BOM_UTF8):
        try:
            text = raw_bytes.decode("utf-8-sig", errors="strict")
            return text, "utf-8-sig", False, None
        except UnicodeDecodeError as exc:
            return None, "utf-8-sig", False, f"Unable to decode UTF-8 BOM CSV text ({exc.reason})."

    try:
        text = raw_bytes.decode("utf-8", errors="strict")
        return text, "utf-8", False, None
    except UnicodeDecodeError:
        pass

    try:
        text = raw_bytes.decode("cp1252", errors="strict")
        return (
            text,
            "cp1252",
            True,
            "Fallback encoding 'cp1252' was used to decode this CSV (file is not valid UTF-8).",
        )
    except UnicodeDecodeError:
        pass

    try:
        text = raw_bytes.decode("latin-1", errors="strict")
        return (
            text,
            "latin-1",
            True,
            "Final fallback encoding 'latin-1' was used to decode this CSV (file is not valid UTF-8 or CP1252).",
        )
    except UnicodeDecodeError as exc:
        return None, None, False, f"Unable to decode uploaded CSV text ({exc.reason})."


def _normalize_header_token(header_name):
    """Normalize header whitespace/case/separators for conservative alias matching."""
    cleaned = str(header_name or "").strip().lower()
    cleaned = re.sub(r"[\s\-/]+", "_", cleaned)
    cleaned = re.sub(r"[()]+", "", cleaned)
    return cleaned.strip("_")


def _detect_csv_delimiter(decoded_text):
    """Safely detect delimiter among ',', ';', and '\\t' across a bounded sample."""
    sample_chunk = decoded_text[:MAX_DELIMITER_SAMPLE_CHARS]
    sample_lines = [line for line in sample_chunk.splitlines() if line.strip()][:MAX_DELIMITER_SAMPLE_LINES]
    if not sample_lines:
        return None, None, "Uploaded CSV file contains no readable header line."

    candidates = []
    for delim in SUPPORTED_DELIMITERS:
        try:
            parsed_rows = list(csv.reader(sample_lines, delimiter=delim))
        except csv.Error:
            continue
        if not parsed_rows or len(parsed_rows[0]) < 2:
            continue

        header_cols = parsed_rows[0]
        header_len = len(header_cols)
        canonical_hits = {
            HEADER_ALIAS_MAP.get(_normalize_header_token(col))
            for col in header_cols
            if HEADER_ALIAS_MAP.get(_normalize_header_token(col)) in REQUIRED_COLUMNS
        }
        data_rows = parsed_rows[1:]
        consistent_rows = (
            sum(1 for row in data_rows if len(row) == header_len)
            if data_rows
            else 0
        )
        candidates.append(
            {
                "delimiter": delim,
                "header_len": header_len,
                "canonical_match_count": len(canonical_hits),
                "consistent_rows": consistent_rows,
                "data_row_count": len(data_rows),
            }
        )

    if not candidates:
        for bad_delim in UNSUPPORTED_DELIMITER_PROBES:
            try:
                bad_header = next(csv.reader([sample_lines[0]], delimiter=bad_delim))
            except csv.Error:
                bad_header = []
            if len(bad_header) >= 2:
                return (
                    None,
                    None,
                    f"Unsupported CSV delimiter '{bad_delim}' detected. Supported delimiters are comma (','), semicolon (';'), and tab ('\\t').",
                )
        # Single-column inputs fall back to comma so standard missing-column / empty-row rules apply cleanly
        return ",", DELIMITER_LABELS[","], None

    if len(candidates) == 1:
        chosen = candidates[0]["delimiter"]
        return chosen, DELIMITER_LABELS[chosen], None

    best_score = max(
        (c["canonical_match_count"], c["consistent_rows"], c["header_len"])
        for c in candidates
    )
    top_candidates = [
        c
        for c in candidates
        if (c["canonical_match_count"], c["consistent_rows"], c["header_len"]) == best_score
    ]
    if len(top_candidates) > 1 or (
        len(candidates) > 1
        and candidates[0]["canonical_match_count"] < len(REQUIRED_COLUMNS)
        and all(c["canonical_match_count"] == top_candidates[0]["canonical_match_count"] for c in candidates)
    ):
        found_labels = ", ".join(DELIMITER_LABELS[c["delimiter"]] for c in candidates)
        return (
            None,
            None,
            f"Ambiguous CSV delimiter structure: multiple candidate delimiters ({found_labels}) split the file cleanly. Please export using a single delimiter (',' , ';', or '\\t').",
        )

    chosen = top_candidates[0]["delimiter"]
    return chosen, DELIMITER_LABELS[chosen], None


def _normalize_uploaded_headers(original_columns):
    """Map raw CSV headers onto canonical REQUIRED_COLUMNS without ambiguity."""
    resolved_columns = []
    header_mapping = {}
    canonical_sources = {}
    seen_extra_columns = {}

    for orig_col in original_columns:
        orig_text = str(orig_col)
        token = _normalize_header_token(orig_text)
        canonical = HEADER_ALIAS_MAP.get(token)

        if canonical in REQUIRED_COLUMNS:
            if canonical in canonical_sources:
                prev_col = canonical_sources[canonical]
                return {
                    "is_valid": False,
                    "error": (
                        f"Ambiguous CSV headers: columns '{prev_col}' and '{orig_text}' "
                        f"both resolve to required telemetry field '{canonical}'."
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
        if stripped_extra in seen_extra_columns:
            prev_extra = seen_extra_columns[stripped_extra]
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
        seen_extra_columns[stripped_extra] = orig_text
        resolved_columns.append(stripped_extra)
        header_mapping[orig_text] = stripped_extra

    normalization_performed = any(
        str(orig) != str(norm) for orig, norm in zip(original_columns, resolved_columns)
    )
    return {
        "is_valid": True,
        "error": None,
        "normalized_columns": resolved_columns,
        "header_mapping": header_mapping,
        "normalization_performed": normalization_performed,
    }


def _build_ingestion_feedback_payload(
    *,
    is_valid,
    error,
    filename,
    size_bytes=None,
    encoding=None,
    encoding_fallback_used=False,
    delimiter=None,
    delimiter_label=None,
    header_normalization_performed=False,
    header_mapping=None,
    original_columns=None,
    normalized_columns=None,
    warnings=None,
    raw_df=None,
    original_raw_df=None,
    fleet_quality=None,
    file_sha256=None,
):
    """Assemble consistent accepted/rejected ingestion metadata, summary, and DataFrames."""
    warning_list = list(warnings or [])
    status = "accepted" if is_valid else "rejected"
    ingestion_summary = {
        "status": status,
        "encoding": encoding,
        "encoding_fallback_used": bool(encoding_fallback_used),
        "delimiter": delimiter,
        "delimiter_label": delimiter_label,
        "header_normalization_performed": bool(header_normalization_performed),
        "header_mapping": dict(header_mapping or {}),
        "original_columns": list(original_columns or []),
        "normalized_columns": list(normalized_columns or []),
        "warnings": warning_list,
    }
    metadata = {
        "filename": filename,
        "size_bytes": size_bytes,
        "encoding": encoding,
        "encoding_fallback_used": bool(encoding_fallback_used),
        "delimiter": delimiter,
        "delimiter_label": delimiter_label,
        "header_normalization_performed": bool(header_normalization_performed),
        "header_mapping": dict(header_mapping or {}),
        "original_columns": list(original_columns or []),
        "warnings": warning_list,
        "ingestion_status": status,
        "ingestion_summary": ingestion_summary,
    }
    if normalized_columns is not None:
        metadata["columns"] = list(normalized_columns)
    elif original_columns is not None:
        metadata["columns"] = list(original_columns)

    if is_valid and isinstance(raw_df, pd.DataFrame):
        metadata["row_count"] = len(raw_df)
        metadata["column_count"] = len(raw_df.columns)
        metadata["file_sha256"] = file_sha256
    elif original_raw_df is not None:
        metadata["row_count"] = len(original_raw_df)

    return {
        "is_valid": bool(is_valid),
        "status": status,
        "error": error,
        "warnings": warning_list,
        "ingestion_summary": ingestion_summary,
        "metadata": metadata,
        "raw_df": raw_df,
        "original_raw_df": original_raw_df,
        "normalized_df": raw_df,
        "fleet_quality": fleet_quality,
    }


def validate_and_load_uploaded_csv(
    file_bytes,
    filename,
    max_bytes=MAX_UPLOAD_BYTES,
    max_rows=MAX_AUDIT_ROWS,
    quality_config=None,
    reference_time=None,
):
    """Validate an uploaded CSV strictly in memory and run initial non-destructive audit.

    Enforces extension, empty-file, byte-size, NUL-byte, strict encoding fallback
    (UTF-8 BOM, UTF-8, CP1252, Latin-1), bounded delimiter detection (',', ';', '\\t'),
    unambiguous header normalization, malformed CSV, required-column, and row-count
    checks without writing to disk or altering raw uploaded cell data.
    """
    safe_name = sanitize_filename(filename)
    if not safe_name:
        payload = _build_ingestion_feedback_payload(
            is_valid=False,
            error="No filename provided for uploaded file.",
            filename="",
        )
        payload["metadata"] = None
        return payload

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=f"Unsupported file type '{ext or 'none'}'. Please upload a .csv file.",
            filename=safe_name,
        )

    try:
        raw_bytes = _read_bytes_payload(file_bytes)
    except TypeError as exc:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=f"Could not read uploaded payload: {exc}",
            filename=safe_name,
        )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error="Uploaded CSV file is empty (0 bytes).",
            filename=safe_name,
            size_bytes=0,
        )

    if size_bytes > max_bytes:
        limit_mb = round(max_bytes / (1024 * 1024), 2)
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=(
                f"Uploaded file size ({size_bytes:,} bytes) exceeds the "
                f"{limit_mb} MB ({max_bytes:,} bytes) safety limit."
            ),
            filename=safe_name,
            size_bytes=size_bytes,
        )

    if b"\x00" in raw_bytes:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error="Uploaded file contains binary NUL bytes and is not a valid text CSV.",
            filename=safe_name,
            size_bytes=size_bytes,
        )

    warnings = []
    decoded_text, detected_encoding, fallback_used, encoding_notice = _decode_uploaded_bytes(
        raw_bytes
    )
    if decoded_text is None:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=encoding_notice or "Unable to decode uploaded CSV text.",
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
        )
    if fallback_used and encoding_notice:
        warnings.append(encoding_notice)

    if not decoded_text.strip():
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error="Uploaded CSV file contains only whitespace.",
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            encoding_fallback_used=fallback_used,
            warnings=warnings,
        )

    detected_delim, delim_label, delim_error = _detect_csv_delimiter(decoded_text)
    if delim_error is not None:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=delim_error,
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            encoding_fallback_used=fallback_used,
            warnings=warnings,
        )
    if detected_delim != ",":
        warnings.append(f"Detected non-comma CSV delimiter: {delim_label}.")

    # Extract raw header row explicitly before pandas auto-renames duplicate headers
    try:
        header_line = next(
            line for line in decoded_text.splitlines() if line.strip()
        )
        raw_header_cols = next(csv.reader([header_line], delimiter=detected_delim))
        original_df = pd.read_csv(
            io.StringIO(decoded_text),
            sep=detected_delim,
            dtype=str,
            keep_default_na=False,
        )
    except (StopIteration, csv.Error, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=f"Malformed CSV structure: {exc}",
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            encoding_fallback_used=fallback_used,
            delimiter=detected_delim,
            delimiter_label=delim_label,
            warnings=warnings,
        )

    original_df = original_df.reset_index(drop=True)
    header_check = _normalize_uploaded_headers(raw_header_cols)
    if not header_check["is_valid"]:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=header_check["error"],
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            encoding_fallback_used=fallback_used,
            delimiter=detected_delim,
            delimiter_label=delim_label,
            original_columns=raw_header_cols,
            warnings=warnings,
            original_raw_df=original_df,
        )

    normalized_cols = header_check["normalized_columns"]
    header_mapping = header_check["header_mapping"]
    norm_performed = header_check["normalization_performed"]
    if norm_performed:
        mapped_desc = ", ".join(
            f"'{orig}' -> '{norm}'"
            for orig, norm in zip(raw_header_cols, normalized_cols)
            if orig != norm
        )
        warnings.append(f"Normalized CSV headers: {mapped_desc}.")

    # Keep original_raw_df untouched; apply normalized column names on a separate copy
    normalized_df = original_df.copy(deep=True)
    normalized_df.columns = normalized_cols

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in normalized_df.columns]
    if missing_columns:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=f"Missing required CSV columns: {', '.join(missing_columns)}.",
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            encoding_fallback_used=fallback_used,
            delimiter=detected_delim,
            delimiter_label=delim_label,
            header_normalization_performed=norm_performed,
            header_mapping=header_mapping,
            original_columns=raw_header_cols,
            normalized_columns=normalized_cols,
            warnings=warnings,
            original_raw_df=original_df,
        )

    if normalized_df.empty:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error="Uploaded CSV contains headers but zero data rows.",
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            encoding_fallback_used=fallback_used,
            delimiter=detected_delim,
            delimiter_label=delim_label,
            header_normalization_performed=norm_performed,
            header_mapping=header_mapping,
            original_columns=raw_header_cols,
            normalized_columns=normalized_cols,
            warnings=warnings,
            original_raw_df=original_df,
        )

    if len(normalized_df) > max_rows:
        return _build_ingestion_feedback_payload(
            is_valid=False,
            error=(
                f"Uploaded CSV has {len(normalized_df):,} rows, exceeding the "
                f"{max_rows:,}-row upload limit."
            ),
            filename=safe_name,
            size_bytes=size_bytes,
            encoding=detected_encoding,
            encoding_fallback_used=fallback_used,
            delimiter=detected_delim,
            delimiter_label=delim_label,
            header_normalization_performed=norm_performed,
            header_mapping=header_mapping,
            original_columns=raw_header_cols,
            normalized_columns=normalized_cols,
            warnings=warnings,
            original_raw_df=original_df,
        )

    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    fleet_quality = assess_fleet_data_quality(
        normalized_df,
        config=quality_config,
        reference_time=reference_time,
    )

    return _build_ingestion_feedback_payload(
        is_valid=True,
        error=None,
        filename=safe_name,
        size_bytes=size_bytes,
        encoding=detected_encoding,
        encoding_fallback_used=fallback_used,
        delimiter=detected_delim,
        delimiter_label=delim_label,
        header_normalization_performed=norm_performed,
        header_mapping=header_mapping,
        original_columns=raw_header_cols,
        normalized_columns=normalized_cols,
        warnings=warnings,
        raw_df=normalized_df,
        original_raw_df=original_df,
        fleet_quality=fleet_quality,
        file_sha256=file_sha256,
    )


def _row_number_from_index(row_index):
    """Convert a 0-based DataFrame row index into a 1-based data row number."""
    try:
        return int(row_index) + 1
    except (TypeError, ValueError):
        return 1


def _row_context(raw_df, row_index, fallback_motor="(Unknown)", fallback_ts=""):
    """Look up original motor_id and timestamp strings cleanly without mutating raw_df."""
    if not isinstance(raw_df, pd.DataFrame) or row_index not in raw_df.index:
        return fallback_motor, fallback_ts

    row = raw_df.loc[row_index]
    raw_mid = row["motor_id"] if "motor_id" in raw_df.columns else fallback_motor
    motor_id = "(Missing)" if _is_missing_value(raw_mid) else str(raw_mid).strip()
    raw_ts = row["timestamp"] if "timestamp" in raw_df.columns else fallback_ts
    ts_str = "" if _is_missing_value(raw_ts) else str(raw_ts).strip()
    return motor_id, ts_str


def _find_matching_row_index(raw_df, motor_id, target_ts_str):
    """Find the first original row index matching motor_id and parsed/string timestamp."""
    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return None
    target_parsed = _parse_timestamp_value(target_ts_str)
    for idx, row in raw_df.iterrows():
        mid = str(row.get("motor_id", "")).strip()
        if mid != str(motor_id).strip():
            continue
        raw_ts = row.get("timestamp", "")
        if str(raw_ts).strip() == str(target_ts_str).strip():
            return idx
        parsed = _parse_timestamp_value(raw_ts)
        if parsed is not None and target_parsed is not None and parsed == target_parsed:
            return idx
    return None


def _summarize_row_for_display(raw_df, row_index):
    """Format a compact original row snapshot string for duplicate inspection."""
    if not isinstance(raw_df, pd.DataFrame) or row_index not in raw_df.index:
        return ""
    row = raw_df.loc[row_index]
    parts = [f"{col}={row[col]}" for col in REQUIRED_COLUMNS if col in raw_df.columns]
    return ", ".join(parts)


def build_audit_findings_table(raw_df, fleet_quality):
    """Flatten per-motor quality issues into exact row-level audit finding records.

    Also explicitly surfaces rows with missing motor_id values that would otherwise
    be excluded from per-motor grouping.
    """
    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return []

    findings = []

    # 1. Catch rows with missing motor_id so nothing in raw_df is silently skipped
    if "motor_id" in raw_df.columns:
        for idx, row in raw_df.iterrows():
            if _is_missing_value(row["motor_id"]):
                raw_ts = row["timestamp"] if "timestamp" in raw_df.columns else ""
                findings.append(
                    {
                        "row_index": idx,
                        "row_number": _row_number_from_index(idx),
                        "motor_id": "(Missing)",
                        "timestamp": "" if _is_missing_value(raw_ts) else str(raw_ts).strip(),
                        "column": "motor_id",
                        "issue_type": "Missing",
                        "raw_value": "",
                        "details": "Required motor_id is missing on this row.",
                    }
                )

    motor_quality = (
        fleet_quality.get("motor_quality", {})
        if isinstance(fleet_quality, dict)
        else {}
    )

    for motor_id, report in motor_quality.items():
        details_map = report.get("issue_details", {})

        for item in details_map.get("missing", []):
            r_idx = item.get("row_index")
            _, ts_str = _row_context(raw_df, r_idx, fallback_motor=motor_id)
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx),
                    "motor_id": motor_id,
                    "timestamp": ts_str,
                    "column": item.get("column", ""),
                    "issue_type": "Missing",
                    "raw_value": "",
                    "details": f"Missing value in column '{item.get('column', '')}'.",
                }
            )

        for item in details_map.get("invalid", []):
            r_idx = item.get("row_index")
            _, ts_str = _row_context(raw_df, r_idx, fallback_motor=motor_id)
            raw_val = item.get("raw_value")
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx),
                    "motor_id": motor_id,
                    "timestamp": ts_str,
                    "column": item.get("column", ""),
                    "issue_type": "Invalid",
                    "raw_value": "" if raw_val is None else str(raw_val),
                    "details": f"Non-numeric or unparseable value in column '{item.get('column', '')}'.",
                }
            )

        for item in details_map.get("exact_duplicates", []):
            r_idx = item.get("row_index")
            first_num = _row_number_from_index(item.get("first_row_index"))
            _, ts_str = _row_context(
                raw_df, r_idx, fallback_motor=motor_id, fallback_ts=item.get("timestamp", "")
            )
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx),
                    "motor_id": motor_id,
                    "timestamp": ts_str,
                    "column": "__row__",
                    "issue_type": "Exact Duplicate",
                    "raw_value": _summarize_row_for_display(raw_df, r_idx),
                    "details": f"Exact duplicate of row #{first_num}.",
                }
            )

        for item in details_map.get("duplicate_timestamps", []):
            for r_idx in item.get("row_indices", []):
                _, ts_str = _row_context(
                    raw_df, r_idx, fallback_motor=motor_id, fallback_ts=item.get("timestamp", "")
                )
                findings.append(
                    {
                        "row_index": r_idx,
                        "row_number": _row_number_from_index(r_idx),
                        "motor_id": motor_id,
                        "timestamp": ts_str,
                        "column": "timestamp",
                        "issue_type": "Duplicate Timestamp",
                        "raw_value": ts_str,
                        "details": item.get("detail", "Conflicting values share the same timestamp."),
                    }
                )

        for item in details_map.get("implausible", []):
            r_idx = item.get("row_index")
            raw_val = item.get("raw_value")
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx),
                    "motor_id": motor_id,
                    "timestamp": str(item.get("timestamp") or ""),
                    "column": item.get("sensor", ""),
                    "issue_type": "Implausible",
                    "raw_value": "" if raw_val is None else str(raw_val),
                    "details": item.get("detail", "Outside illustrative plausible range."),
                }
            )

        for item in details_map.get("spikes", []):
            r_idx = item.get("row_index")
            raw_val = item.get("raw_value")
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx),
                    "motor_id": motor_id,
                    "timestamp": str(item.get("timestamp") or ""),
                    "column": item.get("sensor", ""),
                    "issue_type": "Suspected Spike",
                    "raw_value": "" if raw_val is None else str(raw_val),
                    "details": item.get("detail", "Suspected transient spike."),
                }
            )

        for item in details_map.get("flatlines", []):
            r_idx = _find_matching_row_index(raw_df, motor_id, item.get("start_timestamp", ""))
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx) if r_idx is not None else 1,
                    "motor_id": motor_id,
                    "timestamp": str(item.get("start_timestamp") or ""),
                    "column": item.get("sensor", ""),
                    "issue_type": "Suspected Flatline",
                    "raw_value": str(item.get("repeated_value", "")),
                    "details": item.get("detail", "Suspected consecutive identical readings."),
                }
            )

        for item in details_map.get("timestamp_gaps", []):
            r_idx = _find_matching_row_index(raw_df, motor_id, item.get("to_timestamp", ""))
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx) if r_idx is not None else 1,
                    "motor_id": motor_id,
                    "timestamp": str(item.get("to_timestamp") or ""),
                    "column": "timestamp",
                    "issue_type": "Timestamp Gap",
                    "raw_value": str(item.get("to_timestamp") or ""),
                    "details": item.get("detail", "Sampling gap exceeds illustrative limit."),
                }
            )

        freshness = details_map.get("freshness_finding")
        if isinstance(freshness, dict):
            r_idx = _find_matching_row_index(
                raw_df, motor_id, freshness.get("latest_timestamp", "")
            )
            findings.append(
                {
                    "row_index": r_idx,
                    "row_number": _row_number_from_index(r_idx) if r_idx is not None else 1,
                    "motor_id": motor_id,
                    "timestamp": str(freshness.get("latest_timestamp") or ""),
                    "column": "timestamp",
                    "issue_type": "Stale Data",
                    "raw_value": str(freshness.get("latest_timestamp") or ""),
                    "details": freshness.get("detail", "Latest reading lags supplied reference time."),
                }
            )

    findings.sort(key=lambda f: (f["row_number"], f["motor_id"], f["issue_type"], f["column"]))
    return findings


def filter_audit_findings(findings, motor_id=None, issue_type=None):
    """Filter audit findings by motor_id and/or issue_type without modifying items."""
    result = []
    for item in findings or []:
        if motor_id and motor_id != "All" and item.get("motor_id") != motor_id:
            continue
        if issue_type and issue_type != "All" and item.get("issue_type") != issue_type:
            continue
        result.append(item)
    return result


def get_affected_raw_rows(raw_df, findings, motor_id=None, issue_type=None):
    """Return a copy of raw_df rows matching filtered findings, with 1-based row_number."""
    if not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return pd.DataFrame()

    filtered = filter_audit_findings(findings, motor_id=motor_id, issue_type=issue_type)
    indices = sorted(
        {
            item["row_index"]
            for item in filtered
            if item.get("row_index") is not None and item["row_index"] in raw_df.index
        }
    )
    if not indices:
        return pd.DataFrame(columns=["row_number"] + list(raw_df.columns))

    subset = raw_df.loc[indices].copy()
    subset.insert(0, "row_number", [_row_number_from_index(idx) for idx in subset.index])
    return subset


def generate_correction_suggestions(raw_df, fleet_quality, findings=None):
    """Produce conservative correction suggestions that always require explicit approval.

    Design guarantees:
    - Never auto-approves or bulk-approves suggestions by default.
    - Never guesses or interpolates missing, invalid, implausible, spike, flatline,
      or conflicting-timestamp values; recommends manual inspection instead.
    - Exact duplicates produce a removal suggestion that requires explicit user approval.
    """
    audit_items = (
        findings if findings is not None else build_audit_findings_table(raw_df, fleet_quality)
    )
    suggestions = []

    for seq, item in enumerate(audit_items, start=1):
        issue_type = item.get("issue_type", "")
        col = item.get("column", "")
        raw_val = item.get("raw_value", "")
        r_idx = item.get("row_index")
        row_num = item.get("row_number", 1)

        if issue_type == "Exact Duplicate":
            action_type = "remove_duplicate_row"
            proposed_value = "[Remove duplicate row]"
            suggestion_status = "Suggested (Requires Explicit Approval)"
            reason = (
                f"{item.get('details')} Removing an exact duplicate row requires "
                "explicit human approval."
            )
            can_edit_value = False
        else:
            # Never guess, interpolate, or auto-correct missing/invalid/ambiguous readings
            action_type = "manual_inspection"
            proposed_value = None
            suggestion_status = "Manual Inspection Required"
            reason = (
                f"{item.get('details')} Cannot be safely auto-corrected or interpolated; "
                "manual engineer inspection or explicit verified entry is required."
            )
            can_edit_value = col in REQUIRED_COLUMNS

        suggestions.append(
            {
                "suggestion_id": f"sug_{seq}_{row_num}_{col}_{issue_type.lower().replace(' ', '_')}",
                "row_index": r_idx,
                "row_number": row_num,
                "motor_id": item.get("motor_id", ""),
                "timestamp": item.get("timestamp", ""),
                "column": col,
                "issue_type": issue_type,
                "original_value": raw_val,
                "proposed_value": proposed_value,
                "action_type": action_type,
                "suggestion_status": suggestion_status,
                "reason": reason,
                "can_edit_value": can_edit_value,
                "approved_by_default": False,
            }
        )

    return suggestions


def _merge_validation_config(user_config):
    """Merge partial validation settings onto illustrative defaults."""
    merged = deepcopy(DEFAULT_CORRECTION_VALIDATION_CONFIG)
    if not isinstance(user_config, dict):
        return merged
    for key, val in user_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key].update(deepcopy(val))
        else:
            merged[key] = deepcopy(val)
    return merged


def _extract_motor_channel_context(working_df, row_index, motor_id, column, quality_config=None):
    """Collect target motor's chronological plausible neighbors excluding row_index."""
    q_cfg = quality_config if isinstance(quality_config, dict) else get_default_quality_config()
    limits = q_cfg.get("plausibility_limits", {})
    bounds = limits.get(column)

    if not isinstance(working_df, pd.DataFrame) or working_df.empty or column not in working_df.columns:
        return {"other_values": [], "prev_neighbor": None, "next_neighbor": None}

    target_mid = str(motor_id or "").strip()
    if "motor_id" in working_df.columns:
        motor_rows = working_df[working_df["motor_id"].astype(str).str.strip() == target_mid].copy()
    else:
        motor_rows = working_df.copy()

    if motor_rows.empty:
        return {"other_values": [], "prev_neighbor": None, "next_neighbor": None}

    # Build chronological ordering matching data_quality while keeping row_index location
    entries = []
    for pos, (orig_idx, row) in enumerate(motor_rows.iterrows()):
        parsed_ts = _parse_timestamp_value(row.get("timestamp")) if "timestamp" in motor_rows.columns else None
        num_val = _parse_finite_float(row.get(column))
        is_target = orig_idx == row_index
        in_bounds = True
        if num_val is not None and bounds is not None:
            in_bounds = bounds[0] <= num_val <= bounds[1]
        entries.append(
            {
                "orig_idx": orig_idx,
                "pos": pos,
                "ts": parsed_ts,
                "num": num_val if in_bounds else None,
                "is_target": is_target,
            }
        )

    if any(e["ts"] is not None for e in entries):
        entries.sort(
            key=lambda e: (
                0 if e["ts"] is not None else 1,
                e["ts"] if e["ts"] is not None else pd.Timestamp.min,
                e["pos"],
            )
        )

    target_sorted_idx = next((i for i, e in enumerate(entries) if e["is_target"]), None)
    prev_neighbor = None
    next_neighbor = None
    if target_sorted_idx is not None:
        for i in range(target_sorted_idx - 1, -1, -1):
            if entries[i]["num"] is not None:
                prev_neighbor = entries[i]["num"]
                break
        for i in range(target_sorted_idx + 1, len(entries)):
            if entries[i]["num"] is not None:
                next_neighbor = entries[i]["num"]
                break

    other_values = [
        e["num"] for e in entries if not e["is_target"] and e["num"] is not None
    ]
    return {
        "other_values": other_values,
        "prev_neighbor": prev_neighbor,
        "next_neighbor": next_neighbor,
    }


def _compute_relative_shift_pct(baseline_value, candidate_value):
    """Compute safe relative percentage change using existing sensor helper when possible."""
    if baseline_value == 0:
        return None if candidate_value == 0 else float("inf")
    pct = calculate_percentage_deviation([baseline_value, candidate_value])
    if pct is not None:
        return pct
    return abs(candidate_value - baseline_value) / abs(baseline_value) * 100.0


def validate_correction_candidate(
    working_df,
    suggestion,
    candidate_value=None,
    config=None,
    quality_config=None,
    reference_time=None,
):
    """Validate a proposed correction BEFORE committing it to reviewed_df.

    Distinguishes:
    - Invalid: non-numeric/non-finite/malformed/stale row (blocked).
    - Warning: technically valid syntax, but implausible, contextually anomalous vs.
      that motor's own readings, or degrades quality score (human-confirmable).
    - Valid: passes syntax, plausibility, and contextual checks cleanly.
    """
    val_cfg = _merge_validation_config(config)
    q_cfg = quality_config if isinstance(quality_config, dict) else get_default_quality_config()

    sug = suggestion if isinstance(suggestion, dict) else {}
    r_idx = sug.get("row_index")
    col = sug.get("column", "")
    action_type = sug.get("action_type", "")
    motor_id = sug.get("motor_id", "")

    if (
        not isinstance(working_df, pd.DataFrame)
        or working_df.empty
        or r_idx is None
        or r_idx not in working_df.index
    ):
        return {
            "status": "Invalid",
            "can_apply": False,
            "requires_confirmation": False,
            "is_valid_syntax": False,
            "is_plausible": False,
            "context_status": "Unavailable",
            "errors": ["Target row is missing or no longer present in dataset (stale suggestion)."],
            "warnings": [],
            "context_summary": {},
            "parsed_value": None,
            "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    if action_type == "remove_duplicate_row":
        return {
            "status": "Valid",
            "can_apply": True,
            "requires_confirmation": False,
            "is_valid_syntax": True,
            "is_plausible": True,
            "context_status": "Duplicate Row Removal",
            "errors": [],
            "warnings": [],
            "context_summary": {"action": "remove_duplicate_row"},
            "parsed_value": None,
            "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    if col not in working_df.columns:
        return {
            "status": "Invalid",
            "can_apply": False,
            "requires_confirmation": False,
            "is_valid_syntax": False,
            "is_plausible": False,
            "context_status": "Unavailable",
            "errors": [f"Target column '{col}' does not exist in dataset."],
            "warnings": [],
            "context_summary": {},
            "parsed_value": None,
            "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    if candidate_value is None or str(candidate_value).strip() == "":
        return {
            "status": "Invalid",
            "can_apply": False,
            "requires_confirmation": False,
            "is_valid_syntax": False,
            "is_plausible": False,
            "context_status": "Not Checked",
            "errors": ["Replacement value cannot be empty."],
            "warnings": [],
            "context_summary": {},
            "parsed_value": None,
            "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    raw_text = str(candidate_value).strip()

    if col == "motor_id":
        return {
            "status": "Valid",
            "can_apply": True,
            "requires_confirmation": False,
            "is_valid_syntax": True,
            "is_plausible": True,
            "context_status": "Metadata",
            "errors": [],
            "warnings": [],
            "context_summary": {"motor_id": raw_text},
            "parsed_value": raw_text,
            "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    if col == "timestamp":
        parsed_ts = _parse_timestamp_value(raw_text)
        if parsed_ts is None:
            return {
                "status": "Invalid",
                "can_apply": False,
                "requires_confirmation": False,
                "is_valid_syntax": False,
                "is_plausible": False,
                "context_status": "Invalid Timestamp",
                "errors": [
                    f"Approved value '{raw_text}' for 'timestamp' on row {sug.get('row_number')} "
                    "is not a valid timestamp."
                ],
                "warnings": [],
                "context_summary": {},
                "parsed_value": None,
                "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
            }
        return {
            "status": "Valid",
            "can_apply": True,
            "requires_confirmation": False,
            "is_valid_syntax": True,
            "is_plausible": True,
            "context_status": "Timestamp Parsed",
            "errors": [],
            "warnings": [],
            "context_summary": {"parsed_timestamp": parsed_ts.strftime("%Y-%m-%d %H:%M:%S")},
            "parsed_value": raw_text,
            "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    if col in NUMERIC_COLUMNS:
        num_val = _parse_finite_float(raw_text)
        if num_val is None:
            return {
                "status": "Invalid",
                "can_apply": False,
                "requires_confirmation": False,
                "is_valid_syntax": False,
                "is_plausible": False,
                "context_status": "Not Checked",
                "errors": [
                    f"Approved value '{raw_text}' for column '{col}' on row {sug.get('row_number')} "
                    "must be a valid finite number."
                ],
                "warnings": [],
                "context_summary": {},
                "parsed_value": None,
                "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
            }

        warnings = []
        is_plausible = True
        bounds = (q_cfg.get("plausibility_limits") or {}).get(col)
        if bounds is not None:
            low, high = bounds
            if num_val < low or num_val > high:
                is_plausible = False
                warnings.append(
                    f"Plausibility warning: {col} value {num_val} falls outside illustrative "
                    f"plausible bounds [{low}, {high}]."
                )

        # Target-motor contextual check (never hardcodes any speed/operating point)
        ctx = _extract_motor_channel_context(
            working_df, r_idx, motor_id, col, quality_config=q_cfg
        )
        other_values = ctx["other_values"]
        prev_nb = ctx["prev_neighbor"]
        next_nb = ctx["next_neighbor"]

        context_summary = {
            "motor_id": motor_id,
            "sensor": col,
            "other_valid_count": len(other_values),
            "prev_neighbor": prev_nb,
            "next_neighbor": next_nb,
        }

        min_hist = int(val_cfg.get("min_historical_readings", 2))
        if len(other_values) < min_hist:
            context_status = "Insufficient Context"
        else:
            sorted_vals = sorted(other_values)
            mid_idx = len(sorted_vals) // 2
            motor_median = (
                sorted_vals[mid_idx]
                if len(sorted_vals) % 2 == 1
                else (sorted_vals[mid_idx - 1] + sorted_vals[mid_idx]) / 2.0
            )
            motor_avg = calculate_average(other_values)
            motor_min = min(other_values)
            motor_max = max(other_values)

            pct_limit = float((val_cfg.get("contextual_pct_thresholds") or {}).get(col, 25.0))
            min_abs_delta = float((val_cfg.get("neighbor_min_abs_delta") or {}).get(col, 0.0))

            neighbors = [n for n in (prev_nb, next_nb) if n is not None]
            nearest_nb = min(neighbors, key=lambda n: abs(num_val - n)) if neighbors else None
            nearest_delta = abs(num_val - nearest_nb) if nearest_nb is not None else None
            nearest_pct = (
                _compute_relative_shift_pct(nearest_nb, num_val)
                if nearest_nb is not None
                else None
            )

            median_delta = abs(num_val - motor_median)
            median_pct = _compute_relative_shift_pct(motor_median, num_val)

            context_summary.update(
                {
                    "motor_historical_avg": round(motor_avg, 2) if motor_avg is not None else None,
                    "motor_historical_median": round(motor_median, 2),
                    "motor_historical_range": (round(motor_min, 2), round(motor_max, 2)),
                    "nearest_neighbor": nearest_nb,
                    "nearest_neighbor_pct_diff": (
                        None
                        if nearest_pct is None
                        else ("inf" if not pd.notna(nearest_pct) or nearest_pct == float("inf") else round(nearest_pct, 1))
                    ),
                    "historical_median_pct_diff": (
                        None
                        if median_pct is None
                        else ("inf" if not pd.notna(median_pct) or median_pct == float("inf") else round(median_pct, 1))
                    ),
                }
            )

            # Flag unusually large jump if BOTH absolute delta & relative % shift exceed limits
            # vs. nearest neighbor (so legitimate operating steps confirmed by an adjacent
            # neighbor do not falsely trigger when aligned with the new neighbor).
            neighbor_outlier = (
                nearest_nb is not None
                and nearest_delta is not None
                and nearest_pct is not None
                and nearest_delta >= min_abs_delta
                and nearest_pct >= pct_limit
            )
            median_outlier_no_neighbors = (
                not neighbors
                and median_delta >= min_abs_delta
                and median_pct is not None
                and median_pct >= pct_limit
            )

            if neighbor_outlier:
                context_status = "Contextual Outlier"
                pct_label = (
                    "large %" if nearest_pct == float("inf") else f"{round(nearest_pct, 1)}%"
                )
                warnings.append(
                    f"Contextual warning: {col} candidate {num_val} deviates by {pct_label} "
                    f"from {motor_id}'s nearest valid neighbor ({nearest_nb}) and historical "
                    f"range [{round(motor_min, 2)}, {round(motor_max, 2)}]."
                )
            elif median_outlier_no_neighbors:
                context_status = "Contextual Outlier"
                pct_label = (
                    "large %" if median_pct == float("inf") else f"{round(median_pct, 1)}%"
                )
                warnings.append(
                    f"Contextual warning: {col} candidate {num_val} deviates by {pct_label} "
                    f"from {motor_id}'s historical median ({round(motor_median, 2)})."
                )
            else:
                context_status = "Consistent With Motor History"

        status = "Warning" if warnings else "Valid"
        return {
            "status": status,
            "can_apply": True,
            "requires_confirmation": bool(warnings),
            "is_valid_syntax": True,
            "is_plausible": is_plausible,
            "context_status": context_status,
            "errors": [],
            "warnings": warnings,
            "context_summary": context_summary,
            "parsed_value": num_val,
            "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    return {
        "status": "Valid",
        "can_apply": True,
        "requires_confirmation": False,
        "is_valid_syntax": True,
        "is_plausible": True,
        "context_status": "Other Column",
        "errors": [],
        "warnings": [],
        "context_summary": {},
        "parsed_value": raw_text,
        "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
    }


def preview_correction_impact(
    working_df,
    suggestion,
    candidate_value=None,
    validation_config=None,
    quality_config=None,
    reference_time=None,
):
    """Simulate a proposed correction on an isolated temporary copy and score its impact.

    Never modifies working_df. Also warns when quality score drops or new issues appear.
    """
    val_cfg = _merge_validation_config(validation_config)
    q_cfg = quality_config if isinstance(quality_config, dict) else get_default_quality_config()

    validation = validate_correction_candidate(
        working_df,
        suggestion,
        candidate_value=candidate_value,
        config=val_cfg,
        quality_config=q_cfg,
        reference_time=reference_time,
    )

    before_fleet = assess_fleet_data_quality(
        working_df, config=q_cfg, reference_time=reference_time
    )
    score_before = before_fleet.get("fleet_average_score", 0.0)
    motor_id = str((suggestion or {}).get("motor_id") or "")
    motor_before = (before_fleet.get("motor_quality") or {}).get(motor_id, {})
    motor_score_before = motor_before.get("quality_score")

    health_caution = (
        "Data quality score changes reflect telemetry integrity checks only—"
        "improving data quality does NOT mean physical machine health improved."
    )

    if not validation["can_apply"]:
        return {
            "validation": validation,
            "score_before": score_before,
            "score_after": score_before,
            "score_delta": 0.0,
            "motor_score_before": motor_score_before,
            "motor_score_after": motor_score_before,
            "motor_score_delta": 0.0 if motor_score_before is not None else None,
            "issue_deltas": {},
            "impact_summary": validation["errors"][0] if validation["errors"] else "Invalid candidate.",
            "health_caution": health_caution,
        }

    # Isolated temporary copy for zero-side-effect simulation
    temp_df = working_df.copy(deep=True)
    r_idx = suggestion.get("row_index")
    col = suggestion.get("column")
    action_type = suggestion.get("action_type")

    if action_type == "remove_duplicate_row":
        temp_df = temp_df.drop(index=r_idx)
    else:
        temp_df.at[r_idx, col] = str(candidate_value).strip()

    after_fleet = assess_fleet_data_quality(
        temp_df, config=q_cfg, reference_time=reference_time
    )
    score_after = after_fleet.get("fleet_average_score", 0.0)
    score_delta = round(score_after - score_before, 2)

    motor_after = (after_fleet.get("motor_quality") or {}).get(motor_id, {})
    motor_score_after = motor_after.get("quality_score")
    motor_score_delta = (
        round(motor_score_after - motor_score_before, 2)
        if (motor_score_before is not None and motor_score_after is not None)
        else None
    )

    before_counts = motor_before.get("issue_counts") or {}
    after_counts = motor_after.get("issue_counts") or {}
    issue_deltas = {}
    for k in sorted(set(before_counts.keys()) | set(after_counts.keys())):
        diff = int(after_counts.get(k, 0) or 0) - int(before_counts.get(k, 0) or 0)
        if diff != 0:
            issue_deltas[k] = diff

    # Escalate Valid -> Warning if quality score decreases or new anomaly-quality issues appear
    warnings = list(validation["warnings"])
    new_degrading_issues = [
        k
        for k, d in issue_deltas.items()
        if d > 0 and k in {"implausible_readings", "sudden_spikes", "suspected_flatlines", "duplicate_timestamps"}
    ]
    if val_cfg.get("warn_on_score_decrease", True) and (
        score_delta < 0 or (motor_score_delta is not None and motor_score_delta < 0)
    ):
        warnings.append(
            f"Quality impact warning: proposed value reduces quality score "
            f"(fleet {score_before} -> {score_after}, delta {score_delta:+.2f})."
        )
    if val_cfg.get("warn_on_new_issues", True) and new_degrading_issues:
        warnings.append(
            f"New quality issue(s) triggered by candidate value: {', '.join(new_degrading_issues)}."
        )

    if warnings:
        validation = dict(validation)
        validation["warnings"] = warnings
        validation["status"] = "Warning"
        validation["requires_confirmation"] = True

    if score_delta > 0:
        impact_summary = f"Improves fleet quality score from {score_before} to {score_after} ({score_delta:+.2f})."
    elif score_delta < 0:
        impact_summary = f"Worsens fleet quality score from {score_before} to {score_after} ({score_delta:+.2f})."
    else:
        impact_summary = f"Leaves fleet quality score unchanged at {score_after}/100."

    if issue_deltas:
        delta_parts = [f"{k}: {v:+d}" for k, v in issue_deltas.items()]
        impact_summary += f" Issue count changes: {', '.join(delta_parts)}."

    return {
        "validation": validation,
        "score_before": score_before,
        "score_after": score_after,
        "score_delta": score_delta,
        "motor_score_before": motor_score_before,
        "motor_score_after": motor_score_after,
        "motor_score_delta": motor_score_delta,
        "issue_deltas": issue_deltas,
        "impact_summary": impact_summary,
        "health_caution": health_caution,
    }


def record_decision_log_entry(
    suggestion,
    decision_type,
    candidate_value=None,
    validation_result=None,
    note="",
    existing_decision_log=None,
):
    """Append a Rejected or Deferred decision separately from applied corrections."""
    log = deepcopy(existing_decision_log) if isinstance(existing_decision_log, list) else []
    sug = suggestion if isinstance(suggestion, dict) else {}
    val_res = validation_result if isinstance(validation_result, dict) else {}
    normalized = str(decision_type or "Deferred").strip().title()
    if normalized not in ("Rejected", "Deferred"):
        normalized = "Deferred"

    entry = {
        "decision_id": f"DEC-{len(log) + 1:04d}",
        "row_index": sug.get("row_index"),
        "row_number": sug.get("row_number"),
        "motor_id": sug.get("motor_id"),
        "timestamp": sug.get("timestamp"),
        "column": sug.get("column"),
        "issue_type": sug.get("issue_type"),
        "original_value": sug.get("original_value"),
        "candidate_value": candidate_value,
        "validation_status": val_res.get("status", "Not Validated"),
        "validation_warnings": list(val_res.get("warnings") or []),
        "user_decision": normalized,
        "note": str(note or "").strip(),
    }
    log.append(entry)
    return log


def apply_approved_corrections(
    raw_df,
    suggestions,
    approvals,
    existing_audit_trail=None,
    quality_config=None,
    reference_time=None,
    validation_config=None,
    existing_decision_log=None,
):
    """Apply ONLY explicitly approved modifications onto a separate reviewed DataFrame.

    Pre-commit validation runs before modifying reviewed_df:
    - Invalid syntax/types raise ValueError (leaving raw_df and reviewed_df intact).
    - Warning-level values require explicit `confirm_warning=True` in the decision dict;
      unconfirmed warnings are blocked cleanly without modifying reviewed_df.
    - Rejected or Deferred decisions are logged separately in decision_log and never
      enter audit_trail.
    """
    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError("raw_df must be a pandas DataFrame.")

    # Separate copy; preserves exact index -> original row_number = idx + 1
    reviewed_df = raw_df.copy(deep=True)
    audit_trail = deepcopy(existing_audit_trail) if isinstance(existing_audit_trail, list) else []
    decision_log = deepcopy(existing_decision_log) if isinstance(existing_decision_log, list) else []
    approval_map = approvals if isinstance(approvals, dict) else {}

    new_entries = []
    unconfirmed_warnings = []
    next_audit_seq = len(audit_trail) + 1

    for sug in suggestions or []:
        sug_id = sug.get("suggestion_id")
        decision = approval_map.get(sug_id)
        if not isinstance(decision, dict):
            continue

        # Handle explicit Rejected / Deferred decisions separately from applied edits
        explicit_decision = str(decision.get("decision") or "").strip().lower()
        if decision.get("approved") is False or explicit_decision in ("rejected", "deferred"):
            dec_label = "Deferred" if explicit_decision == "deferred" else "Rejected"
            candidate_for_log = decision.get("approved_value", decision.get("candidate_value"))
            decision_log = record_decision_log_entry(
                sug,
                decision_type=dec_label,
                candidate_value=candidate_for_log,
                validation_result=decision.get("validation_result"),
                note=decision.get("note", ""),
                existing_decision_log=decision_log,
            )
            continue

        if decision.get("approved") is not True:
            continue

        r_idx = sug.get("row_index")
        col = sug.get("column")
        action_type = sug.get("action_type")
        note = str(decision.get("note") or "").strip()

        if r_idx is None or r_idx not in reviewed_df.index:
            continue

        if action_type == "remove_duplicate_row":
            impact = preview_correction_impact(
                reviewed_df,
                sug,
                validation_config=validation_config,
                quality_config=quality_config,
                reference_time=reference_time,
            )
            val_res = impact["validation"]
            if val_res["status"] == "Warning" and decision.get("confirm_warning") is not True:
                unconfirmed_warnings.append({"suggestion_id": sug_id, "impact": impact})
                continue

            reviewed_df = reviewed_df.drop(index=r_idx)
            new_entries.append(
                {
                    "audit_id": f"AUD-{next_audit_seq:04d}",
                    "row_index": r_idx,
                    "row_number": sug.get("row_number"),
                    "motor_id": sug.get("motor_id"),
                    "timestamp": sug.get("timestamp"),
                    "column": "__row__",
                    "issue_type": sug.get("issue_type"),
                    "action_type": "remove_duplicate_row",
                    "original_value": sug.get("original_value"),
                    "proposed_value": sug.get("proposed_value"),
                    "approved_value": "[Removed duplicate row]",
                    "approval_status": "Approved by User",
                    "user_decision": "Approved",
                    "validation_status": val_res["status"],
                    "validation_warnings": list(val_res.get("warnings") or []),
                    "confirmed_suspicious": bool(val_res["status"] == "Warning"),
                    "quality_score_before": impact["score_before"],
                    "quality_score_after": impact["score_after"],
                    "quality_score_delta": impact["score_delta"],
                    "note": note,
                }
            )
            next_audit_seq += 1
            continue

        # Explicit user-supplied replacement for an issue column (never guessed)
        if "approved_value" not in decision or decision.get("approved_value") is None:
            continue
        if col not in reviewed_df.columns:
            continue

        new_val = str(decision.get("approved_value"))
        if new_val.strip() == "":
            continue

        impact = preview_correction_impact(
            reviewed_df,
            sug,
            candidate_value=new_val,
            validation_config=validation_config,
            quality_config=quality_config,
            reference_time=reference_time,
        )
        val_res = impact["validation"]

        if val_res["status"] == "Invalid":
            raise ValueError(
                val_res["errors"][0]
                if val_res.get("errors")
                else f"Invalid approved value '{new_val}' for '{col}'."
            )

        if val_res["status"] == "Warning" and decision.get("confirm_warning") is not True:
            unconfirmed_warnings.append({"suggestion_id": sug_id, "impact": impact})
            continue

        current_val = reviewed_df.at[r_idx, col]
        reviewed_df.at[r_idx, col] = new_val
        new_entries.append(
            {
                "audit_id": f"AUD-{next_audit_seq:04d}",
                "row_index": r_idx,
                "row_number": sug.get("row_number"),
                "motor_id": sug.get("motor_id"),
                "timestamp": sug.get("timestamp"),
                "column": col,
                "issue_type": sug.get("issue_type"),
                "action_type": "replace_cell_value",
                "original_value": "" if current_val is None else str(current_val),
                "proposed_value": sug.get("proposed_value") or "Manual Inspection Required",
                "approved_value": new_val,
                "approval_status": "Approved by User",
                "user_decision": "Approved",
                "validation_status": val_res["status"],
                "validation_warnings": list(val_res.get("warnings") or []),
                "confirmed_suspicious": bool(val_res["status"] == "Warning"),
                "quality_score_before": impact["score_before"],
                "quality_score_after": impact["score_after"],
                "quality_score_delta": impact["score_delta"],
                "note": note,
            }
        )
        next_audit_seq += 1

    audit_trail.extend(new_entries)
    reviewed_quality = assess_fleet_data_quality(
        reviewed_df,
        config=quality_config,
        reference_time=reference_time,
    )

    return {
        "raw_df": raw_df,
        "reviewed_df": reviewed_df,
        "audit_trail": audit_trail,
        "decision_log": decision_log,
        "applied_count": len(new_entries),
        "unconfirmed_warnings": unconfirmed_warnings,
        "reviewed_fleet_quality": reviewed_quality,
        "settings_disclaimer": QUALITY_SETTINGS_DISCLAIMER,
    }


def export_audit_findings_csv(findings, audit_trail=None):
    """Export audit findings (with optional approval status) as formula-safe CSV bytes."""
    approval_lookup = {}
    for entry in audit_trail or []:
        key = (entry.get("row_number"), entry.get("column"), entry.get("issue_type"))
        approval_lookup[key] = entry.get("approval_status", "Approved by User")

    export_rows = []
    for item in findings or []:
        key = (item.get("row_number"), item.get("column"), item.get("issue_type"))
        export_rows.append(
            {
                "row_number": item.get("row_number"),
                "motor_id": escape_csv_formula_cell(item.get("motor_id", "")),
                "timestamp": escape_csv_formula_cell(item.get("timestamp", "")),
                "column": escape_csv_formula_cell(item.get("column", "")),
                "issue_type": escape_csv_formula_cell(item.get("issue_type", "")),
                "raw_value": escape_csv_formula_cell(item.get("raw_value", "")),
                "approval_status": escape_csv_formula_cell(
                    approval_lookup.get(key, "Unmodified / Pending Review")
                ),
                "details": escape_csv_formula_cell(item.get("details", "")),
            }
        )

    columns = [
        "row_number",
        "motor_id",
        "timestamp",
        "column",
        "issue_type",
        "raw_value",
        "approval_status",
        "details",
    ]
    export_df = pd.DataFrame(export_rows, columns=columns)
    return export_df.to_csv(index=False).encode("utf-8")


def export_reviewed_dataset_csv(reviewed_df):
    """Export the user-reviewed DataFrame separately with CSV formula neutralization."""
    if not isinstance(reviewed_df, pd.DataFrame) or reviewed_df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(index=False).encode("utf-8")

    safe_df = reviewed_df.copy()
    for col in safe_df.columns:
        allow_neg = col in NUMERIC_COLUMNS
        safe_df[col] = safe_df[col].map(
            lambda v, _allow=allow_neg: escape_csv_formula_cell(v, allow_negative_numbers=_allow)
        )
    return safe_df.to_csv(index=False).encode("utf-8")
