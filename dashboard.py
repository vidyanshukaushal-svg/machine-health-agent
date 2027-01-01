"""Industrial SaaS monitoring dashboard for the Machine Health Intelligence Agent.

Visual layer over the existing src/ pipeline:
- src.data_loader.load_sensor_data
- src.motor_statistics.calculate_motor_statistics
- src.motor_analysis.analyze_motor
- src.motor_visualization.create_motor_charts

All displayed telemetry and thresholds are simulated for demonstration only.
"""

from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import math
import pandas as pd
import streamlit as st

from src.data_audit import (
    MAX_AUDIT_ROWS,
    MAX_UPLOAD_BYTES,
    apply_approved_corrections,
    build_audit_findings_table,
    export_audit_findings_csv,
    export_reviewed_dataset_csv,
    filter_audit_findings,
    generate_correction_suggestions,
    get_affected_raw_rows,
    preview_correction_impact,
    record_decision_log_entry,
    validate_and_load_uploaded_csv,
    validate_correction_candidate,
)
from src.data_loader import NUMERIC_COLUMNS, load_sensor_data
from src.data_quality import (
    DEFAULT_QUALITY_CONFIG,
    QUALITY_SETTINGS_DISCLAIMER,
    assess_fleet_data_quality,
    load_raw_sensor_data,
)
from src.gemini_explainer import (
    GeminiClientManager,
    create_gemini_guard_state,
    generate_gemini_decision_explanation,
    generate_gemini_explanation,
    generate_gemini_fleet_summary,
    get_gemini_guard_status,
    summarize_motor_metrics,
)
from src.logging_config import (
    configure_logging,
    get_logger,
    log_safe_event,
    sanitize_log_text,
)

configure_logging()
logger = get_logger("dashboard")
from src.historical_monitoring import (
    analyze_motor_history,
    analyze_motor_persistence,
    analyze_motor_trend_dynamics,
    assess_persistence_from_history,
)
from src.maintenance_decision import (
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_LEVEL_ORDER,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
    validate_decision_payload,
)
from src.maintenance_explainer import generate_maintenance_explanation
from src.maintenance_priority import rank_fleet_priorities
from src.motor_analysis import (
    analyze_motor,
    apply_latest_validity_overrides,
    extract_ordered_channel_series,
    extract_spike_positions_by_sensor,
)
from src.motor_statistics import calculate_motor_statistics_from_df
from src.motor_visualization import create_motor_charts_from_df
from src.timestamp_utils import normalize_timestamp_sequence
from src.asset_registry import PUMP_SPEC
from src.factory_dashboard_views import (
    ASSET_MODE_CONNECTIVITY,
    ASSET_MODE_FACTORY,
    ASSET_MODE_MOTORS,
    ASSET_MODE_OPTIONS,
    ASSET_MODE_PUMPS,
    ASSET_MODE_UNIFIED,
    render_connectivity_section,
    render_external_upload_section,
    render_factory_overview_section,
    render_pump_analytics_section,
    render_pump_dataset_section,
    render_pump_overview_section,
    render_pump_trends_section,
    resolve_pump_dataset_bundle,
)
from src.unified_dashboard_view import render_unified_telemetry_section
from src.auth_dashboard_view import (
    ASSET_MODE_ADMIN,
    render_login_screen,
    render_password_change_gate,
    render_sidebar_session_panel,
    render_user_management_section,
    resolve_auth_services,
    user_has_permission,
    validate_current_streamlit_session,
)
from src.security import (
    AuthenticationError,
    AuthorizationError,
    Permission,
    authorize_live_session,
)
from src.report_generator import (
    DEFAULT_DATASET_LABEL,
    build_audit_report_data,
    build_fleet_report_data,
    generate_audit_report_pdf,
    generate_fleet_report_pdf,
    generate_motor_report_pdf,
)

# Build the dataset path relative to this dashboard.py file
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "motor_sensor_data.csv"
PUMP_DATA_PATH = PROJECT_ROOT / PUMP_SPEC.default_data_path

DATASET_SOURCE_BUILTIN = "Built-in Sample Dataset"
DATASET_SOURCE_UPLOADED_RAW = "Uploaded Raw Dataset"
DATASET_SOURCE_USER_REVIEWED = "User-Reviewed Dataset"

DATASET_LABEL_BUILTIN = DEFAULT_DATASET_LABEL
DATASET_LABEL_UPLOADED_RAW = "Uploaded Raw Telemetry"
DATASET_LABEL_USER_REVIEWED = "User-Reviewed Telemetry (User-Modified)"

# 1. Page configuration (must be the first Streamlit command)
st.set_page_config(
    page_title="Machine Health Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Color mapping using Streamlit's native badge colors and Plotly hex accents
STATUS_BADGE_COLOR = {
    "Normal": "green",
    "Warning": "orange",
    "Critical": "red",
    "Insufficient Data": "gray",
}

SENSOR_BADGE_COLOR = {
    "Normal Behaviour": "green",
    "Anomaly Detected": "red",
    "Insufficient Data": "gray",
    "Zero Baseline": "gray",
}

MOTOR_LINE_COLORS = {
    "Motor_01": "#10B981",  # Emerald green
    "Motor_02": "#EF4444",  # Alert red
    "Motor_03": "#F59E0B",  # Amber
}

TREND_BADGE_COLOR = {
    "Worsening": "red",
    "Improving": "green",
    "Stable": "blue",
    "Insufficient Data": "gray",
}

PERSISTENCE_BADGE_COLOR = {
    "Persistent Warning": "red",
    "No Persistent Warning": "gray",
}

PRIORITY_BADGE_COLOR = {
    "High Priority": "red",
    "Medium Priority": "orange",
    "Insufficient Data": "gray",
    "Routine Monitoring": "green",
}

QUALITY_BADGE_COLOR = {
    "Good": "green",
    "Fair": "orange",
    "Poor": "red",
    "Insufficient Data": "gray",
    "Attention Needed": "orange",
}

URGENCY_BADGE_COLOR = {
    URGENCY_VERIFY_TELEMETRY: "red",
    URGENCY_URGENT_REVIEW: "red",
    URGENCY_PRIORITY_INSPECTION: "orange",
    URGENCY_ELEVATED_WATCHLIST: "blue",
    URGENCY_ROUTINE_MONITORING: "green",
}


def apply_theme_styles():
    """Apply clean graphite/charcoal styling with emerald accents via safe CSS."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #0B0F14;
                color: #E6EDF3;
            }
            [data-testid="stMainBlockContainer"] {
                max-width: 1400px;
                padding-top: 1.75rem;
                padding-bottom: 2.75rem;
            }
            [data-testid="stSidebar"] {
                background-color: #10151C;
                border-right: 1px solid #242D38;
            }
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
                font-size: 1.05rem;
                letter-spacing: 0.06em;
                color: #E6EDF3;
                margin-bottom: 0.1rem;
            }
            [data-testid="stMetric"] {
                background-color: #141A22;
                border: 1px solid #242D38;
                border-radius: 10px;
                padding: 14px 16px;
            }
            [data-testid="stMetricLabel"] {
                color: #9BA7B4;
                font-size: 0.82rem;
                font-weight: 500;
            }
            [data-testid="stMetricValue"] {
                font-size: 1.42rem;
                font-weight: 600;
                line-height: 1.2;
                color: #F0F6FC;
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #141A22;
                border-color: #242D38;
                border-radius: 10px;
            }
            [data-testid="stExpander"] {
                background-color: #111720;
                border: 1px solid #242D38;
                border-radius: 10px;
            }
            [data-testid="stCaptionContainer"] {
                color: #9BA7B4;
            }
            .stButton > button,
            .stDownloadButton > button {
                border-radius: 8px;
                font-weight: 500;
            }
            h1, h2, h3, h4 {
                letter-spacing: -0.015em;
            }
            h1 {
                font-size: 2rem;
                font-weight: 700;
                margin-bottom: 0.15rem;
            }
            hr {
                border-color: #242D38;
                margin: 1.25rem 0;
            }
            @media (max-width: 900px) {
                [data-testid="stHorizontalBlock"] {
                    flex-wrap: wrap;
                    gap: 0.65rem;
                }
                [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                    min-width: 220px;
                    flex: 1 1 220px;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _extract_valid_motor_ids(df):
    """Return sorted non-blank motor IDs from df without modifying df."""
    if not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        return []
    cleaned = {
        str(mid).strip()
        for mid in df["motor_id"].dropna().tolist()
        if str(mid).strip() != ""
    }
    return sorted(cleaned)


def _extract_latest_timestamp_str(df, source_timezone=None):
    """Parse timestamps safely via shared normalization and return latest formatted timestamp.

    Returns 'N/A (Invalid/Untrusted Latest)' if the latest arrival timestamp is
    invalid, mixed, ambiguous, or untrusted rather than displaying an older timestamp.
    """
    if not isinstance(df, pd.DataFrame) or df.empty or "timestamp" not in df.columns:
        return "N/A"
    ts_meta = normalize_timestamp_sequence(
        df["timestamp"].tolist(), source_timezone=source_timezone
    )
    if (
        ts_meta["all_invalid"]
        or ts_meta["has_mixed_tz"]
        or ts_meta["has_ambiguous_tz"]
        or ts_meta["invalid_source_timezone"]
        or not ts_meta["latest_arrival_valid"]
    ):
        return "N/A (Invalid/Untrusted Latest)"
    valid_ts = [ts for ts in ts_meta["timestamps"] if ts is not None]
    if not valid_ts:
        return "N/A (Invalid/Untrusted Latest)"
    return max(valid_ts).strftime("%Y-%m-%d %H:%M:%S")


def _filter_motor_rows(df, motor_id):
    """Match rows for motor_id (ignoring leading/trailing whitespace) without mutating df."""
    if not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        return pd.DataFrame(columns=df.columns if isinstance(df, pd.DataFrame) else None)
    mask = df["motor_id"].notna() & (df["motor_id"].astype(str).str.strip() == str(motor_id).strip())
    return df[mask].copy()


def _prepare_analytics_df(df):
    """Return an isolated copy with blank motor IDs dropped and numeric channels coerced."""
    if not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        cols = list(df.columns) if isinstance(df, pd.DataFrame) else []
        return pd.DataFrame(columns=cols)

    work = df.copy(deep=True)
    work = work[work["motor_id"].notna()].copy()
    work["motor_id"] = work["motor_id"].astype(str).str.strip()
    work = work[work["motor_id"] != ""].copy()

    for col in NUMERIC_COLUMNS:
        if col in work.columns:
            coerced = pd.to_numeric(work[col], errors="coerce")
            work[col] = coerced.where(~coerced.isin([float("inf"), float("-inf")]), float("nan"))
        else:
            work[col] = float("nan")

    return work.reset_index(drop=True)


def _encode_signature_cell(val):
    """Encode one DataFrame cell deterministically with explicit type discrimination."""
    if val is None:
        return ["null", None]
    if isinstance(val, bool):
        return ["bool", val]
    if isinstance(val, datetime):
        try:
            if pd.isna(val):
                return ["na", type(val).__name__]
        except (TypeError, ValueError):
            pass
        try:
            tz_tag = "aware" if val.utcoffset() is not None else "naive"
        except (TypeError, ValueError, OverflowError):
            tz_tag = "unknown_tz"
        return ["datetime", type(val).__name__, tz_tag, val.isoformat()]
    try:
        if pd.isna(val):
            return ["na", type(val).__name__]
    except (TypeError, ValueError):
        pass
    if isinstance(val, int):
        return ["int", int(val)]
    if isinstance(val, float):
        return ["float", repr(float(val))]
    if isinstance(val, str):
        return ["str", val]
    return ["obj", f"{type(val).__module__}.{type(val).__name__}", repr(val)]


def _compute_dataframe_signature(df):
    """Compute a deterministic, type-aware content digest of df without modifying it."""
    if not isinstance(df, pd.DataFrame):
        return "non_dataframe"

    col_meta = [
        [type(col).__name__, str(col), str(dtype)]
        for col, dtype in zip(df.columns, df.dtypes)
    ]
    rows_encoded = [
        [_encode_signature_cell(cell) for cell in row]
        for row in df.itertuples(index=False, name=None)
    ]
    payload = {
        "shape": [len(df), len(df.columns)],
        "columns": col_meta,
        "rows": rows_encoded,
    }
    serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8", errors="replace"
    )
    return hashlib.sha256(serialized).hexdigest()[:16]


def _extract_chronological_finite_readings(motor_df, sensor_name):
    """Extract chronologically ordered finite floats for one motor channel on a copy."""
    readings, _ = extract_ordered_channel_series(motor_df, sensor_name)
    return readings


def _format_metric_value(value, unit=""):
    """Format numeric KPI values safely, returning 'N/A' for missing/NaN entries."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value} {unit}".strip()


def compute_fleet_analyses(df, fleet_quality=None, quality_config=None):
    """Run existing analyze_motor() logic once per valid motor using isolated finite readings."""
    motor_quality_map = (
        fleet_quality.get("motor_quality", {})
        if isinstance(fleet_quality, dict)
        else {}
    )
    default_limits = DEFAULT_QUALITY_CONFIG["plausibility_limits"]
    override_limits = (
        quality_config.get("plausibility_limits")
        if isinstance(quality_config, dict)
        and isinstance(quality_config.get("plausibility_limits"), dict)
        else None
    )
    analyses = {}
    for motor_id in _extract_valid_motor_ids(df):
        motor_rows = _filter_motor_rows(df, motor_id)
        motor_q = motor_quality_map.get(motor_id)
        q_limits = (
            override_limits
            or (motor_q.get("plausibility_limits") if isinstance(motor_q, dict) else None)
            or default_limits
        )
        spike_positions_by_sensor = extract_spike_positions_by_sensor(motor_q)
        source_timezone = (
            quality_config.get("source_timezone")
            if isinstance(quality_config, dict)
            else None
        )
        payload = {"motor_name": motor_id}
        latest_valid_by_sensor = {}
        for sensor_name in ("temperature", "vibration", "rpm"):
            readings, latest_valid = extract_ordered_channel_series(
                motor_rows,
                sensor_name,
                plausibility_bounds=q_limits.get(sensor_name),
                source_timezone=source_timezone,
                exclude_prior_spike_positions=spike_positions_by_sensor.get(sensor_name),
            )
            payload[sensor_name] = readings
            latest_valid_by_sensor[sensor_name] = latest_valid
        result = analyze_motor(
            payload,
            print_report=False,
            data_quality=motor_q,
        )
        analyses[motor_id] = apply_latest_validity_overrides(
            result, latest_valid_by_sensor, data_quality=motor_q
        )
    return analyses


def _ai_payload_signature(payload):
    """Build a short deterministic signature for an optional cached AI payload."""
    if not isinstance(payload, dict) or not payload:
        return "none"
    source = str(payload.get("source") or "")
    model = str(payload.get("model") or "")
    err = str(payload.get("error") or "")
    text = str(payload.get("ai_explanation") or payload.get("summary_text") or "")
    digest = hashlib.sha256(f"{source}::{model}::{err}::{text}".encode("utf-8")).hexdigest()[:12]
    return f"{source}:{digest}"


def _decision_payload_signature(decision):
    """Build a compact deterministic signature covering all PDF-visible decision fields."""
    if decision is None:
        return "none"
    if not isinstance(decision, dict):
        digest = hashlib.sha256(
            f"{type(decision).__name__}::{repr(decision)}".encode("utf-8", errors="replace")
        ).hexdigest()[:12]
        return f"invalid:{digest}"
    try:
        serialized = json.dumps(decision, sort_keys=True, allow_nan=True, default=repr)
    except Exception:
        serialized = repr(sorted((str(k), repr(v)) for k, v in decision.items()))
    digest = hashlib.sha256(serialized.encode("utf-8", errors="replace")).hexdigest()[:12]
    urgency_tag = str(decision.get("urgency") or "unknown")
    return f"{urgency_tag}:{digest}"


def _get_session_cache_dict(store_key):
    """Return a mutable dict in st.session_state when running inside Streamlit."""
    try:
        return st.session_state.setdefault(store_key, {})
    except Exception:
        return None


def _record_cache_stat(metric_name):
    """Track session cache hits/misses safely without affecting control flow."""
    stats = _get_session_cache_dict("_cache_stats")
    if stats is None:
        return
    stats[metric_name] = int(stats.get(metric_name, 0)) + 1


def _get_gemini_guard_state():
    """Return the per-session isolated Gemini quota/cooldown/circuit-breaker state."""
    try:
        state = st.session_state.get("gemini_guard_state")
        if not isinstance(state, dict):
            state = create_gemini_guard_state()
            st.session_state["gemini_guard_state"] = state
        return state
    except Exception:
        return None


def _render_gemini_guard_banner(guard_status):
    """Show concise session AI quota, active cooldown, breaker status, and token usage."""
    st.caption(
        f"Session AI quota: {guard_status['requests_used']}/{guard_status['max_calls']} used · "
        f"{guard_status['remaining_calls']} remaining (deterministic analysis is always available)"
    )
    if guard_status.get("circuit_breaker_open"):
        st.error(guard_status["message"])
    elif guard_status.get("reason_code") == "quota_exhausted":
        st.warning(guard_status["message"])
    elif guard_status.get("cooldown_active"):
        st.info(guard_status["message"])

    with st.expander("Gemini Usage & Token Telemetry", expanded=False):
        u1, u2, u3, u4 = st.columns(4)
        u1.metric(
            "Requests Used",
            f"{guard_status['requests_used']}/{guard_status['max_calls']}",
        )
        u2.metric("Successful Requests", guard_status.get("success_count", 0))
        u3.metric("Failed Requests", guard_status.get("failed_count", 0))
        u4.metric(
            "Missing Usage Metadata",
            guard_status.get("missing_usage_metadata_count", 0),
        )

        t1, t2, t3 = st.columns(3)
        t1.metric("Input Tokens", guard_status.get("total_input_tokens", 0))
        t2.metric("Output Tokens", guard_status.get("total_output_tokens", 0))
        t3.metric("Total Tokens", guard_status.get("total_tokens", 0))

        last_rec = guard_status.get("last_telemetry")
        if isinstance(last_rec, dict):
            st.caption(
                f"Latest call: {last_rec.get('request_type')} | model={last_rec.get('model')} | "
                f"outcome={last_rec.get('outcome')} ({last_rec.get('http_status_category')}) | "
                f"latency={last_rec.get('latency_ms')} ms"
            )
        st.caption(
            "Monetary cost has not been calculated (verified Gemini pricing table is not configured; "
            "displaying reported session token counts only)."
        )


MAX_AI_MOTOR_CACHE_ENTRIES = 48
MAX_AI_FLEET_CACHE_ENTRIES = 12


def lru_cache_get(cache_dict, key):
    """Fetch key from dict and refresh LRU recency on hit without copying payloads."""
    if not isinstance(cache_dict, dict) or key not in cache_dict:
        return None
    val = cache_dict.pop(key)
    cache_dict[key] = val
    return val


def lru_cache_set(cache_dict, key, value, max_entries, protect_prefix="builtin::"):
    """Insert/update key with bounded LRU eviction protecting builtin entries when practical."""
    if not isinstance(cache_dict, dict):
        return
    if key in cache_dict:
        cache_dict.pop(key)
    elif max_entries is not None and max_entries > 0:
        while len(cache_dict) >= max_entries:
            evict_key = None
            if protect_prefix:
                for candidate in cache_dict:
                    if protect_prefix not in str(candidate):
                        evict_key = candidate
                        break
            if evict_key is None:
                evict_key = next(iter(cache_dict))
            cache_dict.pop(evict_key, None)
    cache_dict[key] = value


def _get_gemini_client_manager():
    """Return the per-session isolated GeminiClientManager stored in st.session_state."""
    try:
        mgr = st.session_state.get("_gemini_client_manager")
        if not isinstance(mgr, GeminiClientManager):
            mgr = GeminiClientManager()
            st.session_state["_gemini_client_manager"] = mgr
        return mgr
    except Exception:
        return None


def _prune_superseded_reviewed_caches(fingerprint, current_audit_count):
    """Remove obsolete user_reviewed::audit{k} entries while preserving current, raw, and builtin."""
    if not fingerprint:
        return
    reviewed_prefix = f"user_reviewed::{fingerprint}::audit"
    current_token = f"{reviewed_prefix}{current_audit_count}::"
    for store_key in (
        "ai_explanations",
        "fleet_ai_summaries",
        "_fleet_report_cache",
        "_motor_detail_cache",
    ):
        store = _get_session_cache_dict(store_key)
        if isinstance(store, dict):
            obsolete = [
                k
                for k in store
                if reviewed_prefix in str(k) and current_token not in str(k)
            ]
            for k in obsolete:
                store.pop(k, None)


def _clear_audit_and_analytics_caches(keep_builtin=True):
    """Invalidate cached audit/analytics and non-builtin AI state when workspace resets."""
    bundle_cache = _get_session_cache_dict("_active_bundle_cache")
    if isinstance(bundle_cache, dict):
        if keep_builtin:
            bundle_cache.pop("uploaded_raw", None)
            bundle_cache.pop("user_reviewed", None)
        else:
            bundle_cache.clear()

    for key in (
        "_fleet_report_cache",
        "_motor_detail_cache",
        "_audit_export_cache",
        "ai_explanations",
        "fleet_ai_summaries",
    ):
        store = _get_session_cache_dict(key)
        if isinstance(store, dict):
            if keep_builtin and key != "_audit_export_cache":
                stale_keys = [k for k in store if "builtin::" not in str(k)]
                for k in stale_keys:
                    store.pop(k, None)
            else:
                store.clear()


@st.cache_data(show_spinner=False, max_entries=24)
def _cached_motor_pdf_bytes(
    report_signature,
    dataset_label,
    _motor_analysis,
    _sensor_metrics,
    _motor_stats,
    _explanation_payload,
    _maintenance_decision=None,
):
    """Generate and cache individual motor PDF bytes only when explicitly requested."""
    return generate_motor_report_pdf(
        motor_analysis=_motor_analysis,
        sensor_metrics=_sensor_metrics,
        motor_stats=_motor_stats,
        explanation_payload=_explanation_payload,
        dataset_label=dataset_label,
        maintenance_decision=_maintenance_decision,
    )


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_fleet_pdf_bytes(report_signature, dataset_label, _fleet_report_data):
    """Generate and cache fleet PDF bytes only when explicitly requested."""
    return generate_fleet_report_pdf(
        _fleet_report_data,
        dataset_label=dataset_label,
    )


@st.cache_data(show_spinner=False, max_entries=12)
def _cached_audit_pdf_bytes(report_signature, _audit_report_data):
    """Generate and cache data-audit PDF bytes only when explicitly requested."""
    return generate_audit_report_pdf(_audit_report_data)


def build_motor_pdf_download_fn(
    selected_motor,
    motor_analysis,
    sensor_metrics,
    motor_stats,
    explanation_payload,
    dataset_label,
    dataset_signature,
    maintenance_decision=None,
):
    """Return a zero-arg callable that builds/caches the motor PDF only on download."""
    report_sig = (
        f"motor_pdf::{dataset_signature}::{selected_motor}::"
        f"{dataset_label}::{_ai_payload_signature(explanation_payload)}::"
        f"{_decision_payload_signature(maintenance_decision)}"
    )

    def _download():
        _record_cache_stat("pdf_downloads_requested")
        try:
            pdf_bytes = _cached_motor_pdf_bytes(
                report_sig,
                dataset_label,
                motor_analysis,
                sensor_metrics,
                motor_stats,
                explanation_payload,
                maintenance_decision,
            )
            log_safe_event(
                logger,
                logging.INFO,
                "pdf_generation_completed",
                report_type="motor",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                bytes=len(pdf_bytes) if pdf_bytes else 0,
            )
            return pdf_bytes
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "pdf_generation_failed",
                report_type="motor",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            raise RuntimeError(
                "Unable to generate the motor PDF report right now. Please retry."
            ) from None

    return _download


def build_fleet_pdf_download_fn(
    fleet_report_data,
    dataset_label,
    dataset_signature,
    ai_payload=None,
):
    """Return a zero-arg callable that builds/caches the fleet PDF only on download."""
    report_sig = (
        f"fleet_pdf::{dataset_signature}::{dataset_label}::{_ai_payload_signature(ai_payload)}"
    )

    def _download():
        _record_cache_stat("pdf_downloads_requested")
        try:
            pdf_bytes = _cached_fleet_pdf_bytes(report_sig, dataset_label, fleet_report_data)
            log_safe_event(
                logger,
                logging.INFO,
                "pdf_generation_completed",
                report_type="fleet",
                bytes=len(pdf_bytes) if pdf_bytes else 0,
            )
            return pdf_bytes
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "pdf_generation_failed",
                report_type="fleet",
                exc_type=type(exc).__name__,
            )
            raise RuntimeError(
                "Unable to generate the fleet PDF report right now. Please retry."
            ) from None

    return _download


def build_audit_pdf_download_fn(
    audit_report_data,
    fingerprint,
    audit_count=0,
    decision_count=0,
    last_audit_id="",
    last_decision_id="",
):
    """Return a zero-arg callable that builds/caches the audit PDF only on download."""
    report_sig = (
        f"audit_pdf::{fingerprint}::audit{audit_count}:{last_audit_id}::"
        f"dec{decision_count}:{last_decision_id}"
    )

    def _download():
        _record_cache_stat("pdf_downloads_requested")
        try:
            pdf_bytes = _cached_audit_pdf_bytes(report_sig, audit_report_data)
            log_safe_event(
                logger,
                logging.INFO,
                "pdf_generation_completed",
                report_type="audit",
                bytes=len(pdf_bytes) if pdf_bytes else 0,
            )
            return pdf_bytes
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "pdf_generation_failed",
                report_type="audit",
                exc_type=type(exc).__name__,
            )
            raise RuntimeError(
                "Unable to generate the audit PDF report right now. Please retry."
            ) from None

    return _download


def build_invalid_audit_pdf_download_fn(validation_result, fingerprint, error_text):
    """Return a zero-arg callable for validation-failure audit PDFs without eager build."""
    err_hash = hashlib.sha256(str(error_text or "").encode("utf-8")).hexdigest()[:12]
    report_sig = f"audit_pdf_invalid::{fingerprint}::{err_hash}"

    def _download():
        _record_cache_stat("pdf_downloads_requested")
        try:
            bad_report_data = build_audit_report_data(validation_result=validation_result)
            pdf_bytes = _cached_audit_pdf_bytes(report_sig, bad_report_data)
            log_safe_event(
                logger,
                logging.INFO,
                "pdf_generation_completed",
                report_type="validation_audit",
                bytes=len(pdf_bytes) if pdf_bytes else 0,
            )
            return pdf_bytes
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "pdf_generation_failed",
                report_type="validation_audit",
                exc_type=type(exc).__name__,
            )
            raise RuntimeError(
                "Unable to generate the validation audit PDF report right now. Please retry."
            ) from None

    return _download


def get_available_dataset_sources(workspace=None):
    """Return ordered list of dataset sources permitted under current workspace state."""
    ws = workspace if workspace is not None else st.session_state.get("data_audit_workspace")
    sources = [DATASET_SOURCE_BUILTIN]
    if isinstance(ws, dict) and ws.get("is_valid") is True and ws.get("raw_df") is not None:
        sources.append(DATASET_SOURCE_UPLOADED_RAW)
        if ws.get("reviewed_df") is not None and len(ws.get("audit_trail") or []) > 0:
            sources.append(DATASET_SOURCE_USER_REVIEWED)
    return sources


def _normalize_active_dataset_source(saved_source, available_sources):
    """Ensure active source is valid without ever auto-promoting to user-reviewed data."""
    if saved_source in available_sources:
        return saved_source
    if (
        saved_source == DATASET_SOURCE_USER_REVIEWED
        and DATASET_SOURCE_UPLOADED_RAW in available_sources
    ):
        return DATASET_SOURCE_UPLOADED_RAW
    return DATASET_SOURCE_BUILTIN


def _build_bundle_cache_key(resolved_source, data_path, ws):
    """Construct a content- and provenance-aware cache key for active dataset bundles."""
    if resolved_source == DATASET_SOURCE_UPLOADED_RAW:
        raw_df = ws["raw_df"]
        return (
            "uploaded_raw",
            (
                "uploaded_raw",
                ws.get("fingerprint"),
                _compute_dataframe_signature(raw_df),
                len(raw_df),
                tuple(raw_df.columns),
            ),
        )
    if resolved_source == DATASET_SOURCE_USER_REVIEWED:
        rev_df = ws["reviewed_df"]
        audit_trail = ws.get("audit_trail") or []
        audit_ids = tuple(e.get("audit_id") for e in audit_trail)
        return (
            "user_reviewed",
            (
                "user_reviewed",
                ws.get("fingerprint"),
                len(audit_trail),
                audit_ids,
                _compute_dataframe_signature(rev_df),
                len(rev_df),
                tuple(rev_df.columns),
            ),
        )

    resolved_path = Path(data_path).resolve()
    try:
        stat = resolved_path.stat()
        file_token = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        file_token = None
    return ("builtin", ("builtin", str(resolved_path), file_token))


def resolve_active_dataset_bundle(active_source=None, data_path=DATA_PATH, workspace=None):
    """Resolve and memoize active dataset analytics, quality, priority, and charts."""
    ws = workspace if workspace is not None else st.session_state.get("data_audit_workspace")
    available_sources = get_available_dataset_sources(ws)
    requested_source = (
        active_source
        if active_source is not None
        else st.session_state.get("active_dataset_source", DATASET_SOURCE_BUILTIN)
    )
    resolved_source = _normalize_active_dataset_source(requested_source, available_sources)

    bundle_cache = _get_session_cache_dict("_active_bundle_cache")
    if isinstance(bundle_cache, dict):
        if DATASET_SOURCE_UPLOADED_RAW not in available_sources:
            bundle_cache.pop("uploaded_raw", None)
        if DATASET_SOURCE_USER_REVIEWED not in available_sources:
            bundle_cache.pop("user_reviewed", None)

    source_slot, expected_key = _build_bundle_cache_key(resolved_source, data_path, ws)
    if isinstance(bundle_cache, dict):
        cached_entry = bundle_cache.get(source_slot)
        if isinstance(cached_entry, dict) and cached_entry.get("cache_key") == expected_key:
            _record_cache_stat("bundle_hits")
            return cached_entry["bundle"]

    _record_cache_stat("bundle_misses")

    if resolved_source == DATASET_SOURCE_UPLOADED_RAW:
        source_df = ws["raw_df"]
        meta = ws.get("metadata") or {}
        dataset_name = str(meta.get("filename") or "uploaded_sensor_data.csv")
        source_id = "uploaded_raw"
        dataset_label = DATASET_LABEL_UPLOADED_RAW
        chart_title_suffix = "(Uploaded Raw Data)"
        provenance_badge = "Uploaded Raw Telemetry"
        provenance_color = "orange"
        provenance_notice = (
            f"Active dataset: unmodified raw upload `{dataset_name}` (read-only). "
            "Pending, rejected, or deferred Data Audit items are never applied."
        )
        quality_results = (
            ws.get("initial_fleet_quality")
            if isinstance(ws.get("initial_fleet_quality"), dict)
            else assess_fleet_data_quality(source_df)
        )
        audit_cnt = 0
        fp = ws.get("fingerprint") or "uploaded_raw"
    elif resolved_source == DATASET_SOURCE_USER_REVIEWED:
        source_df = ws["reviewed_df"]
        meta = ws.get("metadata") or {}
        base_name = str(meta.get("filename") or "uploaded_sensor_data.csv")
        audit_cnt = len(ws.get("audit_trail") or [])
        dataset_name = f"{base_name} (Reviewed)"
        source_id = "user_reviewed"
        dataset_label = DATASET_LABEL_USER_REVIEWED
        chart_title_suffix = "(User-Reviewed Data)"
        provenance_badge = "User-Reviewed Telemetry"
        provenance_color = "violet"
        provenance_notice = (
            f"Active dataset: user-reviewed working copy of `{base_name}` ({audit_cnt} approved "
            "correction(s)). Data cleaning reflects human review only—it does NOT verify "
            "physical sensor repair or machine health improvement."
        )
        quality_results = (
            ws.get("reviewed_fleet_quality")
            if isinstance(ws.get("reviewed_fleet_quality"), dict)
            else assess_fleet_data_quality(source_df)
        )
        fp = ws.get("fingerprint") or "user_reviewed"
    else:
        resolved_source = DATASET_SOURCE_BUILTIN
        try:
            source_df = load_sensor_data(data_path)
        except FileNotFoundError as exc:
            return {
                "dataset_source": DATASET_SOURCE_BUILTIN,
                "source_id": "builtin",
                "dataset_label": DATASET_LABEL_BUILTIN,
                "dataset_name": data_path.name,
                "error_type": "missing",
                "error": f"Dataset file not found: {data_path}",
                "exception": exc,
            }
        except ValueError as exc:
            return {
                "dataset_source": DATASET_SOURCE_BUILTIN,
                "source_id": "builtin",
                "dataset_label": DATASET_LABEL_BUILTIN,
                "dataset_name": data_path.name,
                "error_type": "validation",
                "error": f"Dataset validation error: {exc}",
                "exception": exc,
            }
        except Exception as exc:
            return {
                "dataset_source": DATASET_SOURCE_BUILTIN,
                "source_id": "builtin",
                "dataset_label": DATASET_LABEL_BUILTIN,
                "dataset_name": data_path.name,
                "error_type": "unexpected",
                "error": f"Unexpected error loading dashboard data: {exc}",
                "exception": exc,
            }

        try:
            raw_builtin_df = load_raw_sensor_data(data_path)
        except Exception:
            raw_builtin_df = source_df
        quality_results = assess_fleet_data_quality(raw_builtin_df)
        dataset_name = data_path.name
        source_id = "builtin"
        dataset_label = DATASET_LABEL_BUILTIN
        chart_title_suffix = "(Simulated)"
        provenance_badge = "Simulated Sample Data"
        provenance_color = "blue"
        provenance_notice = (
            "Active dataset: built-in simulated motor telemetry (`data/motor_sensor_data.csv`) "
            "using illustrative demonstration thresholds."
        )
        audit_cnt = 0
        fp = f"builtin::{data_path.name}"

    try:
        analytics_df = _prepare_analytics_df(source_df)
        motor_ids = _extract_valid_motor_ids(source_df)
        latest_ts = _extract_latest_timestamp_str(source_df)
        motor_analyses = compute_fleet_analyses(analytics_df, fleet_quality=quality_results)
        statistics = calculate_motor_statistics_from_df(source_df)
        charts = create_motor_charts_from_df(source_df, title_suffix=chart_title_suffix)
        priority_queue = rank_fleet_priorities(analytics_df, fleet_quality=quality_results)
        df_hash = _compute_dataframe_signature(source_df)
        dataset_signature = f"{source_id}::{fp}::audit{audit_cnt}::{df_hash}"
        log_safe_event(
            logger,
            logging.INFO,
            "dataset_bundle_resolved",
            source=source_id,
            rows=len(source_df),
            motors=len(motor_ids),
        )
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dataset_bundle_compute_failed",
            source=source_id,
            rows=len(source_df) if source_df is not None else 0,
            exc_type=type(exc).__name__,
        )
        return {
            "source_id": source_id,
            "dataset_label": dataset_label,
            "dataset_name": dataset_name,
            "provenance_badge": provenance_badge,
            "provenance_color": provenance_color,
            "source_df": source_df,
            "analytics_df": pd.DataFrame(),
            "motor_ids": [],
            "latest_ts": "N/A",
            "quality_results": quality_results,
            "motor_analyses": {},
            "statistics": pd.DataFrame(),
            "charts": {},
            "priority_queue": [],
            "dataset_signature": f"{source_id}::error",
            "audit_count": audit_cnt,
            "error": (
                f"Unable to compute analytics for '{dataset_label}'. "
                "Please inspect Data Audit or switch to another dataset; no health verdict is assumed."
            ),
            "error_type": "analytics",
        }

    bundle = {
        "dataset_source": resolved_source,
        "source_id": source_id,
        "dataset_label": dataset_label,
        "dataset_name": dataset_name,
        "provenance_badge": provenance_badge,
        "provenance_color": provenance_color,
        "provenance_notice": provenance_notice,
        "dataset_signature": dataset_signature,
        "audit_count": audit_cnt,
        "source_df": source_df,
        "analytics_df": analytics_df,
        "motor_ids": motor_ids,
        "latest_ts": latest_ts,
        "quality_results": quality_results,
        "motor_analyses": motor_analyses,
        "statistics": statistics,
        "charts": charts,
        "priority_queue": priority_queue,
        "error": None,
        "error_type": None,
    }
    if isinstance(bundle_cache, dict):
        bundle_cache[source_slot] = {"cache_key": expected_key, "bundle": bundle}
    return bundle


def render_active_dataset_banner(bundle):
    """Display clear dataset provenance and untrusted telemetry warnings on analytics pages."""
    quality_results = bundle.get("quality_results") or {}
    untrusted_cnt = quality_results.get("untrusted_motor_count", 0)
    avg_quality = quality_results.get("fleet_average_score", 0.0)
    with st.container(border=True):
        b_col1, b_col2 = st.columns([4, 1])
        with b_col1:
            st.markdown(
                f"**Active Dataset:** `{bundle['dataset_name']}` &nbsp;·&nbsp; "
                f"**Source:** {bundle['dataset_label']} &nbsp;·&nbsp; "
                f"**Records:** {len(bundle['source_df']):,} &nbsp;·&nbsp; "
                f"**Motors:** {len(bundle['motor_ids'])} &nbsp;·&nbsp; "
                f"**Avg Quality:** {avg_quality}/100"
            )
            st.caption(bundle["provenance_notice"])
        with b_col2:
            st.badge(bundle["provenance_badge"], color=bundle["provenance_color"])
            st.caption(f"Latest reading: {bundle['latest_ts']}")

    if untrusted_cnt > 0:
        st.warning(
            f"UNTRUSTED TELEMETRY: {untrusted_cnt} motor(s) failed the reliability gate "
            "(Poor or Insufficient Data). Deterministic health statuses are retained for "
            "traceability only—verify raw telemetry before maintenance action."
        )


def render_motor_card(motor_id, analysis):
    """Render an individual motor health card with status, quality badge, and channels."""
    overall_status = analysis["overall_status"]
    sensor_results = analysis["sensor_results"]
    badge_color = STATUS_BADGE_COLOR.get(overall_status, "gray")

    with st.container(border=True):
        header_col, status_col = st.columns([3, 2])
        header_col.markdown(f"#### {motor_id}")
        with status_col:
            st.badge(overall_status, color=badge_color)

        if "quality_category" in analysis:
            q_cat = analysis["quality_category"]
            q_score = analysis.get("quality_score")
            q_trusted = analysis.get("is_analysis_trusted", True)
            q_color = QUALITY_BADGE_COLOR.get(q_cat, "gray")
            trust_tag = "Trusted" if q_trusted else "UNTRUSTED"
            st.badge(f"Data Quality: {q_cat} ({q_score}/100) · {trust_tag}", color=q_color)
            if not q_trusted:
                st.warning(
                    "Telemetry quality is untrusted; verify raw readings before acting on status."
                )

        st.caption("Channel Diagnostics")
        for sensor_key, label in [
            ("temperature", "Temperature"),
            ("vibration", "Vibration"),
            ("rpm", "RPM"),
        ]:
            sensor_status = sensor_results.get(sensor_key, "Insufficient Data")
            sensor_color = SENSOR_BADGE_COLOR.get(sensor_status, "gray")
            left, right = st.columns([3, 2])
            left.markdown(f"**{label}**")
            with right:
                st.badge(sensor_status, color=sensor_color)


def style_chart(fig, chart_mode, selected_motor):
    """Apply dark graphite chart styling, unified tooltips, and optional motor filter."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#141A22",
        plot_bgcolor="#0E131A",
        font=dict(color="#CBD5E1", size=12),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#161D27",
            bordercolor="#2E3846",
            font=dict(color="#E6EDF3", size=12),
        ),
        margin=dict(l=48, r=24, t=76, b=40),
        title=dict(font=dict(size=15, color="#F1F5F9"), x=0.01, y=0.96, yanchor="top"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
            title_text="",
            font=dict(size=11, color="#CBD5E1"),
            bgcolor="rgba(14, 19, 26, 0.55)",
        ),
        xaxis=dict(
            gridcolor="#1E2733",
            showline=True,
            linecolor="#2E3846",
            tickfont=dict(color="#9BA7B4"),
            title_font=dict(color="#CBD5E1", size=12),
        ),
        yaxis=dict(
            gridcolor="#1E2733",
            zerolinecolor="#242D38",
            showline=True,
            linecolor="#2E3846",
            tickfont=dict(color="#9BA7B4"),
            title_font=dict(color="#CBD5E1", size=12),
        ),
    )
    for trace in fig.data:
        if trace.name in MOTOR_LINE_COLORS:
            trace.line.color = MOTOR_LINE_COLORS[trace.name]
            trace.marker.color = MOTOR_LINE_COLORS[trace.name]
        trace.line.width = 2.5
        if hasattr(trace, "marker") and trace.marker is not None:
            trace.marker.size = 5
        if chart_mode == "Filter to One Motor":
            trace.visible = True if trace.name == selected_motor else False
        else:
            trace.visible = True
    return fig


def render_fleet_data_quality_section(fleet_quality):
    """Render fleet-wide telemetry quality overview and per-motor reliability table."""
    st.subheader("Data Quality & Sensor Reliability")
    st.caption(
        "Pre-analysis reliability audit across raw sensor records (illustrative demonstration limits)."
    )

    if not isinstance(fleet_quality, dict) or not fleet_quality.get("summary_rows"):
        st.info("No data quality results available.")
        return

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Fleet Avg Quality Score", f"{fleet_quality['fleet_average_score']}/100")
    q2.metric("Fleet Quality Status", fleet_quality["fleet_quality_category"])
    q3.metric("Trusted Motors", fleet_quality["trusted_motor_count"])
    q4.metric("Untrusted Motors", fleet_quality["untrusted_motor_count"])

    if fleet_quality["untrusted_motor_count"] > 0:
        st.warning(
            f"{fleet_quality['untrusted_motor_count']} motor(s) failed the reliability gate "
            "(Poor or Insufficient Data). Deterministic health outputs for untrusted motors are "
            "preserved for traceability only and must not be treated as reliable diagnoses."
        )

    st.dataframe(fleet_quality["summary_rows"], width="stretch", hide_index=True)
    st.caption(fleet_quality["settings_disclaimer"])


def render_overview_section(bundle):
    """Render Fleet Overview KPIs, Motor Cards, Data Quality, Priority Queue, and Report."""
    source_df = bundle["source_df"]
    df = bundle["analytics_df"]
    stats_df = bundle["statistics"]
    motor_analyses = bundle["motor_analyses"]
    motor_ids = bundle["motor_ids"]
    fleet_quality = bundle["quality_results"]
    dataset_signature = bundle["dataset_signature"]
    dataset_label = bundle["dataset_label"]

    render_active_dataset_banner(bundle)

    st.subheader("Fleet Overview")
    st.caption(
        "Fleet-wide motor health posture computed deterministically from raw telemetry."
    )
    try:
        critical_count = sum(
            1 for item in motor_analyses.values() if item["overall_status"] == "Critical"
        )
        warning_count = sum(
            1 for item in motor_analyses.values() if item["overall_status"] == "Warning"
        )
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Total Motors", len(motor_ids))
        kpi2.metric("Total Sensor Readings", len(source_df))
        kpi3.metric("Critical Motors", critical_count)
        kpi4.metric("Warning Motors", warning_count)

        st.divider()
        st.subheader("Motor Health Cards")
        st.caption(
            "Per-motor rule-based status alongside pre-analysis telemetry reliability."
        )
        if not motor_ids:
            st.info(
                "No valid motor IDs were found in the active dataset. "
                "Inspect the Dataset page or open Data Audit to review malformed rows."
            )
        else:
            max_cols = 4
            for start in range(0, len(motor_ids), max_cols):
                chunk = motor_ids[start : start + max_cols]
                card_cols = st.columns(len(chunk))
                for col, motor_id in zip(card_cols, chunk):
                    with col:
                        render_motor_card(motor_id, motor_analyses[motor_id])
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="overview_cards",
            source=bundle.get("source_id", "unknown"),
            exc_type=type(exc).__name__,
        )
        st.error(
            "Unable to render Fleet Overview cards. Check Dataset or Data Audit; "
            "no healthy status is assumed."
        )

    st.divider()
    try:
        render_fleet_data_quality_section(fleet_quality)
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="overview_data_quality",
            source=bundle.get("source_id", "unknown"),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to display Fleet Data Quality summary.")

    st.divider()
    st.subheader("Maintenance Priority Queue")
    st.caption(
        "Deterministic fleet triage ranking for human review (no Gemini calls; "
        "priority is not a failure probability)."
    )

    priority_queue = None
    try:
        priority_queue = bundle.get("priority_queue")
        if priority_queue is None:
            priority_queue = rank_fleet_priorities(df, fleet_quality=fleet_quality)
        if not priority_queue:
            st.info("No motors available to rank in the active dataset.")
        else:
            queue_rows = [
                {
                    "Rank": item["priority_rank"],
                    "Motor ID": item["motor_id"],
                    "Priority Category": item["priority_category"],
                    "Overall Status": item["overall_status"],
                    "Data Trust": (
                        "Trusted" if item.get("is_analysis_trusted", True) else "UNTRUSTED"
                    ),
                    "Quality Score": (
                        item.get("data_quality_score")
                        if item.get("data_quality_score") is not None
                        else "N/A"
                    ),
                    "Active Anomalies": item["active_anomaly_count"],
                    "Historical Anomalies": item["historical_anomaly_count"],
                    "Contributing Sensors": (
                        ", ".join(s.capitalize() for s in item["contributing_sensors"])
                        if item["contributing_sensors"]
                        else "None"
                    ),
                }
                for item in priority_queue
            ]
            st.dataframe(queue_rows, width="stretch", hide_index=True)

            for item in priority_queue:
                priority_color = PRIORITY_BADGE_COLOR.get(item["priority_category"], "gray")
                status_color = STATUS_BADGE_COLOR.get(item["overall_status"], "gray")
                contributing = (
                    ", ".join(s.capitalize() for s in item["contributing_sensors"])
                    if item["contributing_sensors"]
                    else "None"
                )
                with st.container(border=True):
                    c_title, c_prio, c_status = st.columns([3, 1, 1])
                    c_title.markdown(f"#### #{item['priority_rank']} — {item['motor_id']}")
                    with c_prio:
                        st.badge(item["priority_category"], color=priority_color)
                    with c_status:
                        st.badge(item["overall_status"], color=status_color)

                    if item.get("is_analysis_trusted") is False:
                        st.warning(
                            item.get("trust_warning")
                            or "Untrusted telemetry: verify sensor data before acting."
                        )

                    st.caption(f"Contributing Sensors: {contributing}")
                    for reason in item["priority_reasons"]:
                        st.markdown(f"- {reason}")
                    st.markdown(f"**Recommended Action:** {item['recommended_action']}")

            st.caption(priority_queue[0]["disclaimer"])
    except Exception as exc:
        priority_queue = []
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="overview_priority_queue",
            source=bundle.get("source_id", "unknown"),
            exc_type=type(exc).__name__,
        )
        st.error(
            "Unable to compute Maintenance Priority Queue for this dataset. "
            "No healthy status is assumed."
        )

    st.divider()
    st.subheader("Fleet Maintenance Intelligence Report")
    st.caption(
        "Generate an optional Gemini fleet-level summary on demand and export the full "
        "deterministic fleet report as a PDF."
    )

    try:
        fleet_cache = st.session_state.setdefault("fleet_ai_summaries", {})
        fleet_cache_key = f"fleet::{dataset_signature}"
        cached_fleet_ai = lru_cache_get(fleet_cache, fleet_cache_key)

        fleet_report_cache = _get_session_cache_dict("_fleet_report_cache")
        fleet_report_key = f"{dataset_signature}::{_ai_payload_signature(cached_fleet_ai)}"
        if isinstance(fleet_report_cache, dict) and fleet_report_key in fleet_report_cache:
            _record_cache_stat("fleet_report_hits")
            fleet_report_data = fleet_report_cache[fleet_report_key]
        else:
            _record_cache_stat("fleet_report_misses")
            fleet_report_data = build_fleet_report_data(
                df,
                stats_df=stats_df,
                motor_analyses=motor_analyses,
                priority_queue=priority_queue,
                fleet_summary_payload=cached_fleet_ai,
                fleet_quality=fleet_quality,
                dataset_label=dataset_label,
            )
            if isinstance(fleet_report_cache, dict):
                if len(fleet_report_cache) >= 8:
                    fleet_report_cache.pop(next(iter(fleet_report_cache)))
                fleet_report_cache[fleet_report_key] = fleet_report_data
        active_summary = fleet_report_data["fleet_summary_payload"]

        guard_state = _get_gemini_guard_state()
        guard_status = get_gemini_guard_status(guard_state)
        client_manager = _get_gemini_client_manager()

        with st.container(border=True):
            top_badge_col, top_btn_col, top_dl_col = st.columns([2, 1, 1])
            with top_badge_col:
                if cached_fleet_ai and cached_fleet_ai.get("source") == "gemini":
                    st.badge("Gemini AI", color="blue")
                    st.caption(f"Model: {cached_fleet_ai.get('model')} | Deterministic truth preserved")
                elif cached_fleet_ai and cached_fleet_ai.get("source") == "fallback":
                    st.badge("Rule-Based Fallback", color="orange")
                    st.caption("Deterministic fleet summary (Gemini unavailable)")
                else:
                    st.badge("Deterministic Summary", color="green")
                    st.caption("Rule-based summary ready (no AI call made yet)")

            with top_btn_col:
                ai_btn_label = (
                    "Regenerate Fleet AI Summary"
                    if fleet_cache_key in fleet_cache
                    else "Generate Fleet AI Summary"
                )
                ai_btn_type = "secondary" if fleet_cache_key in fleet_cache else "primary"
                generate_fleet_clicked = st.button(
                    ai_btn_label,
                    key=f"fleet_ai_btn_{bundle['source_id']}",
                    type=ai_btn_type,
                    disabled=(len(motor_ids) == 0 or not guard_status["allowed"]),
                )

            _render_gemini_guard_banner(guard_status)

            if generate_fleet_clicked and priority_queue:
                try:
                    with st.spinner("Generating Gemini fleet-level summary..."):
                        ai_fleet_result = generate_gemini_fleet_summary(
                            priority_queue,
                            fleet_report_data["status_counts"],
                            motor_details=fleet_report_data["motor_details"],
                            fleet_quality=fleet_quality,
                            guard_state=guard_state,
                            client_manager=client_manager,
                        )
                    if not (
                        ai_fleet_result.get("blocked_by_guard")
                        and isinstance(cached_fleet_ai, dict)
                        and cached_fleet_ai.get("source") == "gemini"
                    ):
                        lru_cache_set(
                            fleet_cache,
                            fleet_cache_key,
                            ai_fleet_result,
                            max_entries=MAX_AI_FLEET_CACHE_ENTRIES,
                        )
                    log_safe_event(
                        logger,
                        logging.INFO,
                        "gemini_fleet_summary_completed",
                        source=bundle.get("source_id", "unknown"),
                        outcome=ai_fleet_result.get("source", "unknown"),
                    )
                    st.rerun()
                except Exception as exc:
                    log_safe_event(
                        logger,
                        logging.ERROR,
                        "gemini_fleet_summary_failed",
                        source=bundle.get("source_id", "unknown"),
                        exc_type=type(exc).__name__,
                    )
                    st.warning(
                        "Gemini fleet summary could not be generated. "
                        "Showing deterministic rule-based fleet summary instead."
                    )

            if active_summary.get("source") == "fallback" and active_summary.get("error"):
                st.warning(
                    f"Gemini is currently unavailable ({sanitize_log_text(active_summary['error'], max_len=160)}). "
                    "Using deterministic fleet summary."
                )

            if active_summary.get("source") == "gemini":
                st.markdown("#### Gemini Fleet Summary")
                st.info(active_summary["summary_text"])
            else:
                st.markdown("#### Deterministic Fleet Summary")
                st.write(active_summary["summary_text"])

            try:
                fleet_pdf_downloader = build_fleet_pdf_download_fn(
                    fleet_report_data=fleet_report_data,
                    dataset_label=dataset_label,
                    dataset_signature=dataset_signature,
                    ai_payload=cached_fleet_ai,
                )
                with top_dl_col:
                    st.download_button(
                        label="Download Fleet PDF Report",
                        data=fleet_pdf_downloader,
                        file_name="fleet_maintenance_intelligence_report.pdf",
                        mime="application/pdf",
                        type="primary",
                        key=f"download_fleet_pdf_{bundle['source_id']}",
                    )
            except Exception as exc:
                log_safe_event(
                    logger,
                    logging.ERROR,
                    "fleet_pdf_button_error",
                    source=bundle.get("source_id", "unknown"),
                    exc_type=type(exc).__name__,
                )
                with top_dl_col:
                    st.error("Fleet PDF export is currently unavailable.")
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="overview_fleet_report",
            source=bundle.get("source_id", "unknown"),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to render Fleet Maintenance Intelligence Report for this dataset.")


def _has_valid_gemini_provenance(payload, expected_motor_id, expected_urgency):
    """Return True only when a Gemini payload carries exact matching motor_id and urgency."""
    if not isinstance(payload, dict) or payload.get("source") != "gemini":
        return True
    if not isinstance(expected_motor_id, str) or not expected_motor_id.strip():
        return False
    if not isinstance(expected_urgency, str) or not expected_urgency.strip():
        return False
    ai_motor = payload.get("motor_id")
    ai_urgency = payload.get("urgency")
    if not isinstance(ai_motor, str) or not ai_motor.strip():
        return False
    if not isinstance(ai_urgency, str) or not ai_urgency.strip():
        return False
    return (
        ai_motor.strip() == expected_motor_id.strip()
        and ai_urgency.strip() == expected_urgency.strip()
    )


def render_ai_insights_section(
    selected_motor,
    selected_df,
    motor_analysis,
    latest_ts,
    dataset_signature,
    source_id,
    decision=None,
):
    """Render deterministic baseline insights and on-demand cached advisory Gemini explanation."""
    st.subheader("AI Maintenance Insights")
    st.caption(
        "Deterministic Python rules govern urgency, status, and actions; Gemini provides an optional advisory explanation only when you click the button."
    )

    # Always compute deterministic rule-based explanation first (zero API calls)
    baseline = generate_maintenance_explanation(motor_analysis)
    decision_valid = _is_valid_decision_payload(decision, expected_motor_id=selected_motor)
    dec_sig = _decision_payload_signature(decision) if decision_valid else "invalid_or_none"
    cache = st.session_state.setdefault("ai_explanations", {})
    cache_key = f"motor::{dataset_signature}::{selected_motor}::{dec_sig}"
    cached_ai = lru_cache_get(cache, cache_key)
    if isinstance(cached_ai, dict) and cached_ai.get("source") == "gemini":
        if not decision_valid or not _has_valid_gemini_provenance(
            cached_ai, selected_motor, decision["urgency"]
        ):
            cached_ai = None

    is_decision_trusted = bool(decision.get("is_analysis_trusted")) if decision_valid else False
    is_verify_telemetry = (
        decision.get("urgency") == URGENCY_VERIFY_TELEMETRY
        if decision_valid
        else False
    )
    ai_eligible = decision_valid and is_decision_trusted and not is_verify_telemetry

    guard_state = _get_gemini_guard_state()
    guard_status = get_gemini_guard_status(guard_state)
    client_manager = _get_gemini_client_manager()

    with st.container(border=True):
        # Status header badge showing whether output is Rule-Based or Gemini Advisory AI
        badge_col, action_col = st.columns([3, 2])
        with badge_col:
            if ai_eligible and cached_ai and cached_ai.get("source") == "gemini":
                st.badge("Gemini AI — Advisory", color="blue")
                st.caption(
                    f"Model: {cached_ai.get('model')} | Authoritative Urgency: {decision['urgency']} · Status: {decision['overall_status']}"
                )
            elif cached_ai and cached_ai.get("source") == "fallback":
                st.badge("Rule-Based Fallback", color="orange")
                st.caption(
                    f"Urgency: {decision['urgency']} · Status: {decision['overall_status']}"
                    if decision_valid
                    else f"Status remains {motor_analysis['overall_status']}"
                )
            else:
                st.badge("Rule-Based Baseline", color="green")
                st.caption("Deterministic assessment (no AI call made yet)")

        with action_col:
            button_label = (
                "Regenerate AI Explanation"
                if cache_key in cache
                else "Generate AI Explanation"
            )
            button_type = "secondary" if cache_key in cache else "primary"
            generate_clicked = st.button(
                button_label,
                key=f"ai_btn_{source_id}_{selected_motor}",
                type=button_type,
                disabled=(not guard_status["allowed"] or not ai_eligible),
            )

        if not ai_eligible:
            if not decision_valid:
                st.caption(
                    "Gemini explanation is disabled because a valid deterministic maintenance decision is unavailable."
                )
            elif is_verify_telemetry:
                st.caption(
                    "Gemini explanation is disabled for 'Verify Telemetry First' decisions until telemetry verification is completed."
                )
            else:
                st.caption(
                    "Gemini explanation is disabled because telemetry analysis is marked UNTRUSTED."
                )

        _render_gemini_guard_banner(guard_status)

        if generate_clicked and ai_eligible:
            try:
                with st.spinner(f"Generating Gemini maintenance briefing for {selected_motor}..."):
                    ai_result = generate_gemini_decision_explanation(
                        decision,
                        guard_state=guard_state,
                        client_manager=client_manager,
                    )
                if not isinstance(ai_result, dict) or not ai_result.get("source"):
                    ai_result = {
                        "source": "fallback",
                        "model": None,
                        "ai_explanation": None,
                        "error": "Gemini returned an invalid explanation payload; showing deterministic rule-based explanation.",
                        "blocked_by_guard": False,
                    }
                if not (
                    ai_result.get("blocked_by_guard")
                    and isinstance(cached_ai, dict)
                    and cached_ai.get("source") == "gemini"
                ):
                    lru_cache_set(
                        cache,
                        cache_key,
                        ai_result,
                        max_entries=MAX_AI_MOTOR_CACHE_ENTRIES,
                    )
                log_safe_event(
                    logger,
                    logging.INFO,
                    "gemini_motor_explanation_completed",
                    motor_id=sanitize_log_text(selected_motor, max_len=64),
                    outcome=ai_result.get("source", "unknown"),
                )
                st.rerun()
            except Exception as exc:
                log_safe_event(
                    logger,
                    logging.ERROR,
                    "gemini_motor_explanation_failed",
                    motor_id=sanitize_log_text(selected_motor, max_len=64),
                    exc_type=type(exc).__name__,
                )
                st.warning(
                    "Gemini explanation encountered an error. "
                    "Showing deterministic rule-based explanation instead."
                )

        active_result = cache.get(cache_key)
        if isinstance(active_result, dict) and active_result.get("source") == "gemini":
            if not decision_valid or not _has_valid_gemini_provenance(
                active_result, selected_motor, decision["urgency"]
            ):
                active_result = None

        if motor_analysis.get("is_analysis_trusted") is False:
            st.error(
                motor_analysis.get("trust_summary")
                or "Data quality is UNTRUSTED. Verify sensor readings before relying on AI or rule-based insights."
            )

        # Show non-fatal fallback notice if Gemini failed
        if isinstance(active_result, dict) and active_result.get("source") == "fallback" and active_result.get("error"):
            st.warning(
                f"Gemini is currently unavailable ({sanitize_log_text(active_result['error'], max_len=160)}). "
                "Showing deterministic rule-based explanation."
            )

        # Show Gemini narrative ONLY in a clearly separated advisory block (never authoritative)
        ai_narrative = (
            active_result.get("ai_explanation")
            if ai_eligible
            and isinstance(active_result, dict)
            and active_result.get("source") == "gemini"
            else None
        )
        if isinstance(ai_narrative, str) and ai_narrative.strip():
            st.markdown("#### AI Narrative — Advisory Only")
            st.caption(
                "Advisory summary generated by Gemini from the deterministic Python decision above. "
                "Gemini does not determine urgency, maintenance status, trust, or recommended actions."
            )
            st.info(ai_narrative.strip())

        # Always keep deterministic findings, possible causes, authoritative action, and disclaimer visible
        display_findings = baseline["findings"]
        if decision_valid:
            display_action = decision["recommended_action"].strip()
        elif motor_analysis.get("is_analysis_trusted") is False:
            display_action = (
                f"UNTRUSTED TELEMETRY — Verify sensor integrity before acting on raw status "
                f"'{motor_analysis['overall_status']}'."
            )
        else:
            st.warning(
                f"Deterministic maintenance decision is unavailable or invalid for {selected_motor}. "
                "No maintenance clearance is asserted; regenerate the deterministic decision before taking action."
            )
            display_action = (
                "Deterministic decision details unavailable — no authoritative maintenance "
                "decision or maintenance clearance is being asserted. Verify raw telemetry "
                "and regenerate the deterministic decision before taking action."
            )

        st.markdown("#### Deterministic Findings")
        for finding in display_findings:
            st.markdown(f"- {finding}")

        if baseline["possible_causes_to_investigate"]:
            st.markdown("#### Possible Causes to Investigate")
            for cause in baseline["possible_causes_to_investigate"]:
                st.markdown(f"- {cause}")

        st.divider()
        st.markdown(f"**Recommended Action:** {display_action}")
        st.caption(decision["disclaimer"].strip() if decision_valid else baseline["disclaimer"])


def render_motor_data_quality_panel(selected_motor, motor_quality):
    """Render per-motor data quality score, reliability status, and transparent deductions."""
    if not isinstance(motor_quality, dict):
        return

    st.subheader("Data Quality & Sensor Reliability Check")
    q_cat = motor_quality.get("quality_category", "Unknown")
    q_score = motor_quality.get("quality_score", 0.0)
    is_trusted = bool(motor_quality.get("is_analysis_trusted", True))

    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Quality Score", f"{q_score}/100")
        m2.metric("Quality Category", q_cat)
        m3.metric("Analysis Trust", "Trusted" if is_trusted else "UNTRUSTED")
        m4.metric(
            "Flagged Issues",
            sum(motor_quality.get("issue_counts", {}).values()),
        )

        if not is_trusted:
            st.error(motor_quality.get("trust_summary"))
        elif q_cat == "Fair":
            st.warning(motor_quality.get("trust_summary"))
        else:
            st.success(motor_quality.get("trust_summary"))

        with st.expander(f"Inspect {selected_motor} Quality Findings & Score Breakdown"):
            st.markdown("**Findings:**")
            for finding in motor_quality.get("findings", []):
                st.markdown(f"- {finding}")

            breakdown = motor_quality.get("score_breakdown", [])
            if breakdown:
                st.markdown("**Transparent Score Deductions (Illustrative Settings):**")
                st.dataframe(breakdown, width="stretch", hide_index=True)

            st.caption(
                f"Freshness check status: {motor_quality.get('freshness_check_status')} | "
                f"{motor_quality.get('settings_disclaimer')}"
            )


def _find_motor_priority_info(priority_queue, motor_id):
    """Return matching priority entry for motor_id from fleet priority_queue, or None."""
    if not isinstance(priority_queue, list):
        return None
    for item in priority_queue:
        if isinstance(item, dict) and item.get("motor_id") == motor_id:
            return item
    return None


def _build_motor_decision_for_detail(
    selected_analysis,
    history_data,
    trend_dynamics,
    persistence_data,
    sensor_metrics,
    priority_info,
    history_failed=False,
):
    """Build deterministic maintenance decision for motor detail without calling Gemini."""
    decision = build_maintenance_decision(
        motor_analysis=selected_analysis,
        history=history_data,
        trend_dynamics=trend_dynamics,
        persistence=persistence_data,
        sensor_metrics=sensor_metrics,
        priority_info=priority_info,
        data_quality=(
            selected_analysis.get("data_quality")
            if isinstance(selected_analysis, dict)
            else None
        ),
    )
    if (history_failed or history_data is None) and isinstance(decision, dict):
        if decision.get("urgency") != URGENCY_VERIFY_TELEMETRY:
            decision["urgency"] = URGENCY_VERIFY_TELEMETRY
            decision["urgency_level"] = URGENCY_LEVEL_ORDER[URGENCY_VERIFY_TELEMETRY]
            decision["detected_pattern"] = "historical_monitoring_unavailable"
            decision["recommended_action"] = (
                "Verify raw sensor telemetry, historical continuity, wiring, missing channels, "
                "reading counts, and zero-baseline records before making maintenance decisions."
            )
            reason_note = (
                f"Urgency defaulted conservatively to '{URGENCY_VERIFY_TELEMETRY}' because "
                "historical monitoring was unavailable during analysis; no healthy baseline is assumed."
            )
            decision["reasoning"] = [reason_note] + list(decision.get("reasoning") or [])
            decision["evidence"] = list(decision.get("evidence") or []) + [
                "Historical monitoring computation failed; baseline history and persistence could not be verified."
            ]
            decision["conflicting_evidence"] = list(
                decision.get("conflicting_evidence") or []
            ) + [
                "Historical monitoring failed during dashboard render; active status alone does not replace historical verification."
            ]
            checklist = list(decision.get("inspection_checklist") or [])
            if not any(
                isinstance(step, dict) and step.get("category") == "Telemetry Verification"
                for step in checklist
            ):
                checklist.insert(
                    0,
                    {
                        "category": "Telemetry Verification",
                        "priority": "Required First",
                        "check": (
                            "Verify historical telemetry records and timestamps before acting on "
                            "single-point motor status."
                        ),
                        "trigger_reason": "Historical monitoring failed or returned unavailable.",
                    },
                )
            decision["inspection_checklist"] = checklist
            decision["deterministic_summary"] = (
                f"{decision['motor_id']} is classified as '{URGENCY_VERIFY_TELEMETRY}' "
                f"(observed overall status: {decision['overall_status']}; "
                f"persistence: {decision['persistence_status']}; "
                f"pattern: {decision['detected_pattern']}). {reason_note} "
                f"{decision['recommended_action']}"
            )
    return decision


def _is_valid_decision_payload(decision, expected_motor_id=None):
    """Return True when decision dict passes canonical validation for expected_motor_id."""
    raw_fair_min = DEFAULT_QUALITY_CONFIG.get("category_thresholds", {}).get("fair_min", 60.0)
    is_valid, _ = validate_decision_payload(
        decision,
        expected_motor_id=expected_motor_id,
        fair_min_threshold=raw_fair_min,
        require_disclaimer=True,
    )
    return is_valid


def render_maintenance_decision_card(selected_motor, decision):
    """Render the authoritative Python-generated deterministic maintenance decision card."""
    st.subheader("Maintenance Decision")
    st.caption(
        "Authoritative maintenance decision generated deterministically by Python rules "
        "(computed without Gemini)."
    )

    if not _is_valid_decision_payload(decision, expected_motor_id=selected_motor):
        with st.container(border=True):
            st.error(
                f"Deterministic maintenance decision is unavailable or invalid for {selected_motor}. "
                "Verify raw telemetry and Data Quality findings manually; no healthy status or "
                "maintenance clearance is assumed."
            )
        return

    overall_status = decision["overall_status"].strip()
    urgency = decision["urgency"].strip()
    urgency_level = decision["urgency_level"]
    is_trusted = decision["is_analysis_trusted"]
    q_score = decision.get("data_quality_score")
    q_cat = decision.get("data_quality_category")
    persistence_status = decision.get("persistence_status")
    persistent_sensors = [
        str(s).strip()
        for s in (decision.get("persistent_sensors") or [])
        if isinstance(s, str) and s.strip()
    ]
    detected_pattern = decision.get("detected_pattern")
    recommended_action = decision["recommended_action"].strip()
    deterministic_summary = decision["deterministic_summary"].strip()
    evidence = [e for e in decision["evidence"] if isinstance(e, str) and e.strip()]
    reasoning = [r for r in decision["reasoning"] if isinstance(r, str) and r.strip()]
    conflicting_evidence = [
        c for c in decision["conflicting_evidence"] if isinstance(c, str) and c.strip()
    ]
    checklist = [s for s in decision["inspection_checklist"] if isinstance(s, dict)]
    disclaimer = decision["disclaimer"].strip()

    with st.container(border=True):
        c_urg, c_status, c_auth = st.columns([2, 2, 2])
        with c_urg:
            st.badge(
                f"Urgency: {urgency} (Level {urgency_level})",
                color=URGENCY_BADGE_COLOR.get(urgency, "gray"),
            )
        with c_status:
            st.badge(
                f"Maintenance Status: {overall_status}",
                color=STATUS_BADGE_COLOR.get(overall_status, "gray"),
            )
        with c_auth:
            st.badge("Authoritative Python Decision", color="blue")

        meta_parts = [f"Analysis Trust: {'Trusted' if is_trusted else 'UNTRUSTED'}"]
        if isinstance(q_cat, str) and q_cat.strip():
            if q_score is not None:
                meta_parts.append(f"Quality: {q_cat.strip()} ({q_score}/100)")
            else:
                meta_parts.append(f"Quality: {q_cat.strip()}")
        if isinstance(persistence_status, str) and persistence_status.strip():
            pers_label = persistence_status.strip()
            if persistent_sensors:
                pers_label += f" ({', '.join(persistent_sensors)})"
            meta_parts.append(f"Persistence: {pers_label}")
        if isinstance(detected_pattern, str) and detected_pattern.strip():
            meta_parts.append(f"Pattern: {detected_pattern.strip()}")
        st.caption(" | ".join(meta_parts))

        if urgency == URGENCY_VERIFY_TELEMETRY:
            st.warning(
                "Verify Telemetry First: Deterministic rules paused maintenance clearance until "
                "sensor reliability, channel coverage, or historical continuity is verified."
            )
        elif not is_trusted:
            st.error(
                "UNTRUSTED TELEMETRY DECISION: Telemetry analysis is marked UNTRUSTED; "
                "verify sensor integrity before acting on this status."
            )

        st.markdown("#### Deterministic Explanation")
        st.write(deterministic_summary)
        if reasoning:
            st.markdown("**Decision Rationale:**")
            for item in reasoning:
                st.markdown(f"- {item}")

        st.markdown(f"**Recommended Action:** {recommended_action}")

        if evidence:
            st.markdown("**Supporting Evidence:**")
            for item in evidence:
                st.markdown(f"- {item}")

        if conflicting_evidence:
            st.markdown("**Conflicting Evidence / Uncertainty:**")
            for item in conflicting_evidence:
                st.markdown(f"- {item}")

        if checklist:
            with st.expander(f"Inspection Checklist ({len(checklist)} item(s))", expanded=False):
                for step in checklist:
                    prio = step.get("priority", "Standard")
                    cat = step.get("category", "Inspection")
                    chk = step.get("check", "")
                    trig = step.get("trigger_reason", "")
                    line = f"- **[{prio}] {cat}:** {chk}"
                    if isinstance(trig, str) and trig.strip():
                        line += f" *(Trigger: {trig.strip()})*"
                    st.markdown(line)

        st.caption(disclaimer)


def render_motor_analytics_section(bundle):
    """Render Motor Selector, Reliability Check, Summary Statistics, AI Insights, and Table."""
    render_active_dataset_banner(bundle)
    st.subheader("Motor Analytics")
    st.caption(
        "Inspect individual motor reliability checks, envelope summary metrics, on-demand AI synthesis, and anomaly history."
    )

    motor_ids = bundle["motor_ids"]
    if not motor_ids:
        st.info(
            "No valid motor IDs were found in the active dataset. "
            "Verify `motor_id` values on the Dataset or Data Audit page."
        )
        return

    source_df = bundle["source_df"]
    analytics_df = bundle["analytics_df"]
    stats_df = bundle["statistics"]
    motor_analyses = bundle["motor_analyses"]
    latest_ts = bundle["latest_ts"]
    dataset_signature = bundle["dataset_signature"]
    dataset_label = bundle["dataset_label"]
    source_id = bundle["source_id"]

    sel_col, meta_col = st.columns([2, 3])
    with sel_col:
        selected_motor = st.selectbox("Select Motor", motor_ids, key="analytics_motor")
    selected_analysis = motor_analyses[selected_motor]
    with meta_col:
        sel_status = selected_analysis.get("overall_status", "Insufficient Data")
        sel_color = STATUS_BADGE_COLOR.get(sel_status, "gray")
        st.caption("Selected Motor Posture")
        st.badge(f"{selected_motor} · {sel_status}", color=sel_color)

    try:
        render_motor_data_quality_panel(
            selected_motor,
            selected_analysis.get("data_quality"),
        )
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="motor_data_quality_panel",
            motor_id=sanitize_log_text(selected_motor, max_len=64),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to display motor data quality details.")

    st.divider()
    selected_stats = stats_df.iloc[0:0]
    try:
        top_left, top_right = st.columns([1, 2])
        with top_left:
            render_motor_card(selected_motor, selected_analysis)

        with top_right:
            selected_stats = stats_df[stats_df["motor_id"] == selected_motor]
            if selected_stats.empty:
                st.info(
                    f"No numeric telemetry summary statistics available for {selected_motor}. "
                    "Inspect Sensor Readings History below for raw values."
                )
            else:
                st.caption("Telemetry Envelope Summary")
                row = selected_stats.iloc[0]
                r1 = st.columns(4)
                r1[0].metric("Avg Temperature", _format_metric_value(row["avg_temperature"], "°C"))
                r1[1].metric("Max Temperature", _format_metric_value(row["max_temperature"], "°C"))
                r1[2].metric("Avg Vibration", _format_metric_value(row["avg_vibration"], "mm/s"))
                r1[3].metric("Max Vibration", _format_metric_value(row["max_vibration"], "mm/s"))

                r2 = st.columns(3)
                r2[0].metric("Avg RPM", _format_metric_value(row["avg_rpm"], "RPM"))
                r2[1].metric("Min RPM", _format_metric_value(row["min_rpm"], "RPM"))
                r2[2].metric("Max RPM", _format_metric_value(row["max_rpm"], "RPM"))
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="motor_summary_cards",
            motor_id=sanitize_log_text(selected_motor, max_len=64),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to render motor status and summary statistics. No healthy status is assumed.")

    selected_analytics_df = _filter_motor_rows(analytics_df, selected_motor).reset_index(drop=True)
    selected_display_df = _filter_motor_rows(source_df, selected_motor).reset_index(drop=True)

    motor_detail_cache = _get_session_cache_dict("_motor_detail_cache")
    motor_detail_key = f"{dataset_signature}::{selected_motor}"
    history_failed = False
    if isinstance(motor_detail_cache, dict) and motor_detail_key in motor_detail_cache:
        _record_cache_stat("motor_history_hits")
        motor_detail = motor_detail_cache[motor_detail_key]
    else:
        _record_cache_stat("motor_history_misses")
        try:
            sensor_metrics = summarize_motor_metrics(selected_analytics_df)
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "dashboard_section_error",
                section="motor_sensor_metrics",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            sensor_metrics = {}
        try:
            history_data = analyze_motor_history(analytics_df, selected_motor)
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "dashboard_section_error",
                section="motor_historical_monitoring",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            history_data = None
            history_failed = True
        try:
            trend_dynamics = analyze_motor_trend_dynamics(analytics_df, selected_motor)
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "dashboard_section_error",
                section="motor_trend_dynamics",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            trend_dynamics = None
        if not history_failed and history_data is not None:
            try:
                persistence_data = analyze_motor_persistence(
                    analytics_df, selected_motor, history=history_data
                )
            except Exception as exc:
                log_safe_event(
                    logger,
                    logging.ERROR,
                    "dashboard_section_error",
                    section="motor_persistence",
                    motor_id=sanitize_log_text(selected_motor, max_len=64),
                    exc_type=type(exc).__name__,
                )
                persistence_data = None
        else:
            persistence_data = None
        priority_info = _find_motor_priority_info(bundle.get("priority_queue"), selected_motor)
        try:
            decision_data = _build_motor_decision_for_detail(
                selected_analysis=selected_analysis,
                history_data=history_data,
                trend_dynamics=trend_dynamics,
                persistence_data=persistence_data,
                sensor_metrics=sensor_metrics,
                priority_info=priority_info,
                history_failed=history_failed,
            )
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "dashboard_section_error",
                section="motor_maintenance_decision",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            decision_data = None
        motor_detail = {
            "sensor_metrics": sensor_metrics,
            "history": history_data,
            "trend_dynamics": trend_dynamics,
            "persistence": persistence_data,
            "decision": decision_data,
        }
        if isinstance(motor_detail_cache, dict) and not history_failed and sensor_metrics:
            if len(motor_detail_cache) >= 32:
                motor_detail_cache.pop(next(iter(motor_detail_cache)))
            motor_detail_cache[motor_detail_key] = motor_detail

    st.divider()
    try:
        render_maintenance_decision_card(selected_motor, motor_detail.get("decision"))
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="motor_maintenance_decision_card",
            motor_id=sanitize_log_text(selected_motor, max_len=64),
            exc_type=type(exc).__name__,
        )
        st.error(
            f"Unable to render the deterministic maintenance decision for {selected_motor}. "
            "No healthy status is assumed."
        )

    st.divider()
    try:
        render_ai_insights_section(
            selected_motor,
            selected_analytics_df,
            motor_analyses[selected_motor],
            latest_ts,
            dataset_signature=dataset_signature,
            source_id=source_id,
            decision=motor_detail.get("decision"),
        )
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="motor_ai_insights",
            motor_id=sanitize_log_text(selected_motor, max_len=64),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to render maintenance insights for this motor.")

    # Export PDF maintenance report for the selected motor lazily without eager builds or Gemini calls
    st.divider()
    export_col1, export_col2 = st.columns([3, 1])
    with export_col1:
        st.markdown("#### Maintenance Report Export")
        st.caption(
            f"Download a PDF maintenance report for {selected_motor} ({dataset_label}) using "
            "current telemetry and your cached AI or rule-based explanation."
        )
    with export_col2:
        try:
            selected_stats_dict = (
                selected_stats.iloc[0].to_dict() if not selected_stats.empty else None
            )
            active_dec = motor_detail.get("decision")
            dec_valid = _is_valid_decision_payload(active_dec, expected_motor_id=selected_motor)
            dec_sig = _decision_payload_signature(active_dec) if dec_valid else "invalid_or_none"
            cache_key = f"motor::{dataset_signature}::{selected_motor}::{dec_sig}"
            cached_explanation = st.session_state.get("ai_explanations", {}).get(cache_key)
            if isinstance(cached_explanation, dict) and cached_explanation.get("source") == "gemini":
                if not dec_valid or not _has_valid_gemini_provenance(
                    cached_explanation, selected_motor, active_dec["urgency"]
                ):
                    cached_explanation = None
            motor_pdf_downloader = build_motor_pdf_download_fn(
                selected_motor=selected_motor,
                motor_analysis=motor_analyses[selected_motor],
                sensor_metrics=motor_detail["sensor_metrics"],
                motor_stats=selected_stats_dict,
                explanation_payload=cached_explanation,
                dataset_label=dataset_label,
                dataset_signature=dataset_signature,
                maintenance_decision=active_dec,
            )
            st.download_button(
                label="Download PDF Report",
                data=motor_pdf_downloader,
                file_name=f"{selected_motor}_maintenance_report.pdf",
                mime="application/pdf",
                type="primary",
                key=f"download_pdf_{source_id}_{selected_motor}",
            )
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "motor_pdf_button_error",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            st.error("Motor PDF export is currently unavailable.")

    st.divider()
    if history_failed or motor_detail.get("history") is None:
        st.subheader("Historical Monitoring & Anomaly Trends")
        st.error("Unable to compute historical monitoring trends for this motor.")
    else:
        try:
            render_historical_monitoring_section(
                analytics_df,
                selected_motor,
                history=motor_detail["history"],
                trend_dynamics=motor_detail.get("trend_dynamics"),
                persistence=motor_detail.get("persistence"),
            )
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "dashboard_section_error",
                section="motor_historical_monitoring_render",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            st.error("Unable to render historical monitoring charts or timeline for this motor.")

    st.divider()
    st.markdown("#### Sensor Readings History")
    st.caption(f"Chronological source records filtered for {selected_motor}.")
    try:
        if selected_display_df.empty:
            st.info(f"No sensor readings recorded for {selected_motor} in the active dataset.")
        else:
            st.dataframe(selected_display_df, width="stretch", hide_index=True)
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="motor_readings_table",
            motor_id=sanitize_log_text(selected_motor, max_len=64),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to display the sensor readings table.")


def render_historical_monitoring_section(
    df,
    selected_motor,
    history=None,
    trend_dynamics=None,
    persistence=None,
):
    """Render deterministic trend indicators, anomaly counts, persistence, and timeline."""
    st.subheader("Historical Monitoring & Anomaly Timeline")
    st.caption(
        "Historical anomaly demonstrations based on expanding simulated baselines "
        "(not validated failure predictions)."
    )

    history = history if isinstance(history, dict) else analyze_motor_history(df, selected_motor)
    trend_dynamics = (
        trend_dynamics
        if isinstance(trend_dynamics, dict)
        else analyze_motor_trend_dynamics(df, selected_motor)
    )
    if persistence is None and isinstance(history, dict):
        try:
            persistence = assess_persistence_from_history(history)
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "dashboard_section_error",
                section="motor_persistence_render",
                motor_id=sanitize_log_text(selected_motor, max_len=64),
                exc_type=type(exc).__name__,
            )
            persistence = None
    counts = history["anomaly_counts_by_sensor"]
    trends = history["sensor_trends"]
    channel_dynamics = (
        trend_dynamics.get("channel_dynamics", {})
        if isinstance(trend_dynamics, dict)
        else {}
    )
    sensor_persistence_map = (
        persistence.get("sensor_persistence", {})
        if isinstance(persistence, dict)
        else {}
    )
    timeline = history["timeline"]

    # Anomaly counts by sensor
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Anomalies", history["total_anomalies"])
    c2.metric("Temperature Anomalies", counts.get("temperature", 0))
    c3.metric("Vibration Anomalies", counts.get("vibration", 0))
    c4.metric("RPM Anomalies", counts.get("rpm", 0))

    # Motor-level Anomaly Persistence Summary
    if isinstance(persistence, dict):
        overall_p = persistence.get("overall_persistence_status", "No Persistent Warning")
        p_color = PERSISTENCE_BADGE_COLOR.get(overall_p, "gray")
        req_count = persistence.get("required_count", 3)
        persistent_sensors = persistence.get("persistent_sensors") or []
        with st.container(border=True):
            p_hdr, p_badge_col = st.columns([3, 1])
            p_hdr.markdown("#### Anomaly Persistence Summary")
            with p_badge_col:
                st.badge(overall_p, color=p_color)

            if persistence.get("has_persistent_warning"):
                sensor_list_str = ", ".join(s.capitalize() for s in persistent_sensors)
                st.caption(
                    f"Sustained consecutive anomalies (>= {req_count} consecutive abnormal readings) "
                    f"detected on: {sensor_list_str} (distinct from isolated sudden spikes)."
                )
                reset_sensors = [
                    s.capitalize()
                    for s in persistent_sensors
                    if isinstance(sensor_persistence_map.get(s), dict)
                    and (
                        sensor_persistence_map[s].get("current_consecutive_anomalies", 0) == 0
                        or sensor_persistence_map[s].get("current_consecutive_anomalies", 0)
                        < sensor_persistence_map[s].get("max_consecutive_anomalies", 0)
                    )
                ]
                if reset_sensors:
                    st.caption(
                        f"Earlier persistent streak reset on {', '.join(reset_sensors)} after a "
                        "normal, missing, or invalid reading."
                    )
            elif history.get("total_anomalies", 0) > 0:
                st.caption(
                    f"Sudden or short-run anomalies only: no single sensor reached {req_count} "
                    "consecutive abnormal readings. No Persistent Warning is neutral and does not "
                    "indicate healthy equipment."
                )
            else:
                st.caption(
                    f"No anomaly events recorded; no consecutive persistence streak observed "
                    f"(threshold: {req_count} consecutive abnormal readings per sensor)."
                )

    # Sensor-specific trend indicators
    st.markdown("#### Sensor Condition Trends")
    trend_cols = st.columns(3)
    for col, (sensor_key, label, unit) in zip(
        trend_cols,
        [
            ("temperature", "Temperature", "°C"),
            ("vibration", "Vibration", "mm/s"),
            ("rpm", "RPM", "RPM"),
        ],
    ):
        trend_info = trends.get(sensor_key, {})
        direction = trend_info.get("direction", "Insufficient Data")
        badge_color = TREND_BADGE_COLOR.get(direction, "gray")
        earlier_avg = trend_info.get("earlier_avg")
        recent_avg = trend_info.get("recent_avg")
        dyn_info = channel_dynamics.get(sensor_key, {}) if isinstance(channel_dynamics, dict) else {}
        pers_info = (
            sensor_persistence_map.get(sensor_key, {})
            if isinstance(sensor_persistence_map, dict)
            else {}
        )

        with col:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.badge(direction, color=badge_color)
                if earlier_avg is not None and recent_avg is not None:
                    st.caption(
                        f"Earlier Avg: {earlier_avg} {unit} | Recent Avg: {recent_avg} {unit}"
                    )
                else:
                    st.caption("Requires at least 4 valid readings")

                if isinstance(dyn_info, dict) and dyn_info.get("valid_count", 0) >= 2:
                    spacing = dyn_info.get("timestamp_spacing") or {}
                    rate_obs = dyn_info.get("rate_per_observation")
                    rate_hr = dyn_info.get("rate_per_hour")
                    max_pos = dyn_info.get("maximum_positive_jump")
                    max_abs = dyn_info.get("maximum_absolute_jump")
                    max_drop = dyn_info.get("maximum_drop")

                    if rate_obs is not None:
                        if spacing.get("supports_time_rate") and rate_hr is not None:
                            st.caption(
                                f"Avg Change: {rate_obs:+.2f} {unit}/reading "
                                f"({rate_hr:+.2f} {unit}/hr · {spacing.get('interval_seconds')}s cadence)"
                            )
                        else:
                            spacing_label = str(spacing.get("status") or "irregular").replace("_", " ")
                            st.caption(
                                f"Avg Change: {rate_obs:+.2f} {unit}/reading ({spacing_label})"
                            )

                    if max_pos is not None and max_abs is not None:
                        jump_parts = [f"Max Positive Jump: {max_pos:+.2f} {unit}"]
                        if max_drop is not None and max_drop > 0:
                            jump_parts.append(f"Max Drop: -{max_drop:.2f} {unit}")
                        elif max_abs != abs(max_pos):
                            jump_parts.append(f"Max Abs Step: {max_abs:.2f} {unit}")
                        st.caption(" | ".join(jump_parts))

                if isinstance(pers_info, dict) and pers_info:
                    s_pers_status = pers_info.get("status", "No Persistent Warning")
                    s_pers_color = PERSISTENCE_BADGE_COLOR.get(s_pers_status, "gray")
                    curr_streak = pers_info.get("current_consecutive_anomalies", 0)
                    max_streak = pers_info.get("max_consecutive_anomalies", 0)
                    req_n = pers_info.get("required_count", 3)

                    st.badge(f"Persistence: {s_pers_status}", color=s_pers_color)
                    st.caption(
                        f"Consecutive Streak: {curr_streak} current | {max_streak} max (threshold {req_n})"
                    )
                    if pers_info.get("is_persistent") and curr_streak == 0:
                        st.caption(
                            "Historical persistent streak reset after a later non-anomaly or missing/invalid reading."
                        )
                    elif pers_info.get("is_persistent") and curr_streak < max_streak:
                        st.caption(
                            f"Earlier persistent streak (max {max_streak}) reset before current {curr_streak}-reading run."
                        )
                    elif not pers_info.get("is_persistent") and max_streak > 0:
                        st.caption(
                            "Short-run / sudden anomaly below persistence threshold (resets on non-anomaly)."
                        )

    # Chronological anomaly event table
    st.markdown("#### Chronological Anomaly Timeline")
    if not timeline:
        st.info(f"No historical anomaly events detected for {selected_motor}.")
    else:
        timeline_rows = [
            {
                "Timestamp": event["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                "Sensor": event["sensor"].capitalize(),
                "Reading": event["reading"],
                "% Deviation": event["pct_deviation"],
                "Threshold (%)": event["threshold"],
            }
            for event in timeline
        ]
        st.dataframe(timeline_rows, width="stretch", hide_index=True)

    # Historical status progression across timestamps
    with st.expander("View Historical Status Progression"):
        progression_rows = [
            {
                "Timestamp": entry["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                "Overall Status": entry["overall_status"],
                "Temperature": entry["sensor_results"].get("temperature", "N/A"),
                "Vibration": entry["sensor_results"].get("vibration", "N/A"),
                "RPM": entry["sensor_results"].get("rpm", "N/A"),
            }
            for entry in history["status_history"]
        ]
        st.dataframe(progression_rows, width="stretch", hide_index=True)


def render_sensor_trends_section(bundle):
    """Render the three interactive Plotly charts with all-motor / single-motor filter."""
    render_active_dataset_banner(bundle)
    st.subheader("Sensor Trends")
    st.caption(
        "Compare temperature, vibration, and rotational speed curves across all motors or isolate a single unit."
    )

    charts = bundle["charts"]
    motor_ids = bundle["motor_ids"]
    if not motor_ids:
        st.info("No valid motor IDs found in the active dataset; displaying available empty-state charts.")
        for key in ["temperature", "vibration", "rpm"]:
            try:
                styled_fig = style_chart(charts[key], "Compare All Motors", None)
                st.plotly_chart(styled_fig, width="stretch")
            except Exception as exc:
                log_safe_event(
                    logger,
                    logging.ERROR,
                    "dashboard_section_error",
                    section="sensor_trends_chart",
                    channel=key,
                    exc_type=type(exc).__name__,
                )
                st.error(f"Unable to render the {key} trend chart.")
        return

    with st.container(border=True):
        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            chart_mode = st.segmented_control(
                "Comparison Mode",
                options=["Compare All Motors", "Filter to One Motor"],
                default="Compare All Motors",
                key=f"trend_mode_{bundle['source_id']}",
            )
            if chart_mode is None:
                chart_mode = "Compare All Motors"

        selected_motor = motor_ids[0]
        with ctrl_col2:
            if chart_mode == "Filter to One Motor":
                selected_motor = st.selectbox("Focus Motor", motor_ids, key="trend_motor")
            else:
                st.caption(f"Displaying {len(motor_ids)} active motor trace(s) simultaneously.")

    for key in ["temperature", "vibration", "rpm"]:
        try:
            styled_fig = style_chart(charts[key], chart_mode, selected_motor)
            st.plotly_chart(styled_fig, width="stretch")
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "dashboard_section_error",
                section="sensor_trends_chart",
                channel=key,
                exc_type=type(exc).__name__,
            )
            st.error(f"Unable to render the {key} trend chart.")


def render_dataset_section(bundle):
    """Render Dataset metadata metrics, raw quality validation status, and preview table."""
    render_active_dataset_banner(bundle)
    st.subheader("Dataset Overview")
    st.caption(
        "Inspection of active dataset schema coverage, pre-analysis telemetry reliability, and raw records."
    )

    source_df = bundle["source_df"]
    motor_ids = bundle["motor_ids"]
    fleet_quality = bundle["quality_results"]
    latest_ts = bundle["latest_ts"]

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Dataset Name", bundle["dataset_name"])
    d2.metric("Total Records", len(source_df))
    d3.metric("Unique Motors", len(motor_ids))
    d4.metric("Latest Timestamp", latest_ts)
    if isinstance(fleet_quality, dict):
        d5.metric("Avg Quality Score", f"{fleet_quality.get('fleet_average_score', 0.0)}/100")
    else:
        d5.metric("Avg Quality Score", "N/A")

    st.divider()
    try:
        if isinstance(fleet_quality, dict) and fleet_quality.get("summary_rows"):
            st.markdown("#### Pre-Analysis Data Quality Summary")
            st.caption(
                "Per-motor missing values, duplicates, physical plausibility, and freshness check breakdown."
            )
            st.dataframe(fleet_quality["summary_rows"], width="stretch", hide_index=True)
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="dataset_quality_table",
            source=bundle.get("source_id", "unknown"),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to render pre-analysis data quality table.")

    st.markdown("#### Loaded Sensor Records")
    st.caption("Complete active telemetry table in chronological/source order.")
    try:
        if source_df.empty:
            st.info("The active dataset contains zero rows.")
        else:
            st.dataframe(source_df, width="stretch", hide_index=True)
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="dataset_records_table",
            source=bundle.get("source_id", "unknown"),
            exc_type=type(exc).__name__,
        )
        st.error("Unable to display dataset records table.")


def _stable_suggestion_key(suggestion):
    """Build a row-stable identifier independent of sequential list renumbering."""
    return (
        f"row{suggestion.get('row_number')}::"
        f"{suggestion.get('column')}::"
        f"{suggestion.get('issue_type')}"
    )


def _count_quality_categories(fleet_quality):
    """Count motors falling into each quality category."""
    counts = {"Good": 0, "Fair": 0, "Poor": 0, "Insufficient Data": 0}
    motor_quality = (
        fleet_quality.get("motor_quality", {})
        if isinstance(fleet_quality, dict)
        else {}
    )
    for rep in motor_quality.values():
        cat = rep.get("quality_category", "Insufficient Data")
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def _compute_issue_totals(fleet_quality, findings):
    """Aggregate issue counts across motors plus any row missing a motor_id."""
    totals = {
        "Missing": 0,
        "Invalid": 0,
        "Exact Duplicate": 0,
        "Duplicate Timestamp": 0,
        "Implausible": 0,
        "Suspected Spike": 0,
        "Suspected Flatline": 0,
        "Timestamp Gap": 0,
        "Stale Data": 0,
    }
    for item in findings or []:
        i_type = item.get("issue_type")
        if i_type in totals:
            totals[i_type] += 1
    return totals


def _init_audit_workspace_from_upload(file_bytes, filename):
    """Validate uploaded CSV once and construct isolated workspace state in memory."""
    fingerprint = f"{filename}::{len(file_bytes)}::{hashlib.sha256(file_bytes).hexdigest()}"
    existing = st.session_state.get("data_audit_workspace")
    if isinstance(existing, dict) and existing.get("fingerprint") == fingerprint:
        return existing

    validation = validate_and_load_uploaded_csv(file_bytes, filename)
    if not validation["is_valid"]:
        workspace = {
            "fingerprint": fingerprint,
            "is_valid": False,
            "validation": validation,
            "error": validation["error"],
            "metadata": validation.get("metadata") or {"filename": filename, "size_bytes": len(file_bytes)},
            "raw_df": None,
            "initial_fleet_quality": None,
            "initial_findings": [],
            "initial_suggestions": [],
            "current_findings": [],
            "current_suggestions": [],
            "reviewed_df": None,
            "reviewed_fleet_quality": None,
            "audit_trail": [],
            "decision_log": [],
            "pending_previews": {},
            "applied_keys": {},
            "rejected_keys": {},
        }
        st.session_state["data_audit_workspace"] = workspace
        return workspace

    raw_df = validation["raw_df"]
    initial_quality = validation["fleet_quality"]
    initial_findings = build_audit_findings_table(raw_df, initial_quality)
    initial_suggestions = generate_correction_suggestions(
        raw_df, initial_quality, initial_findings
    )

    workspace = {
        "fingerprint": fingerprint,
        "is_valid": True,
        "validation": validation,
        "error": None,
        "metadata": validation["metadata"],
        "raw_df": raw_df,
        "initial_fleet_quality": initial_quality,
        "initial_findings": initial_findings,
        "initial_suggestions": initial_suggestions,
        "current_findings": list(initial_findings),
        "current_suggestions": list(initial_suggestions),
        "reviewed_df": None,
        "reviewed_fleet_quality": None,
        "audit_trail": [],
        "decision_log": [],
        "pending_previews": {},
        "applied_keys": {},
        "rejected_keys": {},
    }
    st.session_state["data_audit_workspace"] = workspace
    return workspace


def _get_working_audit_df(workspace):
    """Return current reviewed_df if edits exist, otherwise read-only raw_df."""
    rev = workspace.get("reviewed_df")
    if rev is not None:
        return rev
    return workspace.get("raw_df")


def _working_dataset_signature(workspace):
    """Identify current state of working dataset to invalidate stale previews safely."""
    base_df = _get_working_audit_df(workspace)
    trail_len = len(workspace.get("audit_trail") or [])
    row_len = len(base_df) if base_df is not None else 0
    return f"{trail_len}::{row_len}"


def _apply_single_audit_approval(
    workspace,
    suggestion,
    approved_value=None,
    confirm_warning=False,
    note="",
):
    """Apply one explicit user approval deterministically with rerun/stale-key protection."""
    stable_key = _stable_suggestion_key(suggestion)
    if stable_key in workspace["applied_keys"]:
        return False, "This correction has already been applied and is locked."

    base_df = _get_working_audit_df(workspace)
    row_idx = suggestion.get("row_index")
    if base_df is None or row_idx is None or row_idx not in base_df.index:
        return False, "Target row is no longer present in the reviewed dataset (stale suggestion)."

    decision = {
        "approved": True,
        "confirm_warning": bool(confirm_warning),
        "note": note,
    }
    if suggestion.get("action_type") != "remove_duplicate_row":
        decision["approved_value"] = approved_value

    existing_decisions = workspace.setdefault("decision_log", [])
    result = apply_approved_corrections(
        base_df,
        [suggestion],
        {suggestion["suggestion_id"]: decision},
        existing_audit_trail=workspace["audit_trail"],
        existing_decision_log=existing_decisions,
    )
    if result.get("unconfirmed_warnings"):
        return (
            False,
            "Suspicious value warnings require explicit checkbox confirmation before applying.",
        )
    if result["applied_count"] == 0:
        return False, "Enter a valid non-empty replacement value before applying."

    workspace["reviewed_df"] = result["reviewed_df"]
    workspace["reviewed_fleet_quality"] = result["reviewed_fleet_quality"]
    workspace["audit_trail"] = result["audit_trail"]
    workspace["decision_log"] = result["decision_log"]
    workspace["applied_keys"][stable_key] = result["audit_trail"][-1]
    workspace["rejected_keys"].pop(stable_key, None)
    workspace.setdefault("pending_previews", {}).pop(stable_key, None)

    # Refresh remaining findings/suggestions against reviewed_df while keeping audit trail intact
    refreshed_findings = build_audit_findings_table(
        workspace["reviewed_df"], workspace["reviewed_fleet_quality"]
    )
    workspace["current_findings"] = refreshed_findings
    workspace["current_suggestions"] = generate_correction_suggestions(
        workspace["reviewed_df"], workspace["reviewed_fleet_quality"], refreshed_findings
    )
    _prune_superseded_reviewed_caches(
        workspace.get("fingerprint"), len(workspace.get("audit_trail") or [])
    )
    return True, f"Recorded {result['audit_trail'][-1]['audit_id']}."


def _record_audit_rejection_or_deferral(
    workspace,
    suggestion,
    decision_type,
    candidate_value=None,
    validation_result=None,
    note="",
):
    """Record a Rejected or Deferred decision separately without changing reviewed_df."""
    stable_key = _stable_suggestion_key(suggestion)
    updated_log = record_decision_log_entry(
        suggestion,
        decision_type=decision_type,
        candidate_value=candidate_value,
        validation_result=validation_result,
        note=note,
        existing_decision_log=workspace.setdefault("decision_log", []),
    )
    workspace["decision_log"] = updated_log
    workspace["rejected_keys"][stable_key] = updated_log[-1]
    workspace.setdefault("pending_previews", {}).pop(stable_key, None)


def render_data_audit_section():
    """Render the isolated Dirty Data Audit & Recovery Workspace."""
    st.subheader("Dirty Data Audit & Recovery Workspace")
    st.caption(
        "Upload a separate machine sensor CSV to inspect quality issues, review conservative "
        "suggestions with explicit human approval, and export an audit report. The built-in "
        "project dataset and Gemini API are never modified or called here."
    )

    limit_mb = int(MAX_UPLOAD_BYTES / (1024 * 1024))
    uploaded_file = st.file_uploader(
        f"Upload Machine Sensor CSV (max {limit_mb} MB, {MAX_AUDIT_ROWS:,} rows)",
        type=["csv"],
        key="audit_csv_uploader",
    )

    col_up_info, col_up_reset = st.columns([4, 1])
    with col_up_reset:
        if "data_audit_workspace" in st.session_state and st.button(
            "Clear Session Audit", key="clear_audit_ws_btn"
        ):
            st.session_state.pop("data_audit_workspace", None)
            _clear_audit_and_analytics_caches(keep_builtin=True)
            st.session_state["active_dataset_source"] = DATASET_SOURCE_BUILTIN
            st.rerun()

    if uploaded_file is not None:
        try:
            file_bytes = uploaded_file.getvalue()
            prev_fp = (st.session_state.get("data_audit_workspace") or {}).get("fingerprint")
            workspace = _init_audit_workspace_from_upload(file_bytes, uploaded_file.name)
            log_safe_event(
                logger,
                logging.INFO if workspace.get("is_valid") else logging.WARNING,
                "upload_audit_initialized",
                is_valid=bool(workspace.get("is_valid")),
                rows=(workspace.get("metadata") or {}).get("row_count", 0),
                bytes=len(file_bytes),
            )
            if workspace.get("fingerprint") != prev_fp:
                _clear_audit_and_analytics_caches(keep_builtin=True)
                st.rerun()
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "upload_audit_init_failed",
                exc_type=type(exc).__name__,
            )
            st.error(
                "Unable to process the uploaded CSV file safely. "
                "Please check file format and re-upload."
            )
            return
    else:
        workspace = st.session_state.get("data_audit_workspace")

    if not isinstance(workspace, dict):
        with col_up_info:
            with st.container(border=True):
                st.markdown("#### Getting Started with Non-Destructive CSV Audit")
                st.caption(
                    "Upload a `.csv` file with columns `timestamp`, `motor_id`, `temperature`, "
                    "`vibration`, and `rpm`."
                )
                st.markdown(
                    "1. **Upload & Inspect** — Quality issues are detected without altering original data.\n"
                    "2. **Validate & Confirm** — Test proposed corrections against motor history before approval.\n"
                    "3. **Compare & Export** — Review before/after metrics and download Audit PDF/CSV reports."
                )
        return

    meta = workspace.get("metadata") or {}
    size_bytes = meta.get("size_bytes", 0) or 0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Uploaded Filename", str(meta.get("filename") or "N/A"))
    m2.metric("File Size", f"{size_bytes / 1024:.1f} KB ({size_bytes:,} B)")
    m3.metric("Row Count", f"{meta.get('row_count', 0):,}")
    m4.metric("Validation Status", "Valid CSV" if workspace["is_valid"] else "Failed")

    if not workspace["is_valid"]:
        st.error(f"Upload validation failed: {workspace['error']}")
        try:
            bad_pdf_downloader = build_invalid_audit_pdf_download_fn(
                validation_result=workspace["validation"],
                fingerprint=workspace.get("fingerprint", "invalid"),
                error_text=workspace.get("error"),
            )
            st.download_button(
                label="Download Validation Failure Audit PDF",
                data=bad_pdf_downloader,
                file_name="validation_failure_audit_report.pdf",
                mime="application/pdf",
                key="dl_invalid_audit_pdf",
            )
        except Exception as exc:
            log_safe_event(
                logger,
                logging.ERROR,
                "invalid_audit_pdf_button_error",
                exc_type=type(exc).__name__,
            )
            st.error("Validation audit PDF export is temporarily unavailable.")
        return

    raw_df = workspace["raw_df"]
    initial_quality = workspace["initial_fleet_quality"]
    initial_findings = workspace["initial_findings"]
    try:
        cat_counts = _count_quality_categories(initial_quality)
        issue_totals = _compute_issue_totals(initial_quality, initial_findings)

        # 2. Data Quality Overview (separate from machine health)
        st.divider()
        st.markdown("### 1. Data Quality Overview")
        if initial_quality["untrusted_motor_count"] > 0:
            st.warning(
                f"{initial_quality['untrusted_motor_count']} motor(s) failed telemetry reliability "
                "checks (Poor or Insufficient Data). Data quality is separate from machine health—"
                "do not present untrusted telemetry as a reliable health diagnosis."
            )

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Fleet Avg Quality Score", f"{initial_quality['fleet_average_score']}/100")
        q2.metric("Trusted Motors", initial_quality["trusted_motor_count"])
        q3.metric("Untrusted Motors", initial_quality["untrusted_motor_count"])
        q4.metric("Total Findings", len(initial_findings))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Good Motors", cat_counts["Good"])
        c2.metric("Fair Motors", cat_counts["Fair"])
        c3.metric("Poor Motors", cat_counts["Poor"])
        c4.metric("Insufficient Data", cat_counts["Insufficient Data"])
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="audit_quality_overview",
            exc_type=type(exc).__name__,
        )
        st.error("Unable to summarize uploaded dataset quality metrics.")

    if initial_quality.get("summary_rows"):
        st.dataframe(initial_quality["summary_rows"], width="stretch", hide_index=True)

    st.markdown("#### Issue Category Breakdown")
    breakdown_rows = [{"Issue Type": k, "Count": v} for k, v in issue_totals.items()]
    st.dataframe(breakdown_rows, width="stretch", hide_index=True)
    st.caption(QUALITY_SETTINGS_DISCLAIMER)

    # 3. Raw Data Inspection & Filters
    st.divider()
    st.markdown("### 2. Raw Data Inspection & Filters")
    motor_options = ["All"] + sorted(
        {item.get("motor_id", "") for item in initial_findings if item.get("motor_id")}
    )
    issue_options = ["All"] + sorted(
        {item.get("issue_type", "") for item in initial_findings if item.get("issue_type")}
    )

    f_col1, f_col2 = st.columns(2)
    selected_motor_filter = f_col1.selectbox(
        "Filter by Motor ID", motor_options, key="audit_filter_motor"
    )
    selected_issue_filter = f_col2.selectbox(
        "Filter by Issue Type", issue_options, key="audit_filter_issue"
    )

    filtered_findings = filter_audit_findings(
        initial_findings,
        motor_id=selected_motor_filter,
        issue_type=selected_issue_filter,
    )
    st.markdown(f"**Flagged Findings ({len(filtered_findings)}):**")
    if filtered_findings:
        finding_display = [
            {
                "CSV Row #": item["row_number"],
                "Motor ID": item["motor_id"],
                "Timestamp": item["timestamp"],
                "Column": item["column"],
                "Issue Type": item["issue_type"],
                "Original Raw Value": item["raw_value"],
                "Details": item["details"],
            }
            for item in filtered_findings
        ]
        st.dataframe(finding_display, width="stretch", hide_index=True)
    else:
        st.success("No audit findings match the selected filters.")

    affected_rows_df = get_affected_raw_rows(
        raw_df,
        initial_findings,
        motor_id=selected_motor_filter,
        issue_type=selected_issue_filter,
    )
    with st.expander("View Affected Original Uploaded Rows (Unmodified Raw Data)"):
        st.dataframe(affected_rows_df, width="stretch", hide_index=True)

    with st.expander("View Complete Original Uploaded CSV (Read-Only Raw Copy)"):
        raw_preview = raw_df.copy()
        raw_preview.insert(0, "row_number", [int(idx) + 1 for idx in raw_preview.index])
        st.dataframe(raw_preview, width="stretch", hide_index=True)

    # 4. Human-Approved Two-Step Correction Review Workspace
    st.divider()
    st.markdown("### 3. Correction Review & Intelligent Validation Workspace")
    st.caption(
        "Step 1 validates any proposed value against syntax, illustrative plausibility limits, "
        "and that motor's own neighboring/historical readings before changing data. "
        "Step 2 requires explicit human confirmation (with an extra confirmation check for warnings)."
    )

    current_suggestions = workspace["current_suggestions"]
    applied_keys = workspace["applied_keys"]
    rejected_keys = workspace["rejected_keys"]
    pending_previews = workspace.setdefault("pending_previews", {})
    decision_log = workspace.setdefault("decision_log", [])
    active_fingerprint = workspace["fingerprint"]
    working_df = _get_working_audit_df(workspace)
    current_working_sig = _working_dataset_signature(workspace)

    if not current_suggestions and not workspace["audit_trail"] and not decision_log:
        st.success("No issues require review in this uploaded CSV.")
    else:
        max_cards = 40
        if len(current_suggestions) > max_cards:
            st.info(
                f"Showing first {max_cards} pending items of {len(current_suggestions)}. "
                "Use filters or inspect the Audit Findings CSV for large datasets."
            )

        for sug in current_suggestions[:max_cards]:
            s_key = _stable_suggestion_key(sug)
            is_applied = s_key in applied_keys
            is_rejected = s_key in rejected_keys
            staged_preview = pending_previews.get(s_key)

            # Discard stale preview cleanly if working dataset changed
            if isinstance(staged_preview, dict) and (
                staged_preview.get("working_sig") != current_working_sig
                or sug.get("row_index") not in working_df.index
            ):
                pending_previews.pop(s_key, None)
                staged_preview = None

            with st.container(border=True):
                h_col1, h_col2, h_col3 = st.columns([2, 2, 1])
                h_col1.markdown(
                    f"**CSV Row #{sug['row_number']}** &nbsp;·&nbsp; `{sug['motor_id']}` &nbsp;·&nbsp; `{sug['column']}`"
                )
                h_col2.markdown(f"**Issue:** {sug['issue_type']}")
                with h_col3:
                    if is_applied:
                        st.badge("Approved & Locked", color="green")
                    elif is_rejected:
                        dec_lbl = rejected_keys[s_key].get("user_decision", "Rejected")
                        st.badge(f"{dec_lbl}", color="gray")
                    elif isinstance(staged_preview, dict):
                        v_stat = staged_preview["validation"]["status"]
                        v_color = {"Valid": "green", "Warning": "orange", "Invalid": "red"}.get(
                            v_stat, "gray"
                        )
                        st.badge(f"Preview: {v_stat}", color=v_color)
                    elif sug["action_type"] == "remove_duplicate_row":
                        st.badge("Duplicate Removal Suggestion", color="orange")
                    else:
                        st.badge("Manual Inspection Required", color="blue")

                orig_display = sug["original_value"] if sug["original_value"] != "" else "(Empty)"
                prop_display = sug["proposed_value"] or "Manual Inspection Required (No Auto-Guess)"
                val_c1, val_c2, val_c3 = st.columns([1, 1, 2])
                val_c1.markdown(f"**Original Value:** `{orig_display}`")
                val_c2.markdown(f"**Proposed Value:** `{prop_display}`")
                val_c3.markdown(f"**Reason:** {sug['reason']}")

                if is_applied:
                    audit_rec = applied_keys[s_key]
                    st.caption(
                        f"Locked ({audit_rec['audit_id']}): {audit_rec['approved_value']} | "
                        f"Validation: {audit_rec.get('validation_status', 'Not Recorded')}"
                    )
                elif is_rejected:
                    dec_rec = rejected_keys[s_key]
                    st.caption(
                        f"{dec_rec.get('decision_id', '')} ({dec_rec.get('user_decision', 'Rejected')}): "
                        f"Validation={dec_rec.get('validation_status', 'Not Validated')}"
                    )
                    if st.button(
                        "Reopen for Review",
                        key=f"reopen_{active_fingerprint}_{s_key}",
                    ):
                        rejected_keys.pop(s_key, None)
                        st.rerun()
                elif not isinstance(staged_preview, dict):
                    # STEP 1: Enter candidate & Validate & Preview Impact (no data modified)
                    in_col1, in_col2, in_col3 = st.columns([2, 2, 1])
                    candidate_input = None
                    if sug["action_type"] != "remove_duplicate_row" and sug.get("can_edit_value"):
                        candidate_input = in_col1.text_input(
                            "Step 1: Proposed replacement value",
                            value="",
                            key=f"val_{active_fingerprint}_{s_key}",
                        )
                    else:
                        in_col1.caption("Step 1: Preview impact of removing exact duplicate row.")
                    note_val = in_col2.text_input(
                        "Audit note (optional)",
                        value="",
                        key=f"note_{active_fingerprint}_{s_key}",
                    )
                    with in_col3:
                        if st.button(
                            "Validate & Preview Impact",
                            key=f"preview_{active_fingerprint}_{s_key}",
                            type="primary",
                        ):
                            try:
                                impact_res = preview_correction_impact(
                                    working_df,
                                    sug,
                                    candidate_value=candidate_input,
                                )
                                pending_previews[s_key] = {
                                    "working_sig": current_working_sig,
                                    "candidate_value": candidate_input,
                                    "note": note_val,
                                    "validation": impact_res["validation"],
                                    "impact": impact_res,
                                }
                                st.rerun()
                            except Exception as exc:
                                log_safe_event(
                                    logger,
                                    logging.ERROR,
                                    "audit_preview_failed",
                                    exc_type=type(exc).__name__,
                                )
                                st.error("Unable to preview this correction safely.")

                        if st.button(
                            "Reject",
                            key=f"reject_{active_fingerprint}_{s_key}",
                        ):
                            try:
                                _record_audit_rejection_or_deferral(
                                    workspace,
                                    sug,
                                    decision_type="Rejected",
                                    candidate_value=candidate_input,
                                    note=note_val,
                                )
                                st.rerun()
                            except Exception as exc:
                                log_safe_event(
                                    logger,
                                    logging.ERROR,
                                    "audit_decision_failed",
                                    decision="Rejected",
                                    exc_type=type(exc).__name__,
                                )
                                st.error("Unable to record rejection decision.")

                        if st.button(
                            "Defer",
                            key=f"defer_{active_fingerprint}_{s_key}",
                        ):
                            try:
                                _record_audit_rejection_or_deferral(
                                    workspace,
                                    sug,
                                    decision_type="Deferred",
                                    candidate_value=candidate_input,
                                    note=note_val,
                                )
                                st.rerun()
                            except Exception as exc:
                                log_safe_event(
                                    logger,
                                    logging.ERROR,
                                    "audit_decision_failed",
                                    decision="Deferred",
                                    exc_type=type(exc).__name__,
                                )
                                st.error("Unable to record deferral decision.")
                else:
                    # STEP 2: Display validation outcome, contextual evidence, impact & require decision
                    val_res = staged_preview["validation"]
                    impact_res = staged_preview["impact"]
                    v_stat = val_res["status"]
                    cand_disp = (
                        "[Remove duplicate row]"
                        if sug["action_type"] == "remove_duplicate_row"
                        else str(staged_preview.get("candidate_value") or "")
                    )

                    st.markdown(f"#### Step 2: Validation & Quality Impact Preview (`{cand_disp}`)")
                    p1, p2, p3, p4 = st.columns(4)
                    p1.metric("Validation Status", v_stat)
                    p2.metric("Quality Score Before", f"{impact_res['score_before']}/100")
                    p3.metric(
                        "Preview Score After",
                        f"{impact_res['score_after']}/100",
                        delta=f"{impact_res['score_delta']:+.2f}",
                    )
                    p4.metric("Context Status", val_res.get("context_status", "N/A"))

                    for err in val_res.get("errors", []):
                        st.error(err)
                    for warn in val_res.get("warnings", []):
                        st.warning(warn)

                    ctx = val_res.get("context_summary") or {}
                    if "motor_historical_range" in ctx:
                        h_min, h_max = ctx["motor_historical_range"]
                        st.caption(
                            f"Contextual Evidence ({ctx.get('motor_id')} · {ctx.get('sensor')}): "
                            f"{ctx.get('other_valid_count')} other valid reading(s), "
                            f"range [{h_min}, {h_max}], median={ctx.get('motor_historical_median')}, "
                            f"nearest neighbor={ctx.get('nearest_neighbor')}."
                        )
                    st.caption(f"{impact_res['impact_summary']} | {impact_res['health_caution']}")

                    confirm_checked = True
                    if v_stat == "Warning":
                        confirm_checked = st.checkbox(
                            "I have reviewed the warnings above and explicitly confirm applying this suspicious correction.",
                            value=False,
                            key=f"confirm_warn_{active_fingerprint}_{s_key}",
                        )

                    d_col1, d_col2, d_col3, d_col4 = st.columns(4)
                    with d_col1:
                        if v_stat == "Invalid":
                            st.error("Blocked: Revise or Cancel.")
                        else:
                            btn_label = (
                                "Confirm & Apply Suspicious Value"
                                if v_stat == "Warning"
                                else "Confirm & Apply Correction"
                            )
                            if st.button(
                                btn_label,
                                key=f"approve_{active_fingerprint}_{s_key}",
                                type="primary",
                                disabled=(v_stat == "Warning" and not confirm_checked),
                            ):
                                try:
                                    ok, msg = _apply_single_audit_approval(
                                        workspace,
                                        sug,
                                        approved_value=staged_preview.get("candidate_value"),
                                        confirm_warning=confirm_checked,
                                        note=staged_preview.get("note", ""),
                                    )
                                except ValueError as exc:
                                    st.error(str(exc))
                                except Exception as exc:
                                    log_safe_event(
                                        logger,
                                        logging.ERROR,
                                        "audit_apply_failed",
                                        exc_type=type(exc).__name__,
                                    )
                                    st.error(
                                        "Unable to apply this correction safely; "
                                        "your dataset was left unchanged."
                                    )
                                else:
                                    if not ok:
                                        st.warning(msg)
                                    else:
                                        log_safe_event(
                                            logger,
                                            logging.INFO,
                                            "audit_correction_applied",
                                            audit_count=len(workspace.get("audit_trail") or []),
                                        )
                                        st.rerun()

                    with d_col2:
                        if st.button(
                            "Cancel / Revise",
                            key=f"cancel_{active_fingerprint}_{s_key}",
                        ):
                            pending_previews.pop(s_key, None)
                            st.rerun()

                    with d_col3:
                        if st.button(
                            "Reject",
                            key=f"reject_step2_{active_fingerprint}_{s_key}",
                        ):
                            _record_audit_rejection_or_deferral(
                                workspace,
                                sug,
                                decision_type="Rejected",
                                candidate_value=staged_preview.get("candidate_value"),
                                validation_result=val_res,
                                note=staged_preview.get("note", ""),
                            )
                            st.rerun()

                    with d_col4:
                        if st.button(
                            "Defer",
                            key=f"defer_step2_{active_fingerprint}_{s_key}",
                        ):
                            _record_audit_rejection_or_deferral(
                                workspace,
                                sug,
                                decision_type="Deferred",
                                candidate_value=staged_preview.get("candidate_value"),
                                validation_result=val_res,
                                note=staged_preview.get("note", ""),
                            )
                            st.rerun()

    st.markdown("#### Applied Correction Audit Trail")
    if workspace["audit_trail"]:
        trail_rows = [
            {
                "Audit ID": e["audit_id"],
                "Row #": e["row_number"],
                "Motor ID": e["motor_id"],
                "Column": e["column"],
                "Original": e["original_value"],
                "Approved": e["approved_value"],
                "Validation": (
                    "Warning (Confirmed)"
                    if e.get("confirmed_suspicious") or e.get("validation_status") == "Warning"
                    else e.get("validation_status", "Valid")
                ),
                "Score Impact": (
                    f"{e['quality_score_before']} -> {e['quality_score_after']} ({e['quality_score_delta']:+.2f})"
                    if e.get("quality_score_before") is not None
                    and e.get("quality_score_after") is not None
                    else "N/A"
                ),
                "Warnings": "; ".join(e.get("validation_warnings") or []) or "None",
                "Note": e.get("note", ""),
            }
            for e in workspace["audit_trail"]
        ]
        st.dataframe(trail_rows, width="stretch", hide_index=True)
    else:
        st.info("No corrections applied yet. Original uploaded records remain unmodified.")

    st.markdown("#### Rejected / Deferred Decisions (Separate from Applied Corrections)")
    if decision_log:
        dec_rows = [
            {
                "Decision ID": d["decision_id"],
                "Row #": d["row_number"],
                "Motor ID": d["motor_id"],
                "Column": d["column"],
                "Decision": d["user_decision"],
                "Candidate Value": d.get("candidate_value") or "(None)",
                "Validation": d.get("validation_status", "Not Validated"),
                "Warnings": "; ".join(d.get("validation_warnings") or []) or "None",
                "Note": d.get("note", ""),
            }
            for d in decision_log
        ]
        st.dataframe(dec_rows, width="stretch", hide_index=True)
    else:
        st.caption("No rejected or deferred decisions recorded yet.")

    # 5. Before / After Quality Comparison
    st.divider()
    st.markdown("### 4. Before / After Quality Comparison")
    reviewed_quality = workspace.get("reviewed_fleet_quality")
    if isinstance(reviewed_quality, dict):
        b_score = initial_quality["fleet_average_score"]
        a_score = reviewed_quality["fleet_average_score"]
        delta = round(a_score - b_score, 2)

        ba1, ba2, ba3, ba4 = st.columns(4)
        ba1.metric("Original Raw Score", f"{b_score}/100")
        ba2.metric(
            "User-Modified Working Score",
            f"{a_score}/100",
            delta=f"{delta:+.2f}",
        )
        ba3.metric("Approved Changes", len(workspace["audit_trail"]))
        ba4.metric("Remaining Findings", len(workspace["current_findings"]))

        st.info(
            "User-Modified Working Copy Notice: data quality improvement reflects human-approved "
            "data cleaning only—it does NOT verify physical sensor repair or mean the machine is healthier."
        )
    else:
        st.caption(
            f"Original Raw Quality Score: {initial_quality['fleet_average_score']}/100. "
            "Approve one or more corrections above to generate a user-modified working copy comparison."
        )

    # 6. Audit Report & CSV Exports (PDF generation deferred until user clicks Download)
    st.divider()
    st.markdown("### 5. Audit Report & Clean Export")
    try:
        audit_trail = workspace["audit_trail"]
        last_audit_id = audit_trail[-1]["audit_id"] if audit_trail else ""
        last_decision_id = decision_log[-1]["decision_id"] if decision_log else ""
        audit_export_cache = _get_session_cache_dict("_audit_export_cache")
        audit_export_key = (
            f"{active_fingerprint}::audit{len(audit_trail)}:{last_audit_id}::"
            f"dec{len(decision_log)}:{last_decision_id}"
        )

        if isinstance(audit_export_cache, dict) and audit_export_key in audit_export_cache:
            _record_cache_stat("audit_export_hits")
            cached_exports = audit_export_cache[audit_export_key]
        else:
            _record_cache_stat("audit_export_misses")
            audit_report_data = build_audit_report_data(
                raw_df=raw_df,
                metadata=meta,
                fleet_quality=initial_quality,
                findings=initial_findings,
                suggestions=workspace["initial_suggestions"],
                audit_trail=audit_trail,
                reviewed_fleet_quality=reviewed_quality,
                decision_log=decision_log,
            )
            findings_csv_bytes = export_audit_findings_csv(initial_findings, audit_trail)
            reviewed_csv_bytes = (
                export_reviewed_dataset_csv(workspace["reviewed_df"])
                if isinstance(workspace.get("reviewed_df"), type(raw_df))
                and workspace["reviewed_df"] is not None
                else None
            )
            cached_exports = {
                "audit_report_data": audit_report_data,
                "findings_csv_bytes": findings_csv_bytes,
                "reviewed_csv_bytes": reviewed_csv_bytes,
            }
            if isinstance(audit_export_cache, dict):
                audit_export_cache.clear()
                audit_export_cache[audit_export_key] = cached_exports

        audit_pdf_downloader = build_audit_pdf_download_fn(
            audit_report_data=cached_exports["audit_report_data"],
            fingerprint=active_fingerprint,
            audit_count=len(audit_trail),
            decision_count=len(decision_log),
            last_audit_id=last_audit_id,
            last_decision_id=last_decision_id,
        )

        dl_cols = st.columns(3)
        with dl_cols[0]:
            st.download_button(
                label="Download Audit Report (PDF)",
                data=audit_pdf_downloader,
                file_name="data_audit_report.pdf",
                mime="application/pdf",
                type="primary",
                key="dl_audit_pdf_btn",
            )
        with dl_cols[1]:
            st.download_button(
                label="Download Audit Findings (CSV)",
                data=cached_exports["findings_csv_bytes"],
                file_name="audit_findings.csv",
                mime="text/csv",
                key="dl_audit_findings_csv_btn",
            )
        with dl_cols[2]:
            if cached_exports["reviewed_csv_bytes"] is not None:
                st.download_button(
                    label="Download User-Reviewed Copy (CSV)",
                    data=cached_exports["reviewed_csv_bytes"],
                    file_name="user_reviewed_sensor_data.csv",
                    mime="text/csv",
                    key="dl_reviewed_csv_btn",
                )
            else:
                st.caption("Reviewed CSV download unlocks after you explicitly approve at least one correction.")
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_section_error",
            section="audit_export",
            exc_type=type(exc).__name__,
        )
        st.error("Audit export tools are temporarily unavailable.")


# --- App Execution ---
from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx as _get_script_run_ctx
if _get_script_run_ctx(suppress_warning=True) is not None:
    apply_theme_styles()

    # Authentication & live SQLite session gate (fail closed when DB/admin/session unavailable)
    _auth_svc, _audit_svc, _auth_startup_error = resolve_auth_services(
        PROJECT_ROOT / "data" / "telemetry_historian.db"
    )
    if _auth_startup_error or _auth_svc is None:
        render_login_screen(None, _auth_startup_error)
        st.stop()

    _auth_ctx = validate_current_streamlit_session(_auth_svc)
    if _auth_ctx is None:
        render_login_screen(_auth_svc, None)
        st.stop()

    if _auth_ctx.must_change_password:
        render_password_change_gate(_auth_svc, _auth_ctx)
        st.stop()

    # A. Sidebar identity, navigation, and shared Active Analytics Dataset selector
    st.sidebar.markdown("## MACHINE INTELLIGENCE")
    st.sidebar.caption("Industrial AI Factory Intelligence Platform")
    st.sidebar.divider()
    render_sidebar_session_panel(_auth_svc, _auth_ctx)

    _allowed_asset_modes = list(ASSET_MODE_OPTIONS)
    if user_has_permission(_auth_ctx, Permission.MANAGE_USERS):
        _allowed_asset_modes.append(ASSET_MODE_ADMIN)

    active_asset_mode = st.session_state.get("active_asset_mode", ASSET_MODE_MOTORS)
    if active_asset_mode not in _allowed_asset_modes:
        active_asset_mode = ASSET_MODE_MOTORS
        st.session_state["active_asset_mode"] = active_asset_mode

    if active_asset_mode == ASSET_MODE_MOTORS:
        _nav_options = ["Overview", "Motor Analytics", "Sensor Trends", "Dataset", "Data Audit", "External CSV Upload"]
    elif active_asset_mode == ASSET_MODE_PUMPS:
        _nav_options = ["Pump Overview", "Pump Analytics", "Pump Trends", "Pump Dataset", "External CSV Upload"]
    elif active_asset_mode == ASSET_MODE_CONNECTIVITY:
        _nav_options = ["Industrial Connectivity"]
    elif active_asset_mode == ASSET_MODE_UNIFIED:
        _nav_options = ["Unified Telemetry"]
    elif active_asset_mode == ASSET_MODE_ADMIN:
        _nav_options = ["User Administration"]
    else:
        _nav_options = ["Factory Overview"]

    st.sidebar.caption("NAVIGATION")
    selected_page = st.sidebar.radio(
        "Navigation",
        _nav_options,
        label_visibility="collapsed",
    )

    workspace_state = st.session_state.get("data_audit_workspace")
    available_dataset_sources = get_available_dataset_sources(workspace_state)
    saved_dataset_source = st.session_state.get("active_dataset_source", DATASET_SOURCE_BUILTIN)
    normalized_dataset_source = _normalize_active_dataset_source(
        saved_dataset_source, available_dataset_sources
    )
    st.session_state["active_dataset_source"] = normalized_dataset_source

    if st.session_state.get("active_analytics_dataset_selector") not in available_dataset_sources:
        st.session_state["active_analytics_dataset_selector"] = normalized_dataset_source

    st.sidebar.divider()
    st.sidebar.caption("DATA SOURCE")
    selected_dataset_source = st.sidebar.selectbox(
        "Active Analytics Dataset",
        options=available_dataset_sources,
        key="active_analytics_dataset_selector",
    )
    st.session_state["active_dataset_source"] = selected_dataset_source

    st.sidebar.divider()
    st.sidebar.caption("ASSET PLATFORM")
    selected_asset_mode = st.sidebar.selectbox(
        "Asset Mode",
        options=_allowed_asset_modes,
        key="active_asset_mode",
    )

    # Resolve unified active dataset bundle across Overview, Motor Analytics, Sensor Trends, Dataset
    bundle = resolve_active_dataset_bundle(
        active_source=selected_dataset_source,
        data_path=DATA_PATH,
        workspace=workspace_state,
    )

    if bundle.get("error"):
        error_type = bundle.get("error_type")
        log_safe_event(
            logger,
            logging.WARNING,
            "active_dataset_bundle_error",
            source=selected_dataset_source,
            error_type=error_type or "unknown",
        )
        if error_type == "missing":
            st.sidebar.error("Dataset Status: File Missing")
        elif error_type == "validation":
            st.sidebar.error("Dataset Status: Validation Error")
        elif error_type == "analytics":
            st.sidebar.error("Dataset Status: Analytics Error")
        else:
            st.sidebar.error("Dataset Status: Load Error")

        if selected_page == "Data Audit":
            st.warning(
                f"Active analytics dataset unavailable ({bundle['error']}). "
                "Data Audit remains available below."
            )
            try:
                render_data_audit_section()
            except Exception as exc:
                log_safe_event(
                    logger,
                    logging.ERROR,
                    "dashboard_page_render_failed",
                    page="Data Audit",
                    source=selected_dataset_source,
                    exc_type=type(exc).__name__,
                )
                st.error("Unable to render Data Audit workspace. Please refresh or re-upload a valid CSV.")
            st.stop()
        else:
            st.error(bundle["error"])
            st.stop()

    # Clear stale motor selections cleanly whenever switching active datasets
    active_motor_ids = bundle["motor_ids"]
    if active_motor_ids:
        if st.session_state.get("analytics_motor") not in active_motor_ids:
            st.session_state["analytics_motor"] = active_motor_ids[0]
        if st.session_state.get("trend_motor") not in active_motor_ids:
            st.session_state["trend_motor"] = active_motor_ids[0]
    else:
        st.session_state.pop("analytics_motor", None)
        st.session_state.pop("trend_motor", None)

    fleet_quality = bundle["quality_results"]
    st.sidebar.divider()
    st.sidebar.caption("ACTIVE DATASET STATUS")
    if bundle["source_df"].empty:
        st.sidebar.warning("Dataset Status: Empty")
    else:
        st.sidebar.badge(bundle["provenance_badge"], color=bundle["provenance_color"])
    avg_score = fleet_quality.get("fleet_average_score", "N/A") if isinstance(fleet_quality, dict) else "N/A"
    st.sidebar.caption(
        f"File: {bundle['dataset_name']}\n\n"
        f"{len(bundle['source_df']):,} records · {len(active_motor_ids)} motors · Quality {avg_score}/100"
    )

    # B. Top Header
    _PAGE_SUBTITLES = {
        "Overview": "Fleet Health Summary, Priority Triage & Executive Export",
        "Motor Analytics": "Motor-Level Telemetry Envelope, On-Demand AI & Anomaly History",
        "Sensor Trends": "Interactive Fleet & Single-Motor Sensor Comparison",
        "Dataset": "Active Dataset Schema Coverage, Quality Matrix & Raw Records",
        "Data Audit": "Isolated CSV Quality Inspection & Human-Approved Recovery",
        "External CSV Upload": "Non-Destructive External CSV Schema, Unit & Quality Gate",
    }
    header_left, header_right = st.columns([3, 1])
    with header_left:
        st.title("Machine Health Intelligence")
        st.caption(f"Industrial Motor Monitoring Platform · {_PAGE_SUBTITLES.get(selected_page, '')}")
    with header_right:
        if selected_page == "Data Audit":
            st.badge("Isolated Audit Workspace", color="gray")
            st.caption(f"Analytics view: {bundle['dataset_label']}")
        else:
            st.badge(bundle["provenance_badge"], color=bundle["provenance_color"])
            st.caption(f"View: {selected_page} · Latest: {bundle['latest_ts']}")

    st.divider()

    # Resolve pump bundle independently when in Pump or Factory mode (no motor cache collision)
    _approved_ext_pump = st.session_state.get("external_approved_pump_bundle")
    pump_bundle = (
        _approved_ext_pump
        if (
            selected_asset_mode in (ASSET_MODE_PUMPS, ASSET_MODE_FACTORY)
            and isinstance(_approved_ext_pump, dict)
            and not _approved_ext_pump.get("error")
        )
        else (
            resolve_pump_dataset_bundle(PUMP_DATA_PATH)
            if selected_asset_mode in (ASSET_MODE_PUMPS, ASSET_MODE_FACTORY)
            else None
        )
    )


    def _factory_motor_decision_lookup(mid, ma):
        hist = bundle.get("motor_histories", {}).get(mid, {})
        pers = bundle.get("motor_persistence", {}).get(mid, {})
        prio = _find_motor_priority_info(bundle.get("priority_queue"), mid)
        return _build_motor_decision_for_detail(ma, hist, None, pers, {}, prio)


    # Render the active navigation view inside a top-level error boundary
    try:
        if selected_asset_mode == ASSET_MODE_ADMIN or selected_page == "User Administration":
            try:
                _live_admin_ctx = authorize_live_session(
                    _auth_svc,
                    st.session_state.get("auth_session_secret"),
                    Permission.MANAGE_USERS,
                    audit_service=_audit_svc,
                    resource_type="dashboard_view",
                    resource_id=ASSET_MODE_ADMIN,
                )
                render_user_management_section(_auth_svc, _audit_svc, _live_admin_ctx)
            except (AuthenticationError, AuthorizationError) as exc:
                st.error(f"Access denied: {exc}")
        elif selected_asset_mode == ASSET_MODE_CONNECTIVITY or selected_page == "Industrial Connectivity":
            render_connectivity_section()
        elif selected_asset_mode == ASSET_MODE_UNIFIED or selected_page == "Unified Telemetry":
            render_unified_telemetry_section(
                motor_data_path=DATA_PATH,
                pump_data_path=PUMP_DATA_PATH,
                auth_context=_auth_ctx,
            )
        elif selected_asset_mode == ASSET_MODE_FACTORY or selected_page == "Factory Overview":
            _ext_motor_bundle = st.session_state.get("external_approved_motor_bundle")
            if isinstance(_ext_motor_bundle, dict) and not _ext_motor_bundle.get("error"):
                render_factory_overview_section(
                    _ext_motor_bundle,
                    pump_bundle,
                    motor_decision_builder=lambda mid, ma: ma.get("maintenance_decision"),
                )
            else:
                render_factory_overview_section(
                    bundle,
                    pump_bundle,
                    motor_decision_builder=_factory_motor_decision_lookup,
                )
        elif selected_asset_mode == ASSET_MODE_PUMPS:
            if selected_page == "Pump Overview":
                render_pump_overview_section(pump_bundle)
            elif selected_page == "Pump Analytics":
                render_pump_analytics_section(pump_bundle)
            elif selected_page == "Pump Trends":
                render_pump_trends_section(pump_bundle)
            elif selected_page == "Pump Dataset":
                render_pump_dataset_section(pump_bundle)
            elif selected_page == "External CSV Upload":
                render_external_upload_section(default_asset_type="pump")
            else:
                render_pump_overview_section(pump_bundle)
        elif selected_page == "Overview":
            render_overview_section(bundle)
        elif selected_page == "Motor Analytics":
            render_motor_analytics_section(bundle)
        elif selected_page == "Sensor Trends":
            render_sensor_trends_section(bundle)
        elif selected_page == "Dataset":
            render_dataset_section(bundle)
        elif selected_page == "Data Audit":
            render_data_audit_section()
        elif selected_page == "External CSV Upload":
            render_external_upload_section(default_asset_type="motor")
    except Exception as exc:
        log_safe_event(
            logger,
            logging.ERROR,
            "dashboard_page_render_failed",
            page=selected_page,
            source=selected_dataset_source,
            exc_type=type(exc).__name__,
        )
        st.error(
            f"An unexpected error occurred while rendering the {selected_page} page. "
            "No healthy status is assumed; please inspect Data Audit or switch pages."
        )
