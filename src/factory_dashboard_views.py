"""Factory Overview and Industrial Pump views for the unified dashboard.

Integrates the approved Phase 2A asset registry and Phase 2B pump analysis,
statistics, and visualization engines without duplicating analysis logic or
modifying motor-specific modules.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.asset_registry import PUMP_SPEC, list_registered_asset_types
from src.connectivity import (
    AssetSensorMapping,
    ConnectionConfig,
    ConnectionProtocol,
    ConnectionState,
    DevSimulatedMQTTPublisher,
    DevSimulatedOPCUAServer,
    PahoReadOnlyMQTTClient,
    ReadOnlyMQTTAdapter,
    ReadOnlyOPCUAAdapter,
    RealReadOnlyOPCUAClient,
    redact_endpoint_secrets,
    redact_error_message,
)
from src.maintenance_decision import (
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
)
from src.pump_analysis import analyze_pump_fleet, load_pump_sensor_data
from src.pump_statistics import (
    calculate_pump_statistics_from_df,
    calculate_pump_statistics_table_from_df,
)
from src.pump_visualization import create_pump_charts_from_df
from src.report_generator import (
    build_factory_report_data,
    generate_factory_report_pdf,
    generate_pump_report_pdf,
)
from src.telemetry_ingestion import (
    approve_and_analyze_uploaded_telemetry,
    inspect_uploaded_telemetry_csv,
)
from src.unified_dashboard_view import ASSET_MODE_UNIFIED

ASSET_MODE_MOTORS = "Industrial Motors"
ASSET_MODE_PUMPS = "Industrial Pumps"
ASSET_MODE_FACTORY = "Factory Overview"
ASSET_MODE_CONNECTIVITY = "Industrial Connectivity"

ASSET_MODE_OPTIONS = [
    ASSET_MODE_MOTORS,
    ASSET_MODE_PUMPS,
    ASSET_MODE_FACTORY,
    ASSET_MODE_CONNECTIVITY,
    ASSET_MODE_UNIFIED,
]

_URGENCY_TIERS = (
    URGENCY_VERIFY_TELEMETRY,
    URGENCY_URGENT_REVIEW,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_ROUTINE_MONITORING,
)

_STATUS_COLOR = {
    "Normal": "green",
    "Warning": "orange",
    "Critical": "red",
    "Insufficient Data": "gray",
}


def resolve_pump_dataset_bundle(
    pump_data_path: Path | str,
    uploaded_df: pd.DataFrame | None = None,
    dataset_label: str = "Built-in Simulated Pump Dataset",
) -> dict[str, Any]:
    """Load and analyze pump telemetry into an isolated pump-scoped bundle."""
    try:
        if isinstance(uploaded_df, pd.DataFrame):
            raw_df = uploaded_df.copy(deep=True)
            source_name = dataset_label
        else:
            path = Path(pump_data_path)
            if not path.exists():
                return {
                    "asset_type": "pump",
                    "error": f"Pump dataset file not found: {path.name}",
                    "source_df": pd.DataFrame(),
                    "pump_ids": [],
                    "pump_analyses": {},
                    "pump_statistics": {},
                    "stats_table": pd.DataFrame(),
                    "dataset_label": dataset_label,
                }
            raw_df = load_pump_sensor_data(path, strict=False)
            source_name = path.name

        pump_analyses = analyze_pump_fleet(raw_df)
        pump_ids = sorted(pump_analyses.keys())
        pump_stats = calculate_pump_statistics_from_df(raw_df)
        stats_table = calculate_pump_statistics_table_from_df(raw_df)

        return {
            "asset_type": "pump",
            "error": None,
            "source_df": raw_df,
            "pump_ids": pump_ids,
            "pump_analyses": pump_analyses,
            "pump_statistics": pump_stats,
            "stats_table": stats_table,
            "dataset_label": source_name,
        }
    except Exception as exc:
        return {
            "asset_type": "pump",
            "error": f"Unable to load or analyze pump telemetry ({type(exc).__name__}).",
            "source_df": pd.DataFrame(),
            "pump_ids": [],
            "pump_analyses": {},
            "pump_statistics": {},
            "stats_table": pd.DataFrame(),
            "dataset_label": dataset_label,
        }


def build_factory_overview_summary(
    motor_bundle: dict[str, Any] | None,
    pump_bundle: dict[str, Any] | None,
    motor_decision_builder: Any = None,
) -> dict[str, Any]:
    """Aggregate actual motor and pump analysis outputs without combining condition and trust."""
    from src.factory_intelligence import build_factory_summary_from_bundles

    summary = build_factory_summary_from_bundles(
        motor_bundle,
        pump_bundle,
        motor_decision_builder=motor_decision_builder,
    )
    asset_rows = [
        {
            "Asset Type": "Electric Motor" if row["asset_type"] == "motor" else "Industrial Pump",
            "Asset ID": row.get("asset_label") or row.get("asset_id") or "Unknown",
            "Equipment Condition": row.get("overall_status", "Insufficient Data"),
            "Telemetry Trust": "Trusted" if row.get("is_analysis_trusted") else "UNTRUSTED",
            "Maintenance Urgency": row.get("urgency", URGENCY_VERIFY_TELEMETRY),
            "Quality Score": row.get("quality_score") if row.get("quality_score") is not None else "N/A",
        }
        for row in summary["maintenance_queue"]
    ]
    return {
        "registered_asset_types": len(summary["registered_asset_types"]),
        "total_motors": summary["asset_type_counts"].get("motor", 0),
        "total_pumps": summary["asset_type_counts"].get("pump", 0),
        "total_assets": summary["total_assets"],
        "condition_counts": summary["condition_counts"],
        "trusted_count": summary["trusted_count"],
        "untrusted_count": summary["untrusted_count"],
        "unidentified_count": summary["unidentified_count"],
        "duplicate_identities": summary["duplicate_identities"],
        "urgency_counts": summary["urgency_counts"],
        "asset_rows": asset_rows,
        "maintenance_queue": summary["maintenance_queue"],
    }


def render_factory_overview_section(
    motor_bundle: dict[str, Any] | None,
    pump_bundle: dict[str, Any] | None,
    motor_decision_builder: Any = None,
) -> None:
    """Render the Factory Overview monitoring view across Motors and Pumps."""
    st.subheader("Factory Overview")
    st.info(
        "Simulated Demonstration Telemetry: Equipment condition, telemetry trust, and "
        "maintenance urgency are shown separately and never combined into a single score."
    )

    summary = build_factory_overview_summary(
        motor_bundle, pump_bundle, motor_decision_builder=motor_decision_builder
    )
    cond = summary["condition_counts"]
    urg = summary["urgency_counts"]

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("Asset Types", summary["registered_asset_types"])
    c2.metric("Motors Monitored", summary["total_motors"])
    c3.metric("Pumps Monitored", summary["total_pumps"])
    c4.metric("Normal Assets", cond["Normal"])
    c5.metric("Warning Assets", cond["Warning"])
    c6.metric("Critical Assets", cond["Critical"])
    c7.metric("Untrusted / Insuff.", summary["untrusted_count"])

    st.markdown("### Maintenance Urgency Distribution")
    u_cols = st.columns(5)
    for idx, tier in enumerate(_URGENCY_TIERS):
        u_cols[idx].metric(tier, urg[tier])

    st.markdown("### Asset Condition, Trust & Urgency Matrix")
    if summary["asset_rows"]:
        st.dataframe(pd.DataFrame(summary["asset_rows"]), width="stretch", hide_index=True)
    else:
        st.warning("No analyzed motor or pump telemetry available.")

    st.markdown("### Factory Intelligence Report")
    try:
        motor_label = motor_bundle.get("dataset_label") if isinstance(motor_bundle, dict) else None
        pump_label = pump_bundle.get("dataset_label") if isinstance(pump_bundle, dict) else None
        combined_label = f"Motors: {motor_label or 'N/A'} | Pumps: {pump_label or 'N/A'}"

        def _factory_pdf_downloader():
            report_data = build_factory_report_data(
                motor_bundle,
                pump_bundle,
                motor_decision_builder=motor_decision_builder,
                dataset_label=combined_label,
            )
            return generate_factory_report_pdf(report_data)

        st.download_button(
            label="Download Factory Intelligence Report (PDF)",
            data=_factory_pdf_downloader,
            file_name="factory_intelligence_report.pdf",
            mime="application/pdf",
            type="primary",
            key="download_factory_intelligence_pdf",
        )
    except Exception as exc:
        st.error(f"Unable to prepare Factory Intelligence PDF download ({type(exc).__name__}).")


def render_pump_overview_section(pump_bundle: dict[str, Any]) -> None:
    """Render Industrial Pumps overview cards with status, trust, and urgency."""
    st.subheader("Pump Overview")
    is_sim = pump_bundle.get("is_simulated", True)
    if is_sim:
        st.caption("Simulated pump telemetry using illustrative thresholds from src/asset_registry.py.")
    else:
        st.caption(
            f"User-provided external pump telemetry ({pump_bundle.get('dataset_label', 'Uploaded CSV')}) "
            "evaluated using illustrative thresholds from src/asset_registry.py."
        )

    if pump_bundle.get("error"):
        st.error(pump_bundle["error"])
        return

    pump_analyses = pump_bundle.get("pump_analyses", {})
    pump_stats = pump_bundle.get("pump_statistics", {})
    if not pump_analyses:
        st.warning("No valid pump telemetry records available.")
        return

    for pid in sorted(pump_analyses.keys()):
        pa = pump_analyses[pid]
        dq = pa["data_quality"]
        dec = pa["maintenance_decision"]
        status = pa["overall_status"]
        trusted = bool(dq.get("is_analysis_trusted", False))
        obs_count = len(pump_bundle["source_df"][pump_bundle["source_df"]["pump_id"].astype(str).str.strip() == pid]) if "pump_id" in pump_bundle["source_df"].columns else 0

        with st.container(border=True):
            top_l, top_r = st.columns([3, 1])
            with top_l:
                st.markdown(f"#### {pid}")
                st.badge(f"Condition: {status}", color=_STATUS_COLOR.get(status, "gray"))
            with top_r:
                st.markdown(f"**Urgency:** {dec['urgency']}")
                st.markdown(
                    f"**Trust:** {'Trusted' if trusted else 'UNTRUSTED'} "
                    f"({dq.get('quality_score', 'N/A')}/100 · {dq.get('quality_category', 'Unknown')})"
                )
                st.caption(f"Observations: {obs_count}")

            if not trusted:
                st.error(
                    f"Verify Telemetry First: {dq.get('trust_summary', 'Telemetry is untrusted.')}"
                )

            p_stat = pump_stats.get(pid, {})
            m_cols = st.columns(len(PUMP_SPEC.sensor_channels))
            for idx, ch in enumerate(PUMP_SPEC.sensor_channels):
                ch_stat = p_stat.get(ch, {})
                latest = ch_stat.get("latest_valid_reading")
                unit = PUMP_SPEC.channel_units[ch]
                label = f"{ch.replace('_', ' ').title()} ({unit})"
                val_str = f"{latest:.2f}" if isinstance(latest, (int, float)) else "N/A"
                m_cols[idx].metric(label, val_str, delta=pa["sensor_results"].get(ch, "N/A"))


def render_pump_analytics_section(pump_bundle: dict[str, Any]) -> None:
    """Render per-pump statistical analytics, data quality, and maintenance decision."""
    st.subheader("Pump Analytics")
    if pump_bundle.get("error"):
        st.error(pump_bundle["error"])
        return

    pump_ids = pump_bundle.get("pump_ids", [])
    if not pump_ids:
        st.warning("No pump IDs available in the active pump dataset.")
        return

    if st.session_state.get("pump_analytics_id") not in pump_ids:
        st.session_state["pump_analytics_id"] = pump_ids[0]

    selected_pid = st.selectbox("Select Pump", pump_ids, key="pump_analytics_id")
    pa = pump_bundle["pump_analyses"][selected_pid]
    dq = pa["data_quality"]
    dec = pa["maintenance_decision"]
    p_stat = pump_bundle["pump_statistics"].get(selected_pid, {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Condition", pa["overall_status"])
    c2.metric("Quality Score", f"{dq.get('quality_score', 'N/A')}/100")
    c3.metric("Analysis Trust", "Trusted" if dq.get("is_analysis_trusted") else "UNTRUSTED")
    c4.metric("Maintenance Urgency", dec["urgency"])

    if not dq.get("is_analysis_trusted"):
        st.error(dq.get("trust_summary", "Telemetry is untrusted; Verify Telemetry First."))

    st.markdown("### Per-Sensor Statistics")
    stat_rows = []
    for ch in PUMP_SPEC.sensor_channels:
        s = p_stat.get(ch, {})
        stat_rows.append(
            {
                "Sensor": ch.replace("_", " ").title(),
                "Unit": PUMP_SPEC.channel_units[ch],
                "Status": pa["sensor_results"].get(ch, "N/A"),
                "Latest Valid": s.get("latest_valid_reading"),
                "Mean": s.get("mean"),
                "Median": s.get("median"),
                "Min": s.get("min"),
                "Max": s.get("max"),
                "Std Dev": s.get("std"),
                "Valid / Total": f"{s.get('valid_count', 0)} / {s.get('observation_count', 0)}",
                "Availability (%)": s.get("availability_pct", 0.0),
            }
        )
    st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

    st.markdown("### Deterministic Maintenance Decision")
    st.info(dec.get("deterministic_summary", ""))
    st.markdown(f"**Recommended Action:** {dec.get('recommended_action', 'N/A')}")

    st.markdown("### Pump Health Report")
    try:
        pump_dataset_label = pump_bundle.get("dataset_label") or "Built-in Simulated Pump Dataset"

        def _pump_pdf_downloader(_pa=pa, _label=pump_dataset_label):
            return generate_pump_report_pdf(_pa, dataset_label=_label)

        st.download_button(
            label=f"Download {selected_pid} PDF Report",
            data=_pump_pdf_downloader,
            file_name=f"{selected_pid}_pump_health_report.pdf",
            mime="application/pdf",
            type="primary",
            key=f"download_pump_pdf_{selected_pid}",
        )
    except Exception as exc:
        st.error(f"Unable to prepare Pump PDF download ({type(exc).__name__}).")


def render_pump_trends_section(pump_bundle: dict[str, Any]) -> None:
    """Render interactive Plotly time-series charts for pump telemetry."""
    st.subheader("Pump Trends")
    if pump_bundle.get("error"):
        st.error(pump_bundle["error"])
        return

    df = pump_bundle.get("source_df", pd.DataFrame())
    pump_ids = pump_bundle.get("pump_ids", [])
    if df.empty or not pump_ids:
        st.warning("No pump telemetry available to plot.")
        return

    view_mode = st.radio(
        "Pump Trend Scope",
        ["Compare All Pumps", "Filter to One Pump"],
        horizontal=True,
        key="pump_trend_scope",
    )
    source_tag = "Simulated" if pump_bundle.get("is_simulated", True) else "User-Provided"
    if view_mode == "Filter to One Pump":
        if st.session_state.get("pump_trend_id") not in pump_ids:
            st.session_state["pump_trend_id"] = pump_ids[0]
        target_pid = st.selectbox("Focus Pump", pump_ids, key="pump_trend_id")
        plot_df = df[df["pump_id"].astype(str).str.strip() == target_pid].copy()
        analysis_sub = {target_pid: pump_bundle["pump_analyses"][target_pid]}
        suffix = f"({target_pid} · {source_tag})"
    else:
        plot_df = df
        analysis_sub = pump_bundle["pump_analyses"]
        suffix = f"(All Pumps · {source_tag})"

    figs = create_pump_charts_from_df(plot_df, title_suffix=suffix, analysis_results=analysis_sub)
    for ch in PUMP_SPEC.sensor_channels:
        st.plotly_chart(figs[ch], use_container_width=True)


def render_pump_dataset_section(pump_bundle: dict[str, Any]) -> None:
    """Render raw pump telemetry table with optional pump filter."""
    st.subheader("Pump Dataset")
    if pump_bundle.get("error"):
        st.error(pump_bundle["error"])
        return

    df = pump_bundle.get("source_df", pd.DataFrame())
    if df.empty:
        st.warning("Pump dataset is empty.")
        return

    pump_ids = ["All Pumps"] + pump_bundle.get("pump_ids", [])
    selected = st.selectbox("Filter Pump ID", pump_ids, key="pump_dataset_filter")
    if selected != "All Pumps" and "pump_id" in df.columns:
        view_df = df[df["pump_id"].astype(str).str.strip() == selected].copy()
    else:
        view_df = df
    st.caption(f"Source: {pump_bundle.get('dataset_label', 'Pump Telemetry')} · Rows: {len(view_df)}")
    st.dataframe(view_df, width="stretch", hide_index=True)


def render_external_upload_section(default_asset_type: str = "motor") -> None:
    """Render asset-isolated external CSV upload, preview, unit confirmation, and approval UI."""
    st.subheader("External Industrial Telemetry Upload")
    st.caption(
        "Upload user-provided CSV telemetry in memory without modifying built-in datasets. "
        "External telemetry remains untrusted until schema, timestamps, units, and quality checks are reviewed."
    )

    asset_options = ["motor", "pump"]
    if st.session_state.get("external_upload_asset_type") not in asset_options:
        st.session_state["external_upload_asset_type"] = (
            default_asset_type if default_asset_type in asset_options else "motor"
        )

    selected_asset_type = st.radio(
        "Target Equipment Type",
        asset_options,
        format_func=lambda x: "Electric Motor" if x == "motor" else "Industrial Pump",
        horizontal=True,
        key="external_upload_asset_type",
    )

    state_key = f"external_upload_state_{selected_asset_type}"
    approved_key = f"external_approved_{selected_asset_type}_bundle"

    col_up, col_clr = st.columns([4, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            f"Upload {selected_asset_type.title()} CSV Telemetry",
            type=["csv"],
            key=f"external_csv_uploader_{selected_asset_type}",
        )
    with col_clr:
        if (state_key in st.session_state or approved_key in st.session_state) and st.button(
            "Clear Upload & Restore Default",
            key=f"clear_external_upload_{selected_asset_type}",
        ):
            st.session_state.pop(state_key, None)
            st.session_state.pop(approved_key, None)
            st.rerun()

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        inspection = inspect_uploaded_telemetry_csv(
            raw_bytes,
            uploaded_file.name,
            selected_asset_type,
        )
        prev = st.session_state.get(state_key)
        prev_fp = (prev or {}).get("provenance", {}).get("fingerprint") if isinstance(prev, dict) else None
        new_fp = inspection.get("provenance", {}).get("fingerprint")
        if new_fp != prev_fp:
            st.session_state.pop(approved_key, None)
        st.session_state[state_key] = inspection

    inspection = st.session_state.get(state_key)
    if not isinstance(inspection, dict):
        st.info(
            f"Select a `.csv` file for `{selected_asset_type}` telemetry to inspect schema, "
            "units, timestamps, and quality findings before analysis."
        )
        return

    prov = inspection.get("provenance", {})
    schema = inspection.get("schema", {})
    ts_info = inspection.get("timestamp_integrity", {})
    qf = inspection.get("quality_findings", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uploaded Filename", str(prov.get("filename") or "N/A"))
    c2.metric("Row Count", str(prov.get("row_count", 0)))
    c3.metric("Equipment IDs", str(len(prov.get("equipment_ids") or [])))
    c4.metric("Validation", "Valid Schema" if inspection.get("is_valid") else "Rejected")

    if not inspection.get("is_valid"):
        for err in inspection.get("errors", []):
            st.error(err)
        for warn in inspection.get("warnings", []):
            st.warning(warn)
        return

    for warn in inspection.get("warnings", []):
        st.warning(warn)

    ts_range = ts_info.get("timestamp_range")
    range_str = f"{ts_range['min']} to {ts_range['max']}" if ts_range else "Unavailable"
    st.markdown(
        f"**Detected Columns:** `{', '.join(schema.get('detected_columns') or [])}`  \n"
        f"**Unexpected Columns:** `{', '.join(schema.get('unexpected_columns') or []) or 'None'}`  \n"
        f"**Equipment IDs:** `{', '.join(prov.get('equipment_ids') or []) or 'None'}`  \n"
        f"**Timestamp Range:** `{range_str}` · **Timezone:** {ts_info.get('timezone_info', {}).get('summary', 'N/A')}"
    )

    st.markdown("#### Preview (First 10 Raw Rows — Unmodified)")
    st.dataframe(inspection.get("preview_df", pd.DataFrame()), width="stretch", hide_index=True)

    st.markdown("#### Sensor Availability & Expected Units")
    avail_rows = []
    for ch, info in (inspection.get("sensor_availability") or {}).items():
        avail_rows.append(
            {
                "Sensor": ch,
                "Expected Unit": info.get("unit", ""),
                "Valid": info.get("valid_count", 0),
                "Missing": info.get("missing_count", 0),
                "Invalid Numeric": info.get("invalid_numeric_count", 0),
                "Availability (%)": info.get("availability_pct", 0.0),
            }
        )
    st.dataframe(pd.DataFrame(avail_rows), width="stretch", hide_index=True)

    st.markdown("#### Initial Data-Quality & Timestamp-Integrity Findings")
    st.caption(
        f"Quality Score: {qf.get('quality_score', 'N/A')}/100 ({qf.get('quality_category', 'Unknown')}) · "
        f"Trusted: {'Yes' if qf.get('is_analysis_trusted') else 'No'} · "
        f"Source Type: User-Provided External Telemetry"
    )

    fp = prov.get("fingerprint", "none")
    st.markdown("#### Unit Confirmation & Explicit Analysis Approval")
    st.warning(inspection.get("unit_check", {}).get("status_label", "Units unverified."))
    units_ok = st.checkbox(
        "Confirm uploaded sensor columns match the expected units listed above (no silent conversion).",
        key=f"confirm_units_{selected_asset_type}_{fp}",
    )
    analysis_ok = st.checkbox(
        "Approve running deterministic health & decision analysis on this user-provided telemetry.",
        key=f"approve_analysis_{selected_asset_type}_{fp}",
    )

    if st.button(
        "Run Approved Telemetry Analysis",
        disabled=not (units_ok and analysis_ok),
        key=f"run_approved_upload_{selected_asset_type}_{fp}",
    ):
        approved_bundle = approve_and_analyze_uploaded_telemetry(
            inspection,
            units_confirmed=units_ok,
            analysis_approved=analysis_ok,
        )
        st.session_state[approved_key] = approved_bundle
        st.success(
            f"Approved analysis complete for {len(prov.get('equipment_ids') or [])} "
            f"{selected_asset_type}(s) from '{prov.get('filename')}'."
        )

    if isinstance(st.session_state.get(approved_key), dict):
        st.info(
            f"User-provided {selected_asset_type} telemetry is active for {selected_asset_type} / Factory views. "
            "Use 'Clear Upload & Restore Default' to revert to simulated data."
        )


class _DashboardMockMQTTClient:
    """In-memory read-only mock MQTT client for dashboard simulation mode only."""

    def __init__(self, topic: str) -> None:
        self._topic = topic
        self._connected = False
        self._seq = 0

    def connect(self, endpoint: str, timeout: float = 5.0) -> None:
        self._connected = True

    def subscribe(self, topic: str) -> None:
        return None

    def poll_messages(self, timeout: float = 5.0) -> list[tuple[str, dict[str, Any]]]:
        if not self._connected:
            return []
        self._seq += 1
        from datetime import datetime, timezone

        return [
            (
                self._topic,
                {
                    "value": 120.25,
                    "unit": "m³/h",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "quality": "Good",
                    "message_id": f"sim-mqtt-{self._seq}",
                },
            )
        ]

    def disconnect(self) -> None:
        self._connected = False


class _DashboardMockOPCUAClient:
    """In-memory read-only mock OPC UA client for dashboard simulation mode only."""

    def __init__(self, node_id: str) -> None:
        self._node_id = node_id
        self._connected = False
        self._seq = 0

    def connect(self, endpoint: str, timeout: float = 5.0) -> None:
        self._connected = True

    def read_node(self, node_id: str, timeout: float = 5.0) -> dict[str, Any]:
        if not self._connected:
            raise ConnectionError("Mock OPC UA session disconnected.")
        self._seq += 1
        from datetime import datetime, timezone

        return {
            "value": 61.5,
            "unit": "°C",
            "source_timestamp": datetime.now(timezone.utc).isoformat(),
            "status_code": "Good",
            "sequence_id": f"sim-opcua-{self._seq}",
        }

    def disconnect(self) -> None:
        self._connected = False


def _ensure_connectivity_adapters() -> dict[str, Any]:
    """Initialize read-only simulation adapters in session state without auto-connecting."""
    adapters = st.session_state.get("connectivity_adapters")
    if isinstance(adapters, dict) and "mqtt_pump_sim" in adapters and "opcua_motor_sim" in adapters:
        return adapters

    mqtt_cfg = ConnectionConfig(
        connection_id="mqtt_pump_sim",
        protocol=ConnectionProtocol.MQTT.value,
        endpoint="mqtts://sim-broker.local:8883",
        simulation_mode=True,
        asset_mappings=(
            AssetSensorMapping(
                source_key="factory/pumps/Pump_01/flow_rate",
                asset_type="pump",
                asset_id="Pump_01",
                sensor_name="flow_rate",
                expected_unit="m³/h",
            ),
        ),
    )
    opcua_cfg = ConnectionConfig(
        connection_id="opcua_motor_sim",
        protocol=ConnectionProtocol.OPCUA.value,
        endpoint="opc.tcp://sim-opcua.local:4840",
        simulation_mode=True,
        asset_mappings=(
            AssetSensorMapping(
                source_key="ns=2;s=Motor_01.Temperature",
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name="temperature",
                expected_unit="°C",
            ),
        ),
    )
    adapters = {
        "mqtt_pump_sim": ReadOnlyMQTTAdapter(
            mqtt_cfg,
            client=_DashboardMockMQTTClient("factory/pumps/Pump_01/flow_rate"),
        ),
        "opcua_motor_sim": ReadOnlyOPCUAAdapter(
            opcua_cfg,
            client=_DashboardMockOPCUAClient("ns=2;s=Motor_01.Temperature"),
        ),
    }
    st.session_state["connectivity_adapters"] = adapters
    return adapters


def render_connectivity_section() -> None:
    """Render the read-only Industrial Connectivity workspace with explicit user actions."""
    st.subheader("Industrial Connectivity")
    st.info(
        "Simulation Mode (Mock Adapter — Not Live Industrial Equipment). "
        "All adapters are strictly read-only; no automatic connections occur on startup, "
        "and no PLC writes, MQTT commands, or OPC UA method calls are supported."
    )

    adapters = _ensure_connectivity_adapters()
    selected_conn = st.selectbox(
        "Select Configured Connection",
        list(adapters.keys()),
        key="connectivity_selected_id",
    )
    adapter = adapters[selected_conn]

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Connect (Read-Only)", key=f"conn_connect_{selected_conn}"):
            adapter.connect()
    with b2:
        if st.button("Poll Telemetry", key=f"conn_poll_{selected_conn}"):
            polled = adapter.read_telemetry()
            st.session_state[f"conn_last_polled_{selected_conn}"] = len(polled)
    with b3:
        if st.button("Disconnect", key=f"conn_disconnect_{selected_conn}"):
            adapter.disconnect()

    rows = []
    stage_rows = []
    for cid, adp in adapters.items():
        snap = adp.get_status()
        h = adp.health.snapshot()
        buf = adp.buffer.get_health_metrics()
        rows.append(
            {
                "Connection ID": cid,
                "Protocol": snap.protocol.upper(),
                "Endpoint": snap.endpoint_id,
                "Mode": "Simulation (Mock)" if adp.config.simulation_mode else "Configured",
                "Connection State": snap.state.value,
                "Last Communication": snap.last_successful_communication or "Never",
                "Valid Msgs": h["valid_messages"],
                "Invalid Msgs": h["invalid_messages"],
                "Stale Msgs": h["stale_messages"],
                "Buffer": f"{buf['current_size']}/{buf['capacity']} (dropped={buf['dropped_count']})",
                "Reconnect Attempts": h["reconnection_attempts"],
            }
        )
        stage_rows.append(
            {
                "Connection ID": cid,
                "1. Configured": True,
                "2. Connected": h["is_connected"],
                "3. Receiving Telemetry": h["is_receiving_telemetry"],
                "4. Quality Validated": h["is_telemetry_quality_ok"],
                "5. Approved for Analysis": False,
            }
        )

    st.markdown("### Configured Connections")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("### Telemetry Readiness Gates")
    st.caption(
        "A connected session does not imply healthy telemetry, and received telemetry is never "
        "approved for maintenance decisions until quality & recovery validation passes."
    )
    st.dataframe(pd.DataFrame(stage_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("### Local MQTT Broker Pilot (Read-Only · 127.0.0.1:1883)")
    st.caption(
        "Development pilot for real local MQTT subscription (`paho-mqtt`). "
        "Unencrypted localhost (`mqtt://127.0.0.1:1883`) is for local development only—never use "
        "unencrypted MQTT or test publishers on production networks."
    )

    broker_ep = st.text_input(
        "Local MQTT Broker Endpoint",
        value="mqtt://127.0.0.1:1883",
        key="local_mqtt_broker_endpoint",
    )
    safe_broker_ep = redact_endpoint_secrets(broker_ep)

    pilot_cfg = ConnectionConfig(
        connection_id="local_mqtt_pilot",
        protocol=ConnectionProtocol.MQTT.value,
        endpoint=broker_ep,
        simulation_mode=False,
        asset_mappings=(
            AssetSensorMapping(
                source_key="factory/pilot/pump_01/flow_rate",
                asset_type="pump",
                asset_id="Pump_01",
                sensor_name="flow_rate",
                expected_unit="m³/h",
            ),
            AssetSensorMapping(
                source_key="factory/pilot/motor_01/temperature",
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name="temperature",
                expected_unit="°C",
            ),
        ),
    )

    pilot_adapter = st.session_state.get("local_mqtt_pilot_adapter")
    if (
        not isinstance(pilot_adapter, ReadOnlyMQTTAdapter)
        or pilot_adapter.config.endpoint != broker_ep
    ):
        # Never auto-connect when dashboard starts or endpoint changes
        if isinstance(pilot_adapter, ReadOnlyMQTTAdapter):
            pilot_adapter.disconnect()
        try:
            ro_client = PahoReadOnlyMQTTClient(pilot_cfg)
        except ValueError:
            ro_client = None
        pilot_adapter = ReadOnlyMQTTAdapter(pilot_cfg, client=ro_client)
        st.session_state["local_mqtt_pilot_adapter"] = pilot_adapter

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    with p_col1:
        if st.button("Connect to Local MQTT Broker", key="pilot_mqtt_connect_btn"):
            if pilot_adapter.get_status().state == ConnectionState.CONNECTED:
                st.info("Already connected to local MQTT broker (duplicate connection prevented).")
            else:
                if not pilot_adapter.connect():
                    st.error(
                        f"Local broker connection failed: {redact_error_message(pilot_adapter.get_last_error() or 'Unavailable')}"
                    )
    with p_col2:
        if st.button("Disconnect", key="pilot_mqtt_disconnect_btn"):
            pilot_adapter.disconnect()
    with p_col3:
        if st.button("Start Test Telemetry", key="pilot_mqtt_start_pub_btn"):
            try:
                pub = st.session_state.get("local_mqtt_test_publisher")
                if not isinstance(pub, DevSimulatedMQTTPublisher) or pub.endpoint != broker_ep:
                    pub = DevSimulatedMQTTPublisher(endpoint=broker_ep)
                    st.session_state["local_mqtt_test_publisher"] = pub
                pub.connect()
                pub.publish_simulated_reading(
                    topic="factory/pilot/pump_01/flow_rate",
                    asset_type="pump",
                    asset_id="Pump_01",
                    sensor_name="flow_rate",
                    value=120.4,
                )
                pub.publish_simulated_reading(
                    topic="factory/pilot/motor_01/temperature",
                    asset_type="motor",
                    asset_id="Motor_01",
                    sensor_name="temperature",
                    value=62.1,
                )
                st.session_state["local_mqtt_pub_active"] = True
                polled_pilot = pilot_adapter.read_telemetry()
                if polled_pilot:
                    st.session_state["local_mqtt_last_record"] = polled_pilot[-1]
            except Exception as exc:
                st.error(f"Test telemetry error: {redact_error_message(str(exc))}")
    with p_col4:
        if st.button("Stop Test Telemetry", key="pilot_mqtt_stop_pub_btn"):
            pub = st.session_state.get("local_mqtt_test_publisher")
            if isinstance(pub, DevSimulatedMQTTPublisher):
                pub.disconnect()
            st.session_state["local_mqtt_pub_active"] = False

    if st.session_state.get("local_mqtt_pub_active"):
        st.warning("Test Telemetry Active (Simulated Dev Publisher — Not Physical Sensor Measurements).")

    if pilot_adapter.get_status().state == ConnectionState.CONNECTED:
        polled_now = pilot_adapter.read_telemetry()
        if polled_now:
            st.session_state["local_mqtt_last_record"] = polled_now[-1]

    p_snap = pilot_adapter.get_status()
    p_health = pilot_adapter.health.snapshot()
    p_buf = pilot_adapter.buffer.get_health_metrics()
    ro_client_ref = getattr(pilot_adapter, "_injected_client", None)
    sub_map = getattr(ro_client_ref, "subscription_status", {}) if ro_client_ref is not None else {}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Broker Endpoint", safe_broker_ep or "N/A")
    m2.metric("Connection Status", p_snap.state.value)
    m3.metric("Subscribed Topics", str(len(sub_map)))
    m4.metric("Buffer Utilisation", f"{p_buf['utilization_pct']}%")

    m5, m6 = st.columns(2)
    m5.metric("Duplicate Count", str(p_buf["duplicate_count"]))
    m6.metric("Stale Message Count", str(p_health["stale_messages"]))

    last_rec = st.session_state.get("local_mqtt_last_record")
    if last_rec is not None:
        st.markdown("#### Last Received Pilot Message")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Asset ID": last_rec.asset_id,
                        "Sensor Name": last_rec.sensor_name,
                        "Sensor Value": last_rec.sensor_value,
                        "Expected Unit": last_rec.expected_unit,
                        "Source Timestamp": last_rec.source_timestamp,
                        "Source Quality": last_rec.source_quality,
                        "Trusted": last_rec.is_trusted,
                    }
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.markdown("### Local OPC UA Pilot (Read-Only · 127.0.0.1)")
    st.caption(
        "In-process simulated OPC UA test server (`asyncua`) bound strictly to `127.0.0.1`. "
        "Reads only explicitly mapped node IDs (`ns=2;s=Motor_01.Temperature`, `ns=2;s=Pump_01.FlowRate`). "
        "Simulated telemetry only—never connects to physical PLC/SCADA equipment."
    )

    opcua_srv = st.session_state.get("local_opcua_test_server")
    default_opcua_ep = (
        opcua_srv.endpoint
        if isinstance(opcua_srv, DevSimulatedOPCUAServer) and opcua_srv.is_running
        else "opc.tcp://127.0.0.1:4840/freeopcua/server/"
    )
    opcua_ep = st.text_input(
        "Local OPC UA Endpoint",
        value=default_opcua_ep,
        key="local_opcua_endpoint_input",
    )
    safe_opcua_ep = redact_endpoint_secrets(opcua_ep)

    opcua_pilot_cfg = ConnectionConfig(
        connection_id="local_opcua_pilot",
        protocol=ConnectionProtocol.OPCUA.value,
        endpoint=opcua_ep,
        simulation_mode=True,
        asset_mappings=(
            AssetSensorMapping(
                source_key="ns=2;s=Motor_01.Temperature",
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name="temperature",
                expected_unit="°C",
            ),
            AssetSensorMapping(
                source_key="ns=2;s=Pump_01.FlowRate",
                asset_type="pump",
                asset_id="Pump_01",
                sensor_name="flow_rate",
                expected_unit="m³/h",
            ),
        ),
    )

    opcua_adapter = st.session_state.get("local_opcua_pilot_adapter")
    if (
        not isinstance(opcua_adapter, ReadOnlyOPCUAAdapter)
        or opcua_adapter.config.endpoint != opcua_ep
    ):
        if isinstance(opcua_adapter, ReadOnlyOPCUAAdapter):
            opcua_adapter.disconnect()
        try:
            real_opcua_client = RealReadOnlyOPCUAClient(opcua_pilot_cfg)
        except ValueError:
            real_opcua_client = None
        opcua_adapter = ReadOnlyOPCUAAdapter(opcua_pilot_cfg, client=real_opcua_client)
        st.session_state["local_opcua_pilot_adapter"] = opcua_adapter

    o1, o2, o3, o4, o5 = st.columns(5)
    with o1:
        if st.button("Start Local OPC UA Test Server", key="pilot_opcua_start_srv_btn"):
            if not isinstance(opcua_srv, DevSimulatedOPCUAServer) or not opcua_srv.is_running:
                opcua_srv = DevSimulatedOPCUAServer()
                ep_started = opcua_srv.start()
                st.session_state["local_opcua_test_server"] = opcua_srv
                st.session_state["local_opcua_endpoint_input"] = ep_started
                st.rerun()
    with o2:
        if st.button("Stop Local OPC UA Test Server", key="pilot_opcua_stop_srv_btn"):
            opcua_adapter.disconnect()
            if isinstance(opcua_srv, DevSimulatedOPCUAServer):
                opcua_srv.stop()
            st.session_state.pop("local_opcua_test_server", None)
    with o3:
        if st.button("Connect to Local OPC UA Test Server", key="pilot_opcua_connect_btn"):
            if opcua_adapter.get_status().state == ConnectionState.CONNECTED:
                st.info("Already connected to local OPC UA server (duplicate connection prevented).")
            else:
                if not opcua_adapter.connect():
                    st.error(
                        f"OPC UA connection failed: {redact_error_message(opcua_adapter.get_last_error() or 'Unavailable')}"
                    )
    with o4:
        if st.button("Poll Configured Nodes", key="pilot_opcua_poll_btn"):
            if isinstance(opcua_srv, DevSimulatedOPCUAServer) and opcua_srv.is_running:
                opcua_srv.step_simulated_values()
            polled_opcua = opcua_adapter.read_telemetry()
            if polled_opcua:
                st.session_state["local_opcua_last_records"] = polled_opcua
    with o5:
        if st.button("Disconnect", key="pilot_opcua_disconnect_btn"):
            opcua_adapter.disconnect()

    o_snap = opcua_adapter.get_status()
    om1, om2, om3 = st.columns(3)
    om1.metric("OPC UA Endpoint", safe_opcua_ep or "N/A")
    om2.metric("Connection State", o_snap.state.value)
    om3.metric("Last Successful Comm.", o_snap.last_successful_communication or "Never")

    if isinstance(opcua_srv, DevSimulatedOPCUAServer) and opcua_srv.is_running:
        st.warning("Local OPC UA Test Server Active (Simulated Telemetry — Not Physical Equipment).")

    opcua_records = st.session_state.get("local_opcua_last_records")
    if isinstance(opcua_records, list) and opcua_records:
        st.markdown("#### Polled OPC UA Nodes (Simulated)")
        node_key_map = {
            (m.asset_id, m.sensor_name): m.source_key
            for m in opcua_pilot_cfg.asset_mappings
        }
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Node ID": node_key_map.get((r.asset_id, r.sensor_name), "N/A"),
                        "Asset Mapping": f"{r.asset_type}:{r.asset_id}",
                        "Sensor": r.sensor_name,
                        "Value": r.sensor_value,
                        "Unit": r.expected_unit,
                        "Source Timestamp": r.source_timestamp,
                        "OPC UA Status": r.source_quality,
                        "Trusted": r.is_trusted,
                    }
                    for r in opcua_records
                ]
            ),
            width="stretch",
            hide_index=True,
        )
