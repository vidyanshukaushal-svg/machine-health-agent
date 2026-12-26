"""Unified Telemetry Dashboard Workspace (Phase 2H Stage 5).

Integrates UnifiedTelemetryHub, 2H.v1 timestamp alignment, conflict detection,
ChannelSourcePolicy configuration, 8-dimension trust evaluation, snapshot-bound
approval, gated motor/pump analysis, and provenance-aware PDF reporting.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.connectivity import (
    AlignmentConfig,
    AlignmentMode,
    ChannelSourcePolicy,
    MultiCandidatePolicy,
    NormalizedTelemetryRecord,
    TelemetryProvenance,
    TimeRangeSourceRule,
    load_builtin_csv_as_records,
    normalize_uploaded_csv_result,
    record_source_identity_key,
    redact_endpoint_secrets,
)
from src.report_generator import (
    build_factory_report_data,
    generate_factory_report_pdf,
    generate_motor_report_pdf,
    generate_pump_report_pdf,
)
from src.storage import (
    DatabaseConfigError,
    DatabaseConflictError,
    HistoricalQueryService,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
    TelemetryPageResult,
    TelemetryRepository,
    TelemetryWindowQuery,
    check_database_compatibility,
    create_repository,
    resolve_database_config,
    resolve_db_backend,
)
from src.telemetry_hub import UnifiedTelemetryHub
from src.telemetry_trust import PreparedAnalysisSnapshot
from src.security import (
    AuditLogService,
    AuthenticationError,
    AuthorizationError,
    Permission,
    ROLE_PERMISSIONS,
    authorize_live_session,
    authorize_site_access,
)

ASSET_MODE_UNIFIED = "Unified Telemetry"

_UNIFIED_STATE_KEYS = (
    "unified_telemetry_hub",
    "unified_source_policies",
    "unified_prepared_snapshot",
    "unified_approval_token",
    "unified_analysis_result",
    "unified_last_loaded_sources",
    "unified_last_tz_value",
)

_PROVENANCE_CATALOG = (
    (TelemetryProvenance.SIMULATED_CSV, "CSV", True, "Built-in Simulated CSV"),
    (TelemetryProvenance.USER_CSV, "CSV", False, "User-Provided External CSV"),
    (TelemetryProvenance.SIMULATED_MQTT, "MQTT", True, "Simulated MQTT Publisher / Mock"),
    (TelemetryProvenance.EXTERNAL_MQTT, "MQTT", False, "External MQTT Telemetry"),
    (TelemetryProvenance.SIMULATED_OPCUA, "OPC UA", True, "Simulated OPC UA Server / Mock"),
    (TelemetryProvenance.EXTERNAL_OPCUA, "OPC UA", False, "External OPC UA Telemetry"),
    (TelemetryProvenance.UNKNOWN, "Unknown", None, "Unknown / Unclassified Provenance"),
)


def get_unified_hub(site_id: str = "default") -> UnifiedTelemetryHub:
    """Return the site-isolated UnifiedTelemetryHub from session state without auto-connecting."""
    norm_site = str(site_id or "default").strip().lower()
    hub = st.session_state.get("unified_telemetry_hub")
    if not isinstance(hub, UnifiedTelemetryHub) or hub.site_id != norm_site:
        hub = UnifiedTelemetryHub(max_records_per_asset=2000, site_id=norm_site)
        st.session_state["unified_telemetry_hub"] = hub
    return hub


def reset_unified_workspace_state() -> None:
    """Clear only Unified Telemetry workspace state without affecting other dashboard modes."""
    for key in _UNIFIED_STATE_KEYS:
        st.session_state.pop(key, None)


def _invalidate_unified_approval() -> None:
    """Clear prepared snapshot, approval token, and prior analysis result when inputs change."""
    st.session_state.pop("unified_prepared_snapshot", None)
    st.session_state.pop("unified_approval_token", None)
    st.session_state.pop("unified_analysis_result", None)


def _collect_connection_health_snapshots() -> dict[str, dict[str, Any]]:
    """Read existing connectivity adapter health snapshots passively (never auto-connects)."""
    snaps: dict[str, dict[str, Any]] = {}
    adapters = st.session_state.get("connectivity_adapters")
    if isinstance(adapters, dict):
        for cid, adp in adapters.items():
            if hasattr(adp, "health"):
                snaps[str(cid)] = adp.health.snapshot()
    for key in ("local_mqtt_pilot_adapter", "local_opcua_pilot_adapter"):
        adp = st.session_state.get(key)
        if adp is not None and hasattr(adp, "config") and hasattr(adp, "health"):
            snaps[str(adp.config.connection_id)] = adp.health.snapshot()
    return snaps


def build_telemetry_report_metadata(
    prepared_snapshot: PreparedAnalysisSnapshot,
    analysis_result: dict[str, Any] | None = None,
    hub: UnifiedTelemetryHub | None = None,
) -> dict[str, Any]:
    """Build redacted multi-source provenance & integrity metadata for PDF reporting."""
    trust = (
        analysis_result.get("trust_report")
        if isinstance(analysis_result, dict) and analysis_result.get("trust_report") is not None
        else prepared_snapshot.trust_report
    )
    selected_recs = list(prepared_snapshot.policy_evaluation.selected_records)
    provenances = sorted({r.source_provenance for r in selected_recs})
    protocols = sorted({r.source_protocol for r in selected_recs})
    endpoints = sorted({redact_endpoint_secrets(r.source_endpoint_id) for r in selected_recs})

    sim_flags = {r.is_simulated for r in selected_recs}
    if sim_flags == {True}:
        sim_status = "Simulated Telemetry Only"
    elif sim_flags == {False}:
        sim_status = "External / User-Provided Telemetry (Authenticity Not Implied by Provenance)"
    elif True in sim_flags and False in sim_flags:
        sim_status = "Mixed Simulated and External/User-Provided Telemetry"
    else:
        sim_status = "Unknown Simulation Status"

    dedup_count = 0
    if hub is not None:
        dedup_count = hub.get_deduplication_summary(
            prepared_snapshot.asset_type, prepared_snapshot.asset_id
        ).get("duplicate_count", 0)

    token = analysis_result.get("approval_token") if isinstance(analysis_result, dict) else None
    approval_status = (
        f"Approved ({token.approved_at_utc})"
        if token is not None
        else "Not Approved"
    )

    return {
        "provenances": provenances,
        "protocols": protocols,
        "endpoints": endpoints,
        "simulation_status": sim_status,
        "unit_verification": f"{trust.unit_verification.state}: {trust.unit_verification.explanation}",
        "timestamp_alignment": (
            f"{prepared_snapshot.alignment_config.mode.value} "
            f"(tol={prepared_snapshot.alignment_config.tolerance_sec}s, "
            f"integrity={trust.timestamp_integrity.state})"
        ),
        "data_completeness": f"{trust.data_completeness.state}: {trust.data_completeness.explanation}",
        "duplicate_count": dedup_count,
        "conflict_count": len(prepared_snapshot.alignment_report.conflicts),
        "ambiguous_count": len(prepared_snapshot.alignment_report.ambiguous_entries),
        "analysis_eligibility": trust.analysis_eligibility.state,
        "approval_status": approval_status,
        "snapshot_hash": prepared_snapshot.snapshot_hash,
        "maintenance_decision_trust": (
            f"{trust.maintenance_decision_trust.state}: {trust.maintenance_decision_trust.explanation}"
        ),
    }


def _render_trust_badge(state: str) -> str:
    upper = str(state or "").upper()
    if upper in ("PASS", "GOOD", "VERIFIED", "COMPLETE", "ELIGIBLE", "TRUSTED", "CONNECTED"):
        return f"PASS ({upper})"
    if upper in ("WARN", "PARTIAL", "UNCERTAIN", "DEGRADED", "BATCH_OR_UNATTACHED"):
        return f"WARNING ({upper})"
    if upper in ("PENDING",):
        return f"PENDING ({upper})"
    if upper in ("UNKNOWN",):
        return f"UNKNOWN ({upper})"
    return f"BLOCKED ({upper})"


def query_canonical_historian_page(
    query: TelemetryWindowQuery,
    *,
    auth_service: Any = None,
    session_secret: str | None = None,
    default_db_path: Path | str | None = None,
) -> TelemetryPageResult:
    """Query the canonical historian database after live RBAC & compatibility verification.

    Never accepts user-supplied database paths. Fails closed if authentication is
    missing/invalid or if canonical configuration conflicts with the active repository.
    """
    if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
        raise AuthenticationError("Authentication required to query historian telemetry.")

    authorize_site_access(
        auth_service,
        session_secret,
        query.site_id,
        Permission.VIEW_HISTORIAN,
        audit_service=AuditLogService(auth_service._repo),
        resource_type="historian_query",
        resource_id=f"{query.asset_type}:{query.asset_id}",
    )

    backend = resolve_db_backend()
    if backend == "postgres":
        # Fail explicitly via factory without falling back to SQLite
        create_repository(explicit_backend=backend)

    repo_from_auth = getattr(auth_service, "_repo", None)
    has_env_cfg = any(
        os.environ.get(k) and str(os.environ.get(k)).strip()
        for k in ("MHI_DB_PATH", "MHI_AUTH_DB_PATH")
    )
    if has_env_cfg or not isinstance(repo_from_auth, SQLiteTelemetryRepository):
        cfg = resolve_database_config(default_path=default_db_path)
        if isinstance(repo_from_auth, SQLiteTelemetryRepository):
            if repo_from_auth.db_path.resolve() != cfg.resolved_path:
                raise DatabaseConflictError(
                    "Active repository path does not match canonical database configuration."
                )
            check_database_compatibility(cfg.resolved_path)
            return HistoricalQueryService(repo_from_auth).query_history(
                query, auth_service=auth_service, session_secret=session_secret
            )
        repo = create_repository(
            default_db_path=default_db_path,
            require_existing_sqlite=True,
            check_sqlite_compatibility=True,
            initialize=True,
        )
        try:
            return HistoricalQueryService(repo).query_history(
                query, auth_service=auth_service, session_secret=session_secret
            )
        finally:
            repo.close()

    check_database_compatibility(repo_from_auth.db_path)
    return HistoricalQueryService(repo_from_auth).query_history(
        query, auth_service=auth_service, session_secret=session_secret
    )


def _resolve_canonical_repo_for_read(
    auth_service: Any,
    default_db_path: Path | str | None = None,
) -> tuple[TelemetryRepository, bool]:
    """Return (repo, should_close) bound strictly to the canonical DB."""
    backend = resolve_db_backend()
    if backend == "postgres":
        create_repository(explicit_backend=backend)

    repo_from_auth = getattr(auth_service, "_repo", None)
    has_env_cfg = any(
        os.environ.get(k) and str(os.environ.get(k)).strip()
        for k in ("MHI_DB_PATH", "MHI_AUTH_DB_PATH")
    )
    if has_env_cfg or not isinstance(repo_from_auth, SQLiteTelemetryRepository):
        cfg = resolve_database_config(default_path=default_db_path)
        if isinstance(repo_from_auth, SQLiteTelemetryRepository):
            if repo_from_auth.db_path.resolve() != cfg.resolved_path:
                raise DatabaseConflictError(
                    "Active repository path does not match canonical database configuration."
                )
            check_database_compatibility(cfg.resolved_path)
            return repo_from_auth, False
        repo = create_repository(
            default_db_path=default_db_path,
            require_existing_sqlite=True,
            check_sqlite_compatibility=True,
            initialize=True,
        )
        return repo, True

    check_database_compatibility(repo_from_auth.db_path)
    return repo_from_auth, False


def read_worker_health_snapshot(
    *,
    auth_service: Any = None,
    session_secret: str | None = None,
    site_id: str = "default",
    now_utc: datetime | None = None,
    default_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Read persisted worker & adapter health from canonical DB with stale detection and site RBAC."""
    if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
        raise AuthenticationError("Authentication required to inspect worker health.")

    ctx, norm_site = authorize_site_access(
        auth_service,
        session_secret,
        site_id,
        Permission.VIEW_HISTORIAN,
        audit_service=AuditLogService(auth_service._repo),
        resource_type="worker_health",
        resource_id=str(site_id),
    )
    include_sensitive = Permission.APPROVE_SNAPSHOT in ROLE_PERMISSIONS.get(ctx.role, frozenset())

    repo, should_close = _resolve_canonical_repo_for_read(auth_service, default_db_path=default_db_path)
    try:
        ws = repo.get_worker_status("default", site_id=norm_site)
        adapters = repo.list_adapter_health(site_id=norm_site)
    finally:
        if should_close:
            repo.close()

    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    worker_dict: dict[str, Any] | None = None
    if ws is not None:
        hb_str = ws.last_heartbeat_utc
        is_stale_hb = False
        try:
            hb_dt = datetime.fromisoformat(hb_str.replace("Z", "+00:00"))
            if hb_dt.tzinfo is None:
                hb_dt = hb_dt.replace(tzinfo=timezone.utc)
            age_sec = (now_dt - hb_dt).total_seconds()
            stale_thresh = max(3.0 * float(ws.heartbeat_interval_sec), 15.0)
            if ws.status in ("STARTING", "RUNNING", "PAUSED_BACKPRESSURE", "DEGRADED") and age_sec > stale_thresh:
                is_stale_hb = True
        except ValueError:
            is_stale_hb = True

        effective_status = "STALE / UNRESPONSIVE" if is_stale_hb else ws.status
        worker_dict = {
            "effective_status": effective_status,
            "persisted_status": ws.status,
            "is_stale_heartbeat": is_stale_hb,
            "last_heartbeat_utc": ws.last_heartbeat_utc,
            "last_successful_commit_utc": ws.last_successful_commit_utc,
            "staging_queue_size": ws.staging_queue_size,
            "staging_queue_capacity": ws.staging_queue_capacity,
            "queue_utilization_pct": ws.queue_utilization_pct,
            "received_count": ws.received_count,
            "staged_count": ws.staged_count,
            "committed_count": ws.committed_count,
            "duplicate_count": ws.duplicate_count,
            "rejected_count": ws.rejected_count,
            "failed_count": ws.failed_count,
            "recovered_count": ws.recovered_count,
        }
        if include_sensitive:
            worker_dict["instance_id"] = ws.instance_id
            worker_dict["last_error_code"] = ws.last_error_code
            worker_dict["last_error_summary"] = ws.last_error_summary

    adapter_rows: list[dict[str, Any]] = []
    for adp in adapters:
        row: dict[str, Any] = {
            "Protocol": adp.protocol,
            "State": adp.connection_state,
            "Last Message (UTC)": adp.last_message_utc or "None",
            "Buffer": f"{adp.buffer_size}/{adp.buffer_capacity}",
            "Dropped": adp.dropped_count,
            "Duplicates": adp.duplicate_count,
        }
        if include_sensitive:
            row["Connection ID"] = adp.connection_id
            row["Endpoint (Redacted)"] = adp.endpoint_redacted
            row["Last Failure (Redacted)"] = adp.last_failure_reason_redacted or ""
        adapter_rows.append(row)

    return {
        "worker": worker_dict,
        "adapters": adapter_rows,
        "include_sensitive_diagnostics": include_sensitive,
    }


def render_unified_telemetry_section(
    *,
    motor_data_path: Path | str | None = None,
    pump_data_path: Path | str | None = None,
    auth_context: Any = None,
) -> None:
    """Render the complete Stage 5 Unified Telemetry workspace without auto-connecting."""
    st.subheader("Unified Multi-Protocol Telemetry Intelligence")
    st.caption(
        "Inspect CSV, MQTT, and OPC UA telemetry in one provenance-aware hub. "
        "No automatic protocol connections or polling occur on startup; analysis requires "
        "explicit source policies, verified units, and snapshot-bound user approval."
    )

    auth_svc = st.session_state.get("auth_service")
    sess_sec = st.session_state.get("auth_session_secret")
    authorized_site_ids = ["default"]
    site_labels: dict[str, str] = {"default": "default — Default Factory Site"}
    if auth_svc is not None and isinstance(sess_sec, str) and sess_sec.strip():
        try:
            auth_sites = auth_svc.list_authorized_sites(actor_session_secret=sess_sec)
            if auth_sites:
                authorized_site_ids = [s.site_id for s in auth_sites]
                site_labels = {s.site_id: f"{s.site_id} — {s.display_name}" for s in auth_sites}
            else:
                authorized_site_ids = []
        except (AuthenticationError, AuthorizationError) as exc:
            st.error(f"Unable to load authorized sites: {exc}")
            return

    if not authorized_site_ids:
        st.warning("No active factory sites are assigned to your account. Contact an Administrator.")
        return

    selected_site_id = st.selectbox(
        "Authorized Factory Site",
        authorized_site_ids,
        format_func=lambda sid: site_labels.get(sid, sid),
        key="unified_site_selector",
    )
    if st.session_state.get("unified_active_site_id") != selected_site_id:
        if "unified_active_site_id" in st.session_state:
            _invalidate_unified_approval()
            st.session_state.pop("unified_hist_last_page", None)
        st.session_state["unified_active_site_id"] = selected_site_id

    hub = get_unified_hub(site_id=selected_site_id)
    conn_snaps = _collect_connection_health_snapshots()

    # Opt-in CSV source timezone localization (never assumes UTC by default)
    tz_options = ["None (Do Not Assume UTC)", "UTC", "Asia/Kolkata", "America/New_York", "Europe/London"]
    selected_tz_label = st.selectbox(
        "CSV Source Timezone (Opt-In for Naive CSV Timestamps)",
        tz_options,
        index=0,
        key="unified_csv_source_timezone",
        help="Confirming a source timezone localizes naive CSV timestamps to UTC for alignment; it does not prove the source clock is accurate.",
    )
    selected_source_tz = None if selected_tz_label.startswith("None") else selected_tz_label
    if st.session_state.get("unified_last_tz_value") != selected_source_tz:
        if "unified_last_tz_value" in st.session_state:
            _invalidate_unified_approval()
            st.warning("CSV source timezone changed; prior snapshot and approval invalidated. Re-load/sync CSV and re-prepare snapshot.")
        st.session_state["unified_last_tz_value"] = selected_source_tz

    # Workspace action bar (explicit user actions only)
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("Load Built-in Motor CSV", key="unified_load_builtin_motor_btn"):
            recs = load_builtin_csv_as_records(
                "motor", csv_path=motor_data_path, source_timezone=selected_source_tz
            )
            hub.ingest_records(recs)
            _invalidate_unified_approval()
    with b2:
        if st.button("Load Built-in Pump CSV", key="unified_load_builtin_pump_btn"):
            recs = load_builtin_csv_as_records(
                "pump", csv_path=pump_data_path, source_timezone=selected_source_tz
            )
            hub.ingest_records(recs)
            _invalidate_unified_approval()
    with b3:
        if st.button("Sync Buffered Session Telemetry", key="unified_sync_session_btn"):
            pulled = 0
            for atype in ("motor", "pump"):
                ext_state = st.session_state.get(f"external_upload_state_{atype}")
                if isinstance(ext_state, dict) and ext_state.get("is_valid"):
                    confirmed = bool(
                        st.session_state.get(f"confirm_units_{atype}_{ext_state.get('provenance', {}).get('fingerprint', 'none')}", False)
                    )
                    pulled += hub.ingest_records(
                        normalize_uploaded_csv_result(
                            ext_state,
                            units_confirmed=confirmed,
                            source_timezone=selected_source_tz,
                        )
                    )
            adapters = st.session_state.get("connectivity_adapters")
            if isinstance(adapters, dict):
                for adp in adapters.values():
                    if hasattr(adp, "buffer"):
                        buf_recs = (
                            adp.buffer.peek_recent()
                            if hasattr(adp.buffer, "peek_recent")
                            else adp.buffer.peek_all()
                        )
                        pulled += hub.ingest_records(buf_recs)
            for key in ("local_mqtt_pilot_adapter", "local_opcua_pilot_adapter"):
                adp = st.session_state.get(key)
                if adp is not None and hasattr(adp, "buffer"):
                    buf_recs = (
                        adp.buffer.peek_recent()
                        if hasattr(adp.buffer, "peek_recent")
                        else adp.buffer.peek_all()
                    )
                    pulled += hub.ingest_records(buf_recs)
            if pulled > 0:
                _invalidate_unified_approval()
            st.info(f"Synced {pulled} buffered/uploaded record(s) into UnifiedTelemetryHub.")
    with b4:
        if st.button("Reset Unified Workspace", key="unified_reset_workspace_btn"):
            reset_unified_workspace_state()
            st.rerun()

    all_records = hub.get_all_records()

    # 1. Source Overview
    st.markdown("### 1. Source Overview")
    overview_rows = []
    for prov_enum, proto_label, sim_flag, desc in _PROVENANCE_CATALOG:
        matching = [r for r in all_records if r.source_provenance == prov_enum.value]
        if prov_enum == TelemetryProvenance.UNKNOWN and not matching:
            continue
        endpoints = sorted({redact_endpoint_secrets(r.source_endpoint_id) for r in matching})
        latest_recv = max((r.received_timestamp for r in matching), default="None")
        stale_cnt = sum(1 for r in matching if r.is_stale)
        sim_text = (
            "Simulated"
            if sim_flag is True
            else ("External / User-Provided" if sim_flag is False else "Unknown")
        )
        overview_rows.append(
            {
                "Provenance": prov_enum.value,
                "Description": desc,
                "Protocol": proto_label,
                "Simulation Status": sim_text,
                "Endpoints (Redacted)": ", ".join(endpoints) if endpoints else "None",
                "Records": len(matching),
                "Latest Received": latest_recv,
                "Freshness": f"{stale_cnt} stale" if stale_cnt else ("Fresh" if matching else "No Data"),
            }
        )
    st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)

    if conn_snaps:
        st.caption(
            "Attached Connection Health (separate from telemetry trust): "
            + ", ".join(f"{cid}={snap.get('state')}" for cid, snap in sorted(conn_snaps.items()))
        )

    # Read-only persisted Background Ingestion Worker & Adapter Health (no second worker started)
    _auth_svc_w = st.session_state.get("auth_service")
    _sess_sec_w = st.session_state.get("auth_session_secret")
    if _auth_svc_w is not None and isinstance(_sess_sec_w, str) and _sess_sec_w.strip():
        with st.expander("Background Ingestion Worker & Adapter Health (Read-Only)", expanded=False):
            try:
                wh = read_worker_health_snapshot(
                    auth_service=_auth_svc_w,
                    session_secret=_sess_sec_w,
                    site_id=selected_site_id,
                )
                w_info = wh.get("worker")
                if w_info is None:
                    st.info("No headless ingestion worker heartbeat recorded in the canonical database yet.")
                else:
                    wc1, wc2, wc3, wc4 = st.columns(4)
                    wc1.metric("Worker Status", str(w_info["effective_status"]))
                    wc2.metric(
                        "Queue Depth",
                        f"{w_info['staging_queue_size']}/{w_info['staging_queue_capacity']}",
                    )
                    wc3.metric("Committed Records", str(w_info["committed_count"]))
                    wc4.metric("Rejected / Failed", f"{w_info['rejected_count']} / {w_info['failed_count']}")
                    if w_info["is_stale_heartbeat"]:
                        st.warning(
                            f"Worker heartbeat is STALE (last heartbeat: {w_info['last_heartbeat_utc']}); "
                            "ingestion is NOT healthy."
                        )
                    else:
                        st.caption(
                            f"Last Heartbeat: {w_info['last_heartbeat_utc']} · "
                            f"Last Commit: {w_info['last_successful_commit_utc'] or 'None'}"
                        )
                    if wh["include_sensitive_diagnostics"]:
                        st.caption(f"Worker Instance ID: {w_info.get('instance_id', 'N/A')}")
                        if w_info.get("last_error_summary"):
                            st.error(
                                f"Worker Diagnostic ({w_info.get('last_error_code', 'ERROR')}): "
                                f"{w_info['last_error_summary']}"
                            )
                if wh["adapters"]:
                    st.dataframe(pd.DataFrame(wh["adapters"]), width="stretch", hide_index=True)
            except (AuthenticationError, AuthorizationError, StorageIntegrityError, DatabaseConfigError, DatabaseConflictError) as exc:
                st.error(f"Worker health unavailable: {exc}")

    with st.expander("Historical Historian (Read-Only · Canonical Local SQLite DB)", expanded=False):
        st.caption(
            "Historical inspection against the server-configured canonical historian database only. "
            "Arbitrary database path selection is disabled; loaded records require explicit "
            "Snapshot Preparation & Approval before analysis."
        )
        hc1, hc2, hc3, hc4 = st.columns(4)
        from src.asset_registry import list_registered_asset_types

        h_atype = hc1.selectbox("Historian Asset Type", list(list_registered_asset_types()), key="unified_hist_atype")
        h_aid = hc2.text_input("Historian Asset ID", value="Motor_01" if h_atype == "motor" else "Pump_01", key="unified_hist_aid")
        h_start = hc3.text_input("Start UTC (optional)", value="", key="unified_hist_start")
        h_end = hc4.text_input("End UTC (optional)", value="", key="unified_hist_end")

        hs1, hs2 = st.columns([3, 1])
        h_sensor = hs1.text_input("Sensor Filter (optional, comma-separated)", value="", key="unified_hist_sensors")
        h_page_size = hs2.number_input("Page Size", min_value=1, max_value=500, value=50, key="unified_hist_page_size")

        hb1, hb2 = st.columns(2)
        if hb1.button("Query Historian Page", key="unified_hist_query_btn"):
            try:
                sensors = tuple(s.strip() for s in h_sensor.split(",") if s.strip())
                q = TelemetryWindowQuery(
                    asset_type=h_atype,
                    asset_id=h_aid,
                    start_utc=h_start.strip() or None,
                    end_utc=h_end.strip() or None,
                    sensor_names=sensors,
                    page_size=int(h_page_size),
                    site_id=selected_site_id,
                )
                page = query_canonical_historian_page(
                    q,
                    auth_service=st.session_state.get("auth_service"),
                    session_secret=st.session_state.get("auth_session_secret"),
                )
                st.session_state["unified_hist_last_page"] = page
            except (
                ValueError,
                StorageIntegrityError,
                DatabaseConfigError,
                DatabaseConflictError,
                AuthenticationError,
                AuthorizationError,
            ) as exc:
                st.error(f"Historian query failed: {exc}")

        last_page = st.session_state.get("unified_hist_last_page")
        if last_page is not None and getattr(last_page, "records", None):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Sensor": r.sensor_name,
                            "Value": r.sensor_value,
                            "Unit": r.expected_unit,
                            "Unit Verified": r.unit_verified,
                            "Source Timestamp": r.source_timestamp,
                            "Timezone Status": r.timezone_status,
                            "Quality": r.source_quality,
                            "Provenance": r.source_provenance,
                        }
                        for r in last_page.records
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            if hb2.button("Load Page into Hub for Review", key="unified_hist_load_hub_btn"):
                loaded = hub._ingest_in_memory(list(last_page.records))
                _invalidate_unified_approval()
                st.success(f"Loaded {loaded} historical record(s) into UnifiedTelemetryHub (prior approvals cleared).")
                st.rerun()

    if not all_records:
        st.info(
            "UnifiedTelemetryHub is currently empty. Load built-in simulated CSVs or sync "
            "uploaded CSV / buffered connectivity telemetry above to begin inspection."
        )
        return

    # 2. Asset and Sensor Explorer
    from src.asset_registry import get_asset_spec, list_registered_asset_types

    st.markdown("### 2. Asset & Sensor Explorer")
    available_types = [t for t in list_registered_asset_types() if hub.get_asset_ids(t)]
    if not available_types:
        available_types = list(list_registered_asset_types())

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sel_asset_type = st.selectbox("Asset Type", available_types, key="unified_asset_type")
    asset_ids = hub.get_asset_ids(sel_asset_type)
    if not asset_ids:
        st.info(f"No records loaded for asset type '{sel_asset_type}'.")
        return
    with f2:
        sel_asset_id = st.selectbox("Asset ID", asset_ids, key="unified_asset_id")

    asset_records = hub.get_records(sel_asset_type, sel_asset_id)
    spec = get_asset_spec(sel_asset_type)
    sensor_opts = ["All Sensors", *spec.sensor_channels]
    source_opts = ["All Sources", *sorted({record_source_identity_key(r) for r in asset_records})]
    with f3:
        sel_sensor = st.selectbox("Sensor Channel", sensor_opts, key="unified_filter_sensor")
    with f4:
        sel_source = st.selectbox("Source Identity", source_opts, key="unified_filter_source")

    filtered_recs = [
        r
        for r in asset_records
        if (sel_sensor == "All Sensors" or r.sensor_name == sel_sensor)
        and (sel_source == "All Sources" or record_source_identity_key(r) == sel_source)
    ]

    explorer_rows = [
        {
            "Sensor": r.sensor_name,
            "Value": r.sensor_value,
            "Unit": r.expected_unit,
            "Unit Verified": r.unit_verified,
            "Source Timestamp": r.source_timestamp or "MISSING",
            "Received Timestamp": r.received_timestamp,
            "Timezone Status": r.timezone_status,
            "Source Quality": r.source_quality,
            "Provenance": r.source_provenance,
            "Stale": r.is_stale,
            "Source Key": redact_endpoint_secrets(record_source_identity_key(r)),
        }
        for r in filtered_recs[-100:]
    ]
    st.dataframe(pd.DataFrame(explorer_rows), width="stretch", hide_index=True)

    # 3. Duplicate, Conflict and Alignment Workspace
    st.markdown("### 3. Conflicts, Duplicates & Alignment Inspection")
    a_col1, a_col2, a_col3 = st.columns(3)
    with a_col1:
        mode_val = st.selectbox(
            "Alignment Mode",
            [AlignmentMode.EXACT_UTC.value, AlignmentMode.WINDOWED_UTC.value],
            key="unified_align_mode",
        )
    with a_col2:
        tol_val = st.number_input(
            "Alignment Tolerance (sec)",
            min_value=0.0,
            max_value=60.0,
            value=0.0 if mode_val == AlignmentMode.EXACT_UTC.value else 2.0,
            step=0.5,
            disabled=(mode_val == AlignmentMode.EXACT_UTC.value),
            key="unified_align_tol",
        )
    with a_col3:
        multi_pol_val = st.selectbox(
            "Multi-Candidate Policy",
            [p.value for p in MultiCandidatePolicy],
            key="unified_multi_cand_policy",
        )

    align_cfg = AlignmentConfig(
        mode=AlignmentMode(mode_val),
        tolerance_sec=0.0 if mode_val == AlignmentMode.EXACT_UTC.value else float(tol_val),
        multi_candidate_policy=MultiCandidatePolicy(multi_pol_val),
    )
    prev_prepared = st.session_state.get("unified_prepared_snapshot")
    if isinstance(prev_prepared, PreparedAnalysisSnapshot) and prev_prepared.alignment_config != align_cfg:
        _invalidate_unified_approval()
        st.warning("Alignment configuration changed; prior snapshot and approval invalidated. Re-prepare and re-approve.")
    dedup_summary = hub.get_deduplication_summary(sel_asset_type, sel_asset_id)
    align_report = hub.build_alignment_report(sel_asset_type, sel_asset_id, config=align_cfg)

    tab_dup, tab_conf, tab_align = st.tabs(["Duplicate Evidence", "Conflict Evidence", "Alignment Inspection"])
    with tab_dup:
        d1, d2, d3 = st.columns(3)
        d1.metric("Raw Arrivals", str(dedup_summary["raw_arrival_count"]))
        d2.metric("Accepted Records", str(dedup_summary["accepted_count"]))
        d3.metric("Duplicates Dropped", str(dedup_summary["duplicate_count"]))
        if dedup_summary["duplicate_evidence"]:
            st.dataframe(pd.DataFrame(dedup_summary["duplicate_evidence"]), width="stretch", hide_index=True)
        else:
            st.caption("No scoped duplicates detected for this asset.")

    with tab_conf:
        if align_report.conflicts:
            conf_rows = [
                {
                    "Category": c.category.value,
                    "Sensor": c.sensor_name,
                    "Timestamp (UTC)": c.aligned_timestamp_utc or "N/A",
                    "Blocking": c.blocking,
                    "Competing Sources": len({record_source_identity_key(r) for r in c.records}),
                    "Details": redact_endpoint_secrets(c.details),
                }
                for c in align_report.conflicts
            ]
            st.dataframe(pd.DataFrame(conf_rows), width="stretch", hide_index=True)
        else:
            st.caption("No cross-source conflicts or staleness/lag warnings detected.")

    with tab_align:
        al1, al2, al3 = st.columns(3)
        al1.metric("Aligned Anchors", str(len(align_report.anchors_utc)))
        al2.metric("Ambiguous Buckets", str(len(align_report.ambiguous_entries)))
        al3.metric("Unaligned Records", str(len(align_report.unaligned_records)))
        if align_report.ambiguous_entries:
            st.warning(
                f"{len(align_report.ambiguous_entries)} ambiguous bucket(s) detected; "
                "trusted analysis is blocked until resolved."
            )
        if align_report.superseded_candidates:
            with st.expander(f"Superseded Candidates ({len(align_report.superseded_candidates)})"):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Sensor": r.sensor_name,
                                "Source Timestamp": r.source_timestamp,
                                "Value": r.sensor_value,
                                "Source": redact_endpoint_secrets(record_source_identity_key(r)),
                            }
                            for r in align_report.superseded_candidates
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )

    # 4. Source Policy Configuration
    st.markdown("### 4. Channel Source Policy Configuration")
    policies_store: dict[str, dict[str, ChannelSourcePolicy]] = st.session_state.setdefault(
        "unified_source_policies", {}
    )
    asset_pol_key = f"{sel_asset_type}:{sel_asset_id}"
    asset_policies: dict[str, ChannelSourcePolicy] = policies_store.setdefault(asset_pol_key, {})

    sources_by_ch: dict[str, list[str]] = {}
    for ch in spec.sensor_channels:
        sources_by_ch[ch] = sorted({record_source_identity_key(r) for r in asset_records if r.sensor_name == ch})

    competing_chs = [ch for ch, srcs in sources_by_ch.items() if len(srcs) > 1]
    if competing_chs:
        st.warning(f"Competing sources detected on channels: {', '.join(competing_chs)}. Explicit ChannelSourcePolicy required.")
        for ch in competing_chs:
            with st.expander(f"Configure Policy for `{ch}`", expanded=True):
                pol_type = st.radio(
                    f"Policy Mode ({ch})",
                    ["None (Block)", "Window-Wide Pin", "UTC Time-Range Transition"],
                    key=f"unified_pol_mode_{asset_pol_key}_{ch}",
                    horizontal=True,
                )
                if pol_type == "Window-Wide Pin":
                    chosen_src = st.selectbox(
                        f"Pinned Source ({ch})",
                        sources_by_ch[ch],
                        key=f"unified_pin_src_{asset_pol_key}_{ch}",
                    )
                    if st.button(f"Apply Pin ({ch})", key=f"unified_apply_pin_{asset_pol_key}_{ch}"):
                        asset_policies[ch] = ChannelSourcePolicy(sensor_name=ch, pinned_source_key=chosen_src)
                        _invalidate_unified_approval()
                        st.success(f"Pinned '{ch}' to '{redact_endpoint_secrets(chosen_src)}'.")
                elif pol_type == "UTC Time-Range Transition":
                    c_s1, c_e1, c_src1 = st.columns(3)
                    s1 = c_s1.text_input("Rule 1 Start UTC", value="2026-01-01T00:00:00Z", key=f"unified_r1s_{asset_pol_key}_{ch}")
                    e1 = c_e1.text_input("Rule 1 End UTC", value="2027-01-01T00:00:00Z", key=f"unified_r1e_{asset_pol_key}_{ch}")
                    src1 = c_src1.selectbox("Rule 1 Source", sources_by_ch[ch], key=f"unified_r1src_{asset_pol_key}_{ch}")
                    approve_tr = st.checkbox(
                        f"Approve multi-source time-range transition for '{ch}'",
                        key=f"unified_tr_app_{asset_pol_key}_{ch}",
                    )
                    if st.button(f"Apply Time-Range Policy ({ch})", key=f"unified_apply_tr_{asset_pol_key}_{ch}"):
                        try:
                            rule = TimeRangeSourceRule(
                                start_utc=s1,
                                end_utc=e1,
                                source_key=src1,
                                approved_by_user=approve_tr,
                            )
                            asset_policies[ch] = ChannelSourcePolicy(sensor_name=ch, time_ranges=(rule,))
                            _invalidate_unified_approval()
                            st.success(f"Applied time-range policy for '{ch}'.")
                        except ValueError as exc:
                            st.error(f"Invalid policy: {exc}")
                else:
                    if ch in asset_policies:
                        asset_policies.pop(ch, None)
                        _invalidate_unified_approval()
    else:
        st.caption("All observed channels currently have at most one contributing source.")

    # 5 & 6. Trust, Snapshot Approval & Gated Execution
    st.markdown("### 5. Trust Evaluation, Snapshot Approval & Analysis")
    current_token = st.session_state.get("unified_approval_token")
    current_analysis = st.session_state.get("unified_analysis_result")

    _can_operate = (
        auth_context is None
        or Permission.APPROVE_SNAPSHOT in ROLE_PERMISSIONS.get(getattr(auth_context, "role", None), frozenset())
    )
    if not _can_operate:
        st.info(
            "Read-only Viewer access: snapshot preparation, approval, and analysis execution "
            "require Operator or Administrator permissions."
        )

    if st.button("Prepare Analysis Snapshot", disabled=not _can_operate, key="unified_prepare_snap_btn"):
        prepared = hub.prepare_analysis_snapshot(
            sel_asset_type,
            sel_asset_id,
            channel_policies=asset_policies,
            alignment_config=align_cfg,
            connection_health_snapshots=conn_snaps,
            approval_token=current_token,
        )
        st.session_state["unified_prepared_snapshot"] = prepared
        if current_token is not None and current_token.snapshot_hash != prepared.snapshot_hash:
            st.session_state.pop("unified_approval_token", None)
            st.session_state.pop("unified_analysis_result", None)
            st.warning("Previous approval was invalidated because the snapshot changed.")

    prepared_snap = st.session_state.get("unified_prepared_snapshot")
    if isinstance(prepared_snap, PreparedAnalysisSnapshot):
        if prepared_snap.asset_type != sel_asset_type or prepared_snap.asset_id != sel_asset_id:
            prepared_snap = None
        elif sorted(prepared_snap.source_policies, key=lambda p: p.sensor_name) != sorted(
            asset_policies.values(), key=lambda p: p.sensor_name
        ):
            _invalidate_unified_approval()
            prepared_snap = None
            st.warning("Source policy changed; prior snapshot, approval, and analysis result invalidated. Re-prepare and re-approve.")

    if isinstance(prepared_snap, PreparedAnalysisSnapshot):
        st.code(f"Snapshot Hash: {prepared_snap.snapshot_hash}", language=None)
        trust = (
            current_analysis.get("trust_report")
            if isinstance(current_analysis, dict) and current_analysis.get("snapshot_hash") == prepared_snap.snapshot_hash
            else prepared_snap.trust_report
        )
        dim_rows = [
            {
                "Dimension": dim.dimension,
                "Status": _render_trust_badge(dim.state),
                "Blocks Analysis": dim.blocks_analysis,
                "Blocks Trusted Diagnosis": dim.blocks_trusted_diagnosis,
                "Explanation": dim.explanation,
            }
            for dim in (
                trust.connection_health,
                trust.message_validity,
                trust.source_quality,
                trust.timestamp_integrity,
                trust.unit_verification,
                trust.data_completeness,
                trust.analysis_eligibility,
                trust.maintenance_decision_trust,
            )
        ]
        st.dataframe(pd.DataFrame(dim_rows), width="stretch", hide_index=True)

        if not prepared_snap.ready_for_approval:
            for reason in prepared_snap.blocking_reasons:
                st.error(f"Blocked: {reason}")
        else:
            auth_svc = st.session_state.get("auth_service")
            sess_sec = st.session_state.get("auth_session_secret")
            c_app, c_run = st.columns(2)
            with c_app:
                if st.button("Approve Prepared Snapshot", disabled=not _can_operate, key="unified_approve_snap_btn"):
                    try:
                        tok = hub.approve_snapshot(
                            prepared_snap,
                            auth_service=auth_svc,
                            session_secret=sess_sec,
                        )
                        st.session_state["unified_approval_token"] = tok
                        st.success("Snapshot approved. Ready to execute gated analysis.")
                    except Exception as exc:
                        st.error(str(exc))
            with c_run:
                tok_now = st.session_state.get("unified_approval_token")
                can_run = _can_operate and tok_now is not None and tok_now.snapshot_hash == prepared_snap.snapshot_hash
                if st.button("Run Approved Analysis", disabled=not can_run, key="unified_run_analysis_btn"):
                    try:
                        res = hub.run_approved_analysis(
                            sel_asset_type,
                            sel_asset_id,
                            approval_token=tok_now,
                            channel_policies=asset_policies,
                            alignment_config=align_cfg,
                            connection_health_snapshots=conn_snaps,
                            auth_service=auth_svc,
                            session_secret=sess_sec,
                        )
                        st.session_state["unified_analysis_result"] = res
                    except Exception as exc:
                        st.error(str(exc))

    # 6. Results & Provenance-Aware PDF Reporting
    res_now = st.session_state.get("unified_analysis_result")
    if isinstance(res_now, dict) and isinstance(prepared_snap, PreparedAnalysisSnapshot) and res_now.get("snapshot_hash") == prepared_snap.snapshot_hash:
        st.markdown("### 6. Approved Analysis Results & PDF Reports")
        if res_now["asset_type"] == "motor":
            ma = res_now["motor_analysis"]
            dec = res_now["maintenance_decision"]
            r1, r2, r3 = st.columns(3)
            r1.metric("Equipment Condition", str(ma.get("overall_status", "N/A")))
            r2.metric("Maintenance Urgency", str(dec.get("urgency", "N/A")))
            r3.metric("Maintenance Trust", res_now["trust_report"].maintenance_decision_trust.state)
            st.caption(f"Provenance: {', '.join(res_now['provenances'])} · Snapshot: {res_now['snapshot_hash'][:16]}")
            meta = build_telemetry_report_metadata(prepared_snap, res_now, hub=hub)
            motor_pdf = generate_motor_report_pdf(
                ma,
                data_quality=ma.get("data_quality"),
                dataset_label=f"Unified Telemetry ({', '.join(res_now['provenances'])})",
                maintenance_decision=dec,
                telemetry_metadata=meta,
            )
            st.download_button(
                "Download Motor PDF Report",
                data=motor_pdf,
                file_name=f"unified_motor_{sel_asset_id}.pdf",
                mime="application/pdf",
                key="unified_dl_motor_pdf",
            )
        else:
            pa = res_now["pump_analysis"]
            dec = pa.get("maintenance_decision", {}) if isinstance(pa, dict) else {}
            r1, r2, r3 = st.columns(3)
            r1.metric("Equipment Condition", str(pa.get("overall_status", "N/A")))
            r2.metric("Maintenance Urgency", str(dec.get("urgency", "N/A")))
            r3.metric("Maintenance Trust", res_now["trust_report"].maintenance_decision_trust.state)

            meta = build_telemetry_report_metadata(prepared_snap, res_now, hub=hub)
            pump_pdf = generate_pump_report_pdf(
                pa,
                dataset_label=f"Unified Telemetry ({', '.join(res_now['provenances'])})",
                telemetry_metadata=meta,
            )
            factory_data = build_factory_report_data(
                None,
                {"pump_analyses": {sel_asset_id: pa}},
                dataset_label=f"Unified Telemetry ({', '.join(res_now['provenances'])})",
                telemetry_metadata=meta,
            )
            factory_pdf = generate_factory_report_pdf(factory_data)
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download Pump PDF Report (With Provenance)",
                    data=pump_pdf,
                    file_name=f"unified_pump_{sel_asset_id}.pdf",
                    mime="application/pdf",
                    key="unified_dl_pump_pdf",
                )
            with d2:
                st.download_button(
                    "Download Factory PDF Report (With Provenance)",
                    data=factory_pdf,
                    file_name=f"unified_factory_{sel_asset_id}.pdf",
                    mime="application/pdf",
                    key="unified_dl_factory_pdf",
                )
