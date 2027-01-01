"""Pure, UI-free Unified Multi-Asset Factory Intelligence orchestration (Phase 2C.1).

Dispatches registered assets via ``src.asset_registry`` without forcing motor
and pump sensors into a shared schema, preserves machine-specific outputs,
aggregates fleet-level condition and trust counts without hiding critical or
untrusted assets, and builds a deterministic five-tier maintenance queue.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from typing import Any, Callable

import pandas as pd

from src.asset_registry import (
    _normalize_id_value,
    get_asset_spec,
    list_registered_asset_types,
    resolve_asset_id_column,
)
from src.data_quality import assess_asset_data_quality
from src.historical_monitoring import analyze_motor_history, analyze_motor_persistence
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
from src.motor_analysis import analyze_motor_with_quality
from src.motor_statistics import calculate_motor_statistics_from_df
from src.pump_analysis import analyze_single_pump

_CONDITION_KEYS = ("Normal", "Warning", "Critical", "Insufficient Data")
_URGENCY_TIERS = (
    URGENCY_VERIFY_TELEMETRY,
    URGENCY_URGENT_REVIEW,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_ROUTINE_MONITORING,
)


def _resolve_target_asset_id(
    df: pd.DataFrame | None,
    asset_type: str,
    asset_id: str | None,
) -> tuple[str | None, str]:
    """Resolve explicit or unambiguous single-asset ID without inventing fake IDs."""
    spec = get_asset_spec(asset_type)
    fallback_id = "Unknown Pump" if spec.asset_type == "pump" else "Unknown Motor"

    if asset_id is not None:
        norm = _normalize_id_value(asset_id)
        return norm, (norm if norm is not None else fallback_id)

    if not isinstance(df, pd.DataFrame) or df.empty:
        return None, fallback_id

    id_col = resolve_asset_id_column(df, spec.asset_type)
    if id_col not in df.columns:
        return None, fallback_id

    unique_ids = sorted(
        {
            norm
            for norm in (_normalize_id_value(v) for v in df[id_col].tolist())
            if norm is not None
        }
    )
    if len(unique_ids) == 1:
        return unique_ids[0], unique_ids[0]
    return None, fallback_id


def _filter_asset_dataframe(
    df: pd.DataFrame | None,
    asset_type: str,
    resolved_id: str | None,
) -> pd.DataFrame:
    """Return an isolated copy of df filtered strictly to resolved_id."""
    spec = get_asset_spec(asset_type)
    if not isinstance(df, pd.DataFrame) or df.empty or resolved_id is None:
        return pd.DataFrame(columns=df.columns if isinstance(df, pd.DataFrame) else None)

    id_col = resolve_asset_id_column(df, spec.asset_type)
    if id_col not in df.columns:
        return pd.DataFrame(columns=df.columns)

    mask = pd.Series(
        [_normalize_id_value(v) == resolved_id for v in df[id_col].tolist()],
        index=df.index,
        dtype=bool,
    )
    sub = df.loc[mask].copy(deep=True)
    if not sub.empty and spec.id_column not in sub.columns:
        sub[spec.id_column] = resolved_id
    return sub


def analyze_registered_asset(
    asset_type: str,
    df: pd.DataFrame,
    asset_id: str | None = None,
    config: dict[str, Any] | None = None,
    reference_time: Any = None,
) -> dict[str, Any]:
    """Dispatch one registered asset to its canonical engine and return a unified contract."""
    spec = get_asset_spec(asset_type)
    resolved_id, display_id = _resolve_target_asset_id(df, spec.asset_type, asset_id)
    sub = _filter_asset_dataframe(df, spec.asset_type, resolved_id)

    if resolved_id is None or sub.empty:
        dq = assess_asset_data_quality(
            pd.DataFrame(),
            asset_type=spec.asset_type,
            asset_id=display_id,
            config=config,
            reference_time=reference_time,
        )
        raw_empty: dict[str, Any] = {
            "asset_type": spec.asset_type,
            "asset_id": resolved_id,
            "overall_status": "Insufficient Data",
            "reading_count": 0,
            "sensor_results": {ch: "Insufficient Data" for ch in spec.sensor_channels},
            "data_quality": dq,
            "is_analysis_trusted": False,
        }
        if spec.asset_type == "motor":
            raw_empty["motor_name"] = display_id
        else:
            raw_empty["pump_id"] = display_id

        dec = build_maintenance_decision(
            motor_analysis=raw_empty,
            data_quality=dq,
            asset_type=spec.asset_type,
            expected_sensors=spec.sensor_channels,
        )
        raw_empty["maintenance_decision"] = dec
        return {
            "asset_type": spec.asset_type,
            "asset_display_name": spec.display_name,
            "asset_id": resolved_id,
            "overall_status": "Insufficient Data",
            "is_analysis_trusted": False,
            "data_quality": dq,
            "maintenance_decision": dec,
            "raw_analysis": raw_empty,
        }

    if spec.asset_type == "motor":
        ma = analyze_motor_with_quality(
            sub,
            motor_id=resolved_id,
            quality_config=config,
            reference_time=reference_time,
            print_report=False,
        )
        source_tz = config.get("source_timezone") if isinstance(config, dict) else None
        hist = analyze_motor_history(sub, resolved_id, source_timezone=source_tz)
        pers = analyze_motor_persistence(sub, resolved_id, history=hist)
        stats_df = calculate_motor_statistics_from_df(sub)
        dq = ma.get("data_quality") if isinstance(ma.get("data_quality"), dict) else {}
        dec = build_maintenance_decision(
            motor_analysis=ma,
            history=hist,
            persistence=pers,
            data_quality=dq,
            asset_type="motor",
            expected_sensors=spec.sensor_channels,
        )
        raw_motor = dict(ma)
        raw_motor.update(
            {
                "asset_type": spec.asset_type,
                "asset_id": resolved_id,
                "history": hist,
                "persistence": pers,
                "statistics": stats_df.to_dict(orient="records"),
                "maintenance_decision": dec,
            }
        )
        trusted = bool(dq.get("is_analysis_trusted", False)) and bool(
            dec.get("is_analysis_trusted", False)
        )
        return {
            "asset_type": spec.asset_type,
            "asset_display_name": spec.display_name,
            "asset_id": resolved_id,
            "overall_status": raw_motor.get("overall_status", "Insufficient Data"),
            "is_analysis_trusted": trusted,
            "data_quality": dq,
            "maintenance_decision": dec,
            "raw_analysis": raw_motor,
        }

    if spec.asset_type == "pump":
        pa = analyze_single_pump(
            sub,
            pump_id=resolved_id,
            config=config,
            reference_time=reference_time,
        )
        dq = pa.get("data_quality") if isinstance(pa.get("data_quality"), dict) else {}
        dec = pa.get("maintenance_decision") if isinstance(pa.get("maintenance_decision"), dict) else {}
        trusted = bool(dq.get("is_analysis_trusted", False)) and bool(
            dec.get("is_analysis_trusted", False)
        )
        return {
            "asset_type": spec.asset_type,
            "asset_display_name": spec.display_name,
            "asset_id": resolved_id,
            "overall_status": pa.get("overall_status", "Insufficient Data"),
            "is_analysis_trusted": trusted,
            "data_quality": dq,
            "maintenance_decision": dec,
            "raw_analysis": pa,
        }

    raise ValueError(f"No analysis dispatcher registered for asset_type '{spec.asset_type}'.")


def _extract_numeric_quality_score(dq: Mapping[str, Any]) -> float | None:
    val = dq.get("quality_score")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _resolve_entry_decision(
    item: Mapping[str, Any],
    raw: Mapping[str, Any],
    asset_type: str,
    asset_id: str,
    motor_decision_builder: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any] | None:
    cand = item.get("maintenance_decision")
    if isinstance(cand, dict) and cand:
        return cand
    raw_cand = raw.get("maintenance_decision")
    if isinstance(raw_cand, dict) and raw_cand:
        return raw_cand
    if asset_type == "motor" and callable(motor_decision_builder):
        try:
            built = motor_decision_builder(asset_id, raw)
            if isinstance(built, dict) and built:
                return built
        except Exception:
            return None
    return None


_UNKNOWN_DISPLAY_LABELS = frozenset({"Unknown Motor", "Unknown Pump"})


def _normalize_summary_asset_id(val: Any) -> str | None:
    """Normalize an asset_id for summary/queue identity, treating display labels as None."""
    norm = _normalize_id_value(val)
    if norm is None or norm in _UNKNOWN_DISPLAY_LABELS:
        return None
    return norm


def build_factory_intelligence_summary(
    asset_results: Iterable[Mapping[str, Any]] | Mapping[Any, Mapping[str, Any]] | None,
    motor_decision_builder: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate normalized asset results into condition/trust counts and a deterministic queue."""
    if asset_results is None:
        items: list[Mapping[str, Any]] = []
    elif isinstance(asset_results, Mapping):
        items = [v for v in asset_results.values() if isinstance(v, Mapping)]
    else:
        items = [v for v in asset_results if isinstance(v, Mapping)]

    condition_counts = {k: 0 for k in _CONDITION_KEYS}
    urgency_counts = {tier: 0 for tier in _URGENCY_TIERS}
    trusted_count = 0
    untrusted_count = 0
    asset_type_counts: dict[str, int] = {}
    seen_keys: dict[tuple[str, str], int] = {}
    duplicate_identities: list[tuple[str, str]] = []
    assets_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    unidentified_assets: list[Mapping[str, Any]] = []
    queue_entries: list[dict[str, Any]] = []

    for item in items:
        raw = item.get("raw_analysis") if isinstance(item.get("raw_analysis"), Mapping) else item
        raw_type = item.get("asset_type") or raw.get("asset_type") or "unknown"
        asset_type = str(raw_type).strip().lower() or "unknown"
        if "asset_id" in item:
            raw_id = item.get("asset_id")
        else:
            raw_id = (
                raw.get("asset_id")
                or raw.get("pump_id")
                or raw.get("motor_id")
                or raw.get("motor_name")
            )
        asset_id = _normalize_summary_asset_id(raw_id)
        display_label = (
            ("Unknown Pump" if asset_type == "pump" else "Unknown Motor")
            if asset_id is None
            else asset_id
        )

        if asset_id is not None:
            comp_key = (asset_type, asset_id)
            seen_keys[comp_key] = seen_keys.get(comp_key, 0) + 1
            if seen_keys[comp_key] == 2:
                duplicate_identities.append(comp_key)
            assets_by_key[comp_key] = item
        else:
            unidentified_assets.append(item)

        status = str(item.get("overall_status") or raw.get("overall_status") or "Insufficient Data")
        condition_counts[status if status in condition_counts else "Insufficient Data"] += 1
        asset_type_counts[asset_type] = asset_type_counts.get(asset_type, 0) + 1

        dq = (
            item.get("data_quality")
            if isinstance(item.get("data_quality"), Mapping)
            else (raw.get("data_quality") if isinstance(raw.get("data_quality"), Mapping) else {})
        )
        if asset_id is None:
            # Unidentified assets must always remain untrusted and fail closed to Verify Telemetry First
            dec = _resolve_entry_decision(item, raw, asset_type, display_label, motor_decision_builder)
            is_trusted = False
            untrusted_count += 1
            urgency = URGENCY_VERIFY_TELEMETRY
        else:
            dec = _resolve_entry_decision(item, raw, asset_type, asset_id, motor_decision_builder)
            dec_valid, _ = validate_decision_payload(dec, expected_motor_id=asset_id) if dec else (False, "missing")
            dec_trusted = bool(dec.get("is_analysis_trusted", False)) if dec_valid and dec is not None else False
            dq_trusted = bool(dq.get("is_analysis_trusted", False))
            has_recovery = isinstance(dq.get("recovery"), Mapping)
            item_trusted = bool(item.get("is_analysis_trusted", dq_trusted))
            is_trusted = bool(item_trusted and dq_trusted and dec_trusted and has_recovery)

            if is_trusted:
                trusted_count += 1
            else:
                untrusted_count += 1

            if dec_valid and dec is not None and is_trusted:
                urgency = str(dec.get("urgency", URGENCY_VERIFY_TELEMETRY))
                if urgency not in urgency_counts:
                    urgency = URGENCY_VERIFY_TELEMETRY
            else:
                urgency = URGENCY_VERIFY_TELEMETRY

        urgency_level = URGENCY_LEVEL_ORDER[urgency]
        urgency_counts[urgency] += 1
        quality_score = _extract_numeric_quality_score(dq)

        if asset_id is None:
            primary_reason = (
                str(dec.get("primary_reason") or dec.get("reason") or "").strip()
                if isinstance(dec, Mapping)
                else ""
            ) or "Missing asset identity; failing closed to telemetry verification."
            recommended_action = (
                str(dec.get("recommended_action") or dec.get("action") or "").strip()
                if isinstance(dec, Mapping)
                else ""
            ) or "Assign a valid asset_id before trusting telemetry or scheduling maintenance."
        elif dec is not None:
            primary_reason = str(
                dec.get("primary_reason")
                or dec.get("reason")
                or "Telemetry verification required before maintenance escalation."
            )
            recommended_action = str(
                dec.get("recommended_action")
                or dec.get("action")
                or "Verify telemetry quality, timestamps, and recovery status."
            )
        else:
            primary_reason = "Maintenance decision unavailable; failing closed to telemetry verification."
            recommended_action = "Verify sensor telemetry and run deterministic maintenance decision."

        if asset_id is not None and not is_trusted and urgency == URGENCY_VERIFY_TELEMETRY and dec is None:
            primary_reason = "Untrusted or missing telemetry/decision; failing closed to verification."

        queue_entries.append(
            {
                "asset_type": asset_type,
                "asset_id": asset_id,
                "asset_label": display_label,
                "overall_status": status if status in condition_counts else "Insufficient Data",
                "is_analysis_trusted": is_trusted,
                "urgency": urgency,
                "urgency_level": urgency_level,
                "quality_score": quality_score,
                "primary_reason": primary_reason,
                "recommended_action": recommended_action,
            }
        )

    maintenance_queue = sorted(
        queue_entries,
        key=lambda row: (
            row["urgency_level"],
            0 if not row["is_analysis_trusted"] else 1,
            row["quality_score"] if row["quality_score"] is not None else -1.0,
            row["asset_type"],
            "" if row["asset_id"] is None else str(row["asset_id"]),
        ),
    )

    return {
        "registered_asset_types": list_registered_asset_types(),
        "total_assets": len(queue_entries),
        "asset_type_counts": asset_type_counts,
        "condition_counts": condition_counts,
        "trusted_count": trusted_count,
        "untrusted_count": untrusted_count,
        "unidentified_count": len(unidentified_assets),
        "urgency_counts": urgency_counts,
        "duplicate_identities": duplicate_identities,
        "has_duplicate_identities": bool(duplicate_identities),
        "assets_by_key": assets_by_key,
        "unidentified_assets": unidentified_assets,
        "maintenance_queue": maintenance_queue,
    }


def _normalize_bundle_entry(
    asset_type: str,
    raw_id: Any,
    payload: Any,
) -> dict[str, Any]:
    """Normalize one motor_analyses or pump_analyses dict entry for unified summary."""
    raw = dict(payload) if isinstance(payload, Mapping) else {}
    norm_id = _normalize_summary_asset_id(raw_id)
    if norm_id is None:
        norm_id = _normalize_summary_asset_id(
            raw.get("asset_id") or raw.get("pump_id") or raw.get("motor_id") or raw.get("motor_name")
        )
    dq = raw.get("data_quality") if isinstance(raw.get("data_quality"), Mapping) else {}
    dec = raw.get("maintenance_decision") if isinstance(raw.get("maintenance_decision"), Mapping) else None
    display_name = "Electric Motor" if asset_type == "motor" else "Industrial Pump"
    trusted = bool(raw.get("is_analysis_trusted", dq.get("is_analysis_trusted", False))) if norm_id is not None else False
    return {
        "asset_type": asset_type,
        "asset_display_name": display_name,
        "asset_id": norm_id,
        "overall_status": raw.get("overall_status", "Insufficient Data"),
        "is_analysis_trusted": trusted,
        "data_quality": dq,
        "maintenance_decision": dec,
        "raw_analysis": raw,
    }


def build_factory_summary_from_bundles(
    motor_bundle: Mapping[str, Any] | None,
    pump_bundle: Mapping[str, Any] | None,
    motor_decision_builder: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Normalize motor and pump bundles and delegate aggregation to build_factory_intelligence_summary."""
    entries: list[dict[str, Any]] = []

    motor_analyses = (
        motor_bundle.get("motor_analyses", {})
        if isinstance(motor_bundle, Mapping)
        and not motor_bundle.get("error")
        and isinstance(motor_bundle.get("motor_analyses"), Mapping)
        else {}
    )
    for mid, ma in sorted(motor_analyses.items(), key=lambda kv: "" if kv[0] is None else str(kv[0])):
        entries.append(_normalize_bundle_entry("motor", mid, ma))

    pump_analyses = (
        pump_bundle.get("pump_analyses", {})
        if isinstance(pump_bundle, Mapping)
        and not pump_bundle.get("error")
        and isinstance(pump_bundle.get("pump_analyses"), Mapping)
        else {}
    )
    for pid, pa in sorted(pump_analyses.items(), key=lambda kv: "" if kv[0] is None else str(kv[0])):
        entries.append(_normalize_bundle_entry("pump", pid, pa))

    return build_factory_intelligence_summary(
        entries,
        motor_decision_builder=motor_decision_builder,
    )
