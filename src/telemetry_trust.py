"""Stage 4: ChannelSourcePolicy enforcement, 8-dimension trust, deterministic snapshots, and gated analysis.

Preserves all protected motor, pump, asset_registry, and maintenance_decision contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any

import pandas as pd

from src.connectivity.conflict_resolver import (
    AlignmentReport,
    align_asset_records,
    build_scoped_dedup_key,
    record_source_identity_key,
)
from src.connectivity.models import (
    ALIGNMENT_ALGO_VERSION,
    AlignmentConfig,
    AnalysisApprovalToken,
    ChannelSourcePolicy,
    NormalizedTelemetryRecord,
    TelemetryProvenance,
)


def _parse_utc_dt(iso_str: str | None) -> datetime | None:
    if not isinstance(iso_str, str) or not iso_str.strip():
        return None
    text = iso_str.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(timezone.utc)


def _canonical_float(val: float | None) -> str | None:
    if val is None:
        return None
    if not math.isfinite(val):
        return f"nonfinite:{val}"
    return f"{float(val):.12g}"


@dataclass(frozen=True)
class TrustDimensionResult:
    """Single independent trust dimension with state, evidence, explanation, and gate flags."""

    dimension: str
    state: str
    evidence: dict[str, Any]
    explanation: str
    blocks_analysis: bool
    blocks_trusted_diagnosis: bool


@dataclass(frozen=True)
class EightDimensionTrustReport:
    """Eight independent telemetry-trust dimensions (no opaque aggregate score)."""

    asset_type: str
    asset_id: str
    connection_health: TrustDimensionResult
    message_validity: TrustDimensionResult
    source_quality: TrustDimensionResult
    timestamp_integrity: TrustDimensionResult
    unit_verification: TrustDimensionResult
    data_completeness: TrustDimensionResult
    analysis_eligibility: TrustDimensionResult
    maintenance_decision_trust: TrustDimensionResult


@dataclass(frozen=True)
class SourcePolicyEvaluation:
    """Result of enforcing ChannelSourcePolicy without deleting competing evidence."""

    selected_records: tuple[NormalizedTelemetryRecord, ...]
    superseded_records: tuple[NormalizedTelemetryRecord, ...]
    policy_errors: tuple[str, ...]
    sources_per_channel: dict[str, tuple[str, ...]]
    selected_sources_per_channel: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class PreparedAnalysisSnapshot:
    """Deterministic, immutable snapshot ready for explicit user approval."""

    asset_type: str
    asset_id: str
    snapshot_hash: str
    alignment_config: AlignmentConfig
    source_policies: tuple[ChannelSourcePolicy, ...]
    policy_evaluation: SourcePolicyEvaluation
    alignment_report: AlignmentReport
    trust_report: EightDimensionTrustReport
    wide_df: pd.DataFrame
    ready_for_approval: bool
    blocking_reasons: tuple[str, ...]
    window_start_utc: str | None = None
    window_end_utc: str | None = None
    site_id: str = "default"


def _matches_source_key(rec: NormalizedTelemetryRecord, target_key: str, all_channel_recs: list[NormalizedTelemetryRecord]) -> bool:
    full_key = record_source_identity_key(rec)
    if target_key == full_key:
        return True
    if rec.connection_id and target_key == rec.connection_id:
        # Only allow connection_id shorthand if unique among distinct source_identity_keys
        matching_full = {
            record_source_identity_key(r)
            for r in all_channel_recs
            if r.connection_id == target_key
        }
        return len(matching_full) == 1
    return False


def enforce_channel_source_policies(
    records: list[NormalizedTelemetryRecord],
    *,
    asset_type: str,
    channel_policies: dict[str, ChannelSourcePolicy] | list[ChannelSourcePolicy] | tuple[ChannelSourcePolicy, ...] | None = None,
) -> SourcePolicyEvaluation:
    """Select records per channel according to explicit ChannelSourcePolicy without deleting evidence."""
    from src.asset_registry import get_asset_spec

    spec = get_asset_spec(asset_type)
    policy_map: dict[str, ChannelSourcePolicy] = {}
    policy_errors: list[str] = []

    if isinstance(channel_policies, dict):
        for k, v in channel_policies.items():
            if not isinstance(v, ChannelSourcePolicy):
                policy_errors.append(f"Invalid ChannelSourcePolicy for '{k}'.")
                continue
            if v.sensor_name != k:
                policy_errors.append(f"ChannelSourcePolicy sensor_name '{v.sensor_name}' does not match key '{k}'.")
                continue
            policy_map[k] = v
    elif isinstance(channel_policies, (list, tuple)):
        for v in channel_policies:
            if not isinstance(v, ChannelSourcePolicy):
                policy_errors.append("Invalid entry in channel_policies.")
                continue
            if v.sensor_name in policy_map:
                policy_errors.append(f"Duplicate ChannelSourcePolicy for '{v.sensor_name}'.")
                continue
            policy_map[v.sensor_name] = v

    by_channel: dict[str, list[NormalizedTelemetryRecord]] = {ch: [] for ch in spec.sensor_channels}
    for rec in records:
        if rec.sensor_name in by_channel:
            by_channel[rec.sensor_name].append(rec)

    selected: list[NormalizedTelemetryRecord] = []
    superseded: list[NormalizedTelemetryRecord] = []
    sources_per_channel: dict[str, tuple[str, ...]] = {}
    selected_sources_per_channel: dict[str, tuple[str, ...]] = {}

    for ch in spec.sensor_channels:
        ch_recs = by_channel[ch]
        avail_sources = sorted({record_source_identity_key(r) for r in ch_recs})
        sources_per_channel[ch] = tuple(avail_sources)
        if not ch_recs:
            selected_sources_per_channel[ch] = ()
            continue

        pol = policy_map.get(ch)
        if pol is None:
            if len(avail_sources) > 1:
                policy_errors.append(
                    f"Channel '{ch}' has {len(avail_sources)} competing sources and requires an explicit ChannelSourcePolicy."
                )
                superseded.extend(ch_recs)
                selected_sources_per_channel[ch] = ()
            else:
                selected.extend(ch_recs)
                selected_sources_per_channel[ch] = tuple(avail_sources)
            continue

        if pol.pinned_source_key:
            matched_recs = [r for r in ch_recs if _matches_source_key(r, pol.pinned_source_key, ch_recs)]
            if not matched_recs:
                policy_errors.append(
                    f"Channel '{ch}' pinned source '{pol.pinned_source_key}' does not match any available source."
                )
                superseded.extend(ch_recs)
                selected_sources_per_channel[ch] = ()
                continue
            for r in ch_recs:
                if _matches_source_key(r, pol.pinned_source_key, ch_recs):
                    selected.append(r)
                else:
                    superseded.append(r)
            selected_sources_per_channel[ch] = tuple(sorted({record_source_identity_key(r) for r in matched_recs}))
            continue

        if pol.time_ranges:
            # Verify every rule's source_key exists in available sources
            for rule in pol.time_ranges:
                if not any(_matches_source_key(r, rule.source_key, ch_recs) for r in ch_recs):
                    policy_errors.append(
                        f"Channel '{ch}' time-range rule source '{rule.source_key}' does not match any available source."
                    )
            if len(avail_sources) > 1 and any(not rule.approved_by_user for rule in pol.time_ranges):
                policy_errors.append(
                    f"Channel '{ch}' multi-source time-range transition requires approved_by_user=True on all rules."
                )

            ch_selected: list[NormalizedTelemetryRecord] = []
            for r in ch_recs:
                src_dt = _parse_utc_dt(r.source_timestamp_utc)
                if src_dt is None:
                    policy_errors.append(
                        f"Channel '{ch}' has unaligned/naive/missing timestamp incompatible with UTC time-range policy."
                    )
                    superseded.append(r)
                    continue
                matched_rule = None
                for rule in pol.time_ranges:
                    start_dt = _parse_utc_dt(rule.start_utc)
                    end_dt = _parse_utc_dt(rule.end_utc)
                    if start_dt is not None and end_dt is not None and start_dt <= src_dt < end_dt:
                        matched_rule = rule
                        break
                if matched_rule is None:
                    policy_errors.append(
                        f"Channel '{ch}' observation at {r.source_timestamp_utc} falls outside all configured time_ranges (policy gap)."
                    )
                    superseded.append(r)
                    continue
                if _matches_source_key(r, matched_rule.source_key, ch_recs):
                    ch_selected.append(r)
                    selected.append(r)
                else:
                    superseded.append(r)
            selected_sources_per_channel[ch] = tuple(sorted({record_source_identity_key(r) for r in ch_selected}))
            continue

        # Empty policy object (neither pin nor time_ranges)
        if len(avail_sources) > 1:
            policy_errors.append(f"Channel '{ch}' policy has neither pinned_source_key nor time_ranges.")
            superseded.extend(ch_recs)
            selected_sources_per_channel[ch] = ()
        else:
            selected.extend(ch_recs)
            selected_sources_per_channel[ch] = tuple(avail_sources)

    return SourcePolicyEvaluation(
        selected_records=tuple(selected),
        superseded_records=tuple(superseded),
        policy_errors=tuple(policy_errors),
        sources_per_channel=sources_per_channel,
        selected_sources_per_channel=selected_sources_per_channel,
    )


def build_aligned_wide_dataframe(
    alignment_report: AlignmentReport,
    asset_type: str,
    asset_id: str,
) -> pd.DataFrame:
    """Materialize an AlignmentReport into the exact wide DataFrame expected by motor/pump engines."""
    from src.asset_registry import get_asset_spec

    spec = get_asset_spec(asset_type)
    cols = ["timestamp", spec.id_column, *spec.sensor_channels]
    if not alignment_report.preview_rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(list(alignment_report.preview_rows), columns=cols)
    df[spec.id_column] = asset_id
    return df


def compute_snapshot_hash(
    *,
    site_id: str = "default",
    asset_type: str,
    asset_id: str,
    all_records: list[NormalizedTelemetryRecord],
    source_policies: tuple[ChannelSourcePolicy, ...],
    alignment_config: AlignmentConfig,
    alignment_report: AlignmentReport,
    policy_evaluation: SourcePolicyEvaluation,
    window_start_utc: str | None = None,
    window_end_utc: str | None = None,
    source_timezone_overrides: dict[str, str] | None = None,
    value_epsilon: float = 1e-9,
    stale_threshold_sec: float = 300.0,
    max_future_skew_sec: float = 5.0,
) -> str:
    """Compute canonical SHA-256 hash over all records, policies, alignment settings, and trust inputs."""
    rec_digests = sorted(
        [
            [
                list(build_scoped_dedup_key(r)),
                r.source_provenance,
                r.is_simulated,
                r.source_timestamp_utc,
                r.source_timestamp,
                r.timezone_status,
                _canonical_float(r.sensor_value),
                r.source_quality,
                bool(r.unit_verified),
                bool(r.is_valid),
                bool(r.is_stale),
                list(r.validation_issues),
            ]
            for r in all_records
        ],
        key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False),
    )

    policies_serial = [
        {
            "sensor_name": p.sensor_name,
            "pinned_source_key": p.pinned_source_key,
            "time_ranges": [
                {
                    "start_utc": r.start_utc,
                    "end_utc": r.end_utc,
                    "source_key": r.source_key,
                    "approved_by_user": bool(r.approved_by_user),
                }
                for r in p.time_ranges
            ],
        }
        for p in sorted(source_policies, key=lambda x: x.sensor_name)
    ]

    unit_state = sorted(
        [
            [r.sensor_name, bool(r.unit_verified), r.raw_unit, r.expected_unit]
            for r in policy_evaluation.selected_records
        ]
    )

    conflict_state = sorted(
        [
            [c.conflict_id, c.category.value, c.sensor_name, c.aligned_timestamp_utc, bool(c.blocking)]
            for c in alignment_report.conflicts
        ]
    )

    payload = {
        "algo_version": ALIGNMENT_ALGO_VERSION,
        "site_id": str(site_id or "default").strip().lower(),
        "asset_type": asset_type,
        "asset_id": asset_id,
        "window_start_utc": window_start_utc,
        "window_end_utc": window_end_utc,
        "records": rec_digests,
        "source_policies": policies_serial,
        "policy_errors": list(policy_evaluation.policy_errors),
        "unit_state": unit_state,
        "conflicts": conflict_state,
        "alignment_config": {
            "algo_version": alignment_config.algo_version,
            "mode": alignment_config.mode.value,
            "tolerance_sec": _canonical_float(alignment_config.tolerance_sec),
            "multi_candidate_policy": alignment_config.multi_candidate_policy.value,
            "nearest_tie_breaker": alignment_config.nearest_tie_breaker.value,
        },
        "source_timezone_overrides": dict(sorted((source_timezone_overrides or {}).items())),
        "alignment_results": {
            "anchors_utc": list(alignment_report.anchors_utc),
            "unaligned_count": len(alignment_report.unaligned_records),
            "ambiguous_count": len(alignment_report.ambiguous_entries),
            "competing_channels": list(alignment_report.competing_channels),
        },
        "trust_config": {
            "value_epsilon": _canonical_float(value_epsilon),
            "stale_threshold_sec": _canonical_float(stale_threshold_sec),
            "max_future_skew_sec": _canonical_float(max_future_skew_sec),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_eight_trust_dimensions(
    *,
    asset_type: str,
    asset_id: str,
    all_records: list[NormalizedTelemetryRecord],
    policy_evaluation: SourcePolicyEvaluation,
    alignment_report: AlignmentReport,
    wide_df: pd.DataFrame,
    snapshot_hash: str,
    connection_health_snapshots: dict[str, dict[str, Any]] | None = None,
    approval_token: AnalysisApprovalToken | None = None,
    maintenance_decision_trust_override: TrustDimensionResult | None = None,
) -> tuple[EightDimensionTrustReport, bool, tuple[str, ...]]:
    """Evaluate all 8 independent trust dimensions without an opaque aggregate score."""
    from src.asset_registry import get_asset_spec

    spec = get_asset_spec(asset_type)
    selected = list(policy_evaluation.selected_records)

    # 1. connection_health
    conn_snaps = connection_health_snapshots or {}
    if not conn_snaps:
        conn_dim = TrustDimensionResult(
            dimension="connection_health",
            state="BATCH_OR_UNATTACHED",
            evidence={"connections": {}},
            explanation="No live connection health monitors attached; buffered records remain inspectable.",
            blocks_analysis=False,
            blocks_trusted_diagnosis=False,
        )
    else:
        states = {cid: str(snap.get("state", "UNKNOWN")) for cid, snap in conn_snaps.items()}
        degraded = [cid for cid, st_val in states.items() if st_val != "CONNECTED"]
        conn_dim = TrustDimensionResult(
            dimension="connection_health",
            state="DEGRADED" if degraded else "CONNECTED",
            evidence={"connections": states},
            explanation=(
                f"Connection(s) {degraded} not CONNECTED; historical buffered readings preserved."
                if degraded
                else "All attached connections are CONNECTED."
            ),
            blocks_analysis=False,
            blocks_trusted_diagnosis=False,
        )

    # 2. message_validity
    valid_recs = [r for r in selected if r.is_valid]
    invalid_recs = [r for r in selected if not r.is_valid]
    if not selected or not valid_recs:
        msg_state = "FAIL"
        msg_expl = "Zero valid selected records available for analysis."
    elif invalid_recs:
        msg_state = "PARTIAL"
        msg_expl = f"{len(invalid_recs)} of {len(selected)} selected record(s) failed validity checks."
    else:
        msg_state = "PASS"
        msg_expl = f"All {len(selected)} selected record(s) passed message validity."
    msg_dim = TrustDimensionResult(
        dimension="message_validity",
        state=msg_state,
        evidence={"total": len(selected), "valid": len(valid_recs), "invalid": len(invalid_recs)},
        explanation=msg_expl,
        blocks_analysis=(msg_state == "FAIL"),
        blocks_trusted_diagnosis=False,
    )

    # 3. source_quality
    quals = [str(r.source_quality or "Unknown").strip() for r in selected]
    lower_quals = [q.lower() for q in quals]
    if not selected or any(q in ("unknown", "") for q in lower_quals):
        qual_state = "UNKNOWN"
        qual_expl = "Selected records include Unknown source quality or no records."
    elif any(q.startswith("bad") or q in ("error", "invalid", "failed") for q in lower_quals):
        qual_state = "BAD"
        qual_expl = "Selected records contain Bad source quality."
    elif any(q.startswith("uncertain") or q == "questionable" for q in lower_quals):
        qual_state = "UNCERTAIN"
        qual_expl = "Selected records contain Uncertain source quality."
    else:
        qual_state = "GOOD"
        qual_expl = "All selected records report Good source quality."
    qual_dim = TrustDimensionResult(
        dimension="source_quality",
        state=qual_state,
        evidence={"qualities": sorted(set(quals))},
        explanation=qual_expl,
        blocks_analysis=False,
        blocks_trusted_diagnosis=(qual_state != "GOOD"),
    )

    # 4. timestamp_integrity
    unaligned_count = len(alignment_report.unaligned_records)
    ambiguous_count = len(alignment_report.ambiguous_entries)
    stale_conflicts = [c for c in alignment_report.conflicts if c.category.value == "STALE_OR_DELAYED"]
    future_skew_count = sum(1 for c in stale_conflicts if "future_skew=" in c.details)
    if unaligned_count > 0 or ambiguous_count > 0 or future_skew_count > 0:
        ts_state = "FAIL"
        ts_expl = (
            f"Timestamp integrity failed (unaligned={unaligned_count}, "
            f"ambiguous_buckets={ambiguous_count}, future_skew={future_skew_count})."
        )
    elif stale_conflicts:
        ts_state = "WARN"
        ts_expl = f"Stale/delayed/out-of-order observations detected ({len(stale_conflicts)})."
    else:
        ts_state = "PASS"
        ts_expl = "All selected records are UTC-aligned with no ambiguity or skew."
    ts_dim = TrustDimensionResult(
        dimension="timestamp_integrity",
        state=ts_state,
        evidence={
            "unaligned_count": unaligned_count,
            "ambiguous_buckets": ambiguous_count,
            "stale_or_delayed_count": len(stale_conflicts),
            "future_skew_count": future_skew_count,
        },
        explanation=ts_expl,
        blocks_analysis=(ts_state == "FAIL"),
        blocks_trusted_diagnosis=(ts_state != "PASS"),
    )

    # 5. unit_verification
    unit_mismatches = [r for r in selected if any(i.startswith("unit_mismatch") for i in r.validation_issues)]
    unverified = [r for r in selected if not r.unit_verified]
    if unit_mismatches:
        unit_state = "MISMATCH"
        unit_expl = f"Unit mismatch detected on {len(unit_mismatches)} selected record(s)."
    elif not selected or unverified:
        unit_state = "UNVERIFIED"
        unit_expl = "Units are unverified on one or more selected records; explicit confirmation required."
    else:
        unit_state = "VERIFIED"
        unit_expl = "All selected records have verified units matching AssetSpec."
    unit_dim = TrustDimensionResult(
        dimension="unit_verification",
        state=unit_state,
        evidence={"mismatch_count": len(unit_mismatches), "unverified_count": len(unverified)},
        explanation=unit_expl,
        blocks_analysis=(unit_state != "VERIFIED"),
        blocks_trusted_diagnosis=(unit_state != "VERIFIED"),
    )

    # 6. data_completeness
    ch_counts = {
        ch: sum(1 for r in valid_recs if r.sensor_name == ch)
        for ch in spec.sensor_channels
    }
    if sum(ch_counts.values()) == 0 or wide_df.empty:
        comp_state = "EMPTY"
        comp_expl = "No usable sensor observations available."
    elif all(c >= 2 for c in ch_counts.values()):
        comp_state = "COMPLETE"
        comp_expl = "All registered sensor channels have >= 2 valid observations."
    else:
        comp_state = "PARTIAL"
        comp_expl = f"Partial channel coverage: {ch_counts}."
    comp_dim = TrustDimensionResult(
        dimension="data_completeness",
        state=comp_state,
        evidence={"channel_valid_counts": ch_counts, "aligned_rows": int(len(wide_df))},
        explanation=comp_expl,
        blocks_analysis=(comp_state == "EMPTY"),
        blocks_trusted_diagnosis=(comp_state != "COMPLETE"),
    )

    # 7. analysis_eligibility (technical gates + snapshot-bound token)
    blocking_reasons: list[str] = []
    if not asset_id or not str(asset_id).strip():
        blocking_reasons.append("Missing non-empty asset_id.")
    if any(r.source_provenance == TelemetryProvenance.UNKNOWN.value or r.is_simulated is None for r in selected):
        blocking_reasons.append("Unknown provenance blocks analysis eligibility.")
    if policy_evaluation.policy_errors:
        blocking_reasons.extend(policy_evaluation.policy_errors)
    blocking_conflicts = [c for c in alignment_report.conflicts if c.blocking]
    if blocking_conflicts:
        blocking_reasons.append(f"{len(blocking_conflicts)} unresolved blocking conflict(s).")
    for dim in (msg_dim, ts_dim, unit_dim, comp_dim):
        if dim.blocks_analysis:
            blocking_reasons.append(dim.explanation)

    ready_for_approval = len(blocking_reasons) == 0

    token_valid = (
        approval_token is not None
        and approval_token.asset_type == spec.asset_type
        and approval_token.asset_id == asset_id
        and approval_token.snapshot_hash == snapshot_hash
        and approval_token.units_confirmed
        and approval_token.alignment_algo_version == ALIGNMENT_ALGO_VERSION
    )
    elig_reasons = list(blocking_reasons)
    if not token_valid:
        if approval_token is None:
            elig_reasons.append("Explicit snapshot-bound user approval token is missing.")
        else:
            elig_reasons.append("Approval token is stale, mismatched, or invalid for current snapshot.")

    elig_state = "ELIGIBLE" if (ready_for_approval and token_valid) else "BLOCKED"
    elig_dim = TrustDimensionResult(
        dimension="analysis_eligibility",
        state=elig_state,
        evidence={
            "ready_for_approval": ready_for_approval,
            "token_valid": token_valid,
            "snapshot_hash": snapshot_hash,
        },
        explanation=(
            "All technical gates and snapshot-bound approval passed."
            if elig_state == "ELIGIBLE"
            else "; ".join(elig_reasons)
        ),
        blocks_analysis=(elig_state != "ELIGIBLE"),
        blocks_trusted_diagnosis=False,
    )

    # 8. maintenance_decision_trust (never manufactured from the other 7 dimensions)
    maint_dim = maintenance_decision_trust_override or TrustDimensionResult(
        dimension="maintenance_decision_trust",
        state="PENDING",
        evidence={"evaluated": False},
        explanation="Maintenance decision trust is evaluated only by data_quality & maintenance_decision engines.",
        blocks_analysis=False,
        blocks_trusted_diagnosis=True,
    )

    report = EightDimensionTrustReport(
        asset_type=spec.asset_type,
        asset_id=asset_id,
        connection_health=conn_dim,
        message_validity=msg_dim,
        source_quality=qual_dim,
        timestamp_integrity=ts_dim,
        unit_verification=unit_dim,
        data_completeness=comp_dim,
        analysis_eligibility=elig_dim,
        maintenance_decision_trust=maint_dim,
    )
    return report, ready_for_approval, tuple(blocking_reasons)
