"""Deterministic scoped deduplication, conflict classification, and 2H.v1 timestamp alignment.

Implements Phase 2H Stage 3 without silent averaging, interpolation, or implicit source selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
from typing import Any

from src.connectivity.models import (
    AlignmentConfig,
    AlignmentMode,
    AlignmentSelectionEntry,
    ConflictCategory,
    MultiCandidatePolicy,
    NearestTieBreaker,
    NormalizedTelemetryRecord,
    TelemetryConflict,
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


def record_source_identity_key(record: NormalizedTelemetryRecord) -> str:
    """Return a deterministic string key identifying the record's full source identity."""
    return (
        f"{record.source_provenance}|{record.source_protocol}|"
        f"{record.source_endpoint_id}|{record.connection_id or ''}"
    )


def build_scoped_dedup_key(record: NormalizedTelemetryRecord) -> tuple[Any, ...]:
    """Build a source-scoped deduplication key that prevents cross-endpoint/connection collisions."""
    asset_type = str(record.asset_type or "").strip().lower()
    asset_id = str(record.asset_id or "").strip()
    conn_id = record.connection_id or ""
    if isinstance(record.message_id, str) and record.message_id.strip():
        return (
            "msg_id",
            record.source_protocol,
            record.source_endpoint_id,
            conn_id,
            asset_type,
            asset_id,
            record.sensor_name,
            record.message_id.strip(),
        )
    return (
        "payload",
        record.source_protocol,
        record.source_endpoint_id,
        conn_id,
        asset_type,
        asset_id,
        record.sensor_name,
        record.source_timestamp_utc or record.source_timestamp,
        record.sensor_value,
        record.source_quality,
    )


def _conflict_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    return f"{prefix}-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"


def _values_equal(a: float | None, b: float | None, eps: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(float(a) - float(b)) <= eps


def _qualities_equal(a: str, b: str) -> bool:
    return str(a or "").strip().lower() == str(b or "").strip().lower()


@dataclass(frozen=True)
class AlignmentReport:
    """Immutable Stage 3 alignment & conflict inspection report for one asset."""

    asset_type: str
    asset_id: str
    config: AlignmentConfig
    anchors_utc: tuple[str, ...]
    entries: tuple[AlignmentSelectionEntry, ...]
    ambiguous_entries: tuple[AlignmentSelectionEntry, ...]
    superseded_candidates: tuple[NormalizedTelemetryRecord, ...]
    unaligned_records: tuple[NormalizedTelemetryRecord, ...]
    conflicts: tuple[TelemetryConflict, ...]
    competing_channels: tuple[str, ...]
    preview_rows: tuple[dict[str, Any], ...]


def _classify_cross_record_conflicts(
    *,
    asset_type: str,
    asset_id: str,
    sensor_name: str,
    anchor_utc: str,
    candidates: list[NormalizedTelemetryRecord],
    value_epsilon: float,
) -> tuple[list[TelemetryConflict], bool]:
    """Classify VALUE_CONFLICT, QUALITY_DISAGREEMENT, and EQUIVALENT_WITHIN_TOLERANCE."""
    if len(candidates) < 2:
        return [], False

    distinct_sources = {record_source_identity_key(r) for r in candidates}
    conflicts: list[TelemetryConflict] = []
    has_competing_sources = len(distinct_sources) > 1

    # Compare all pairs from distinct sources (or same-timestamp conflicting values)
    vals = [r.sensor_value for r in candidates]
    quals = [r.source_quality for r in candidates]

    any_value_diff = any(
        not _values_equal(vals[i], vals[j], value_epsilon)
        for i in range(len(candidates))
        for j in range(i + 1, len(candidates))
    )
    any_quality_diff = any(
        not _qualities_equal(quals[i], quals[j])
        for i in range(len(candidates))
        for j in range(i + 1, len(candidates))
    )

    if any_value_diff:
        conflicts.append(
            TelemetryConflict(
                conflict_id=_conflict_id("val", asset_type, asset_id, sensor_name, anchor_utc),
                category=ConflictCategory.VALUE_CONFLICT,
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                aligned_timestamp_utc=anchor_utc,
                records=tuple(candidates),
                blocking=True,
                details=(
                    f"Conflicting values for {asset_id}.{sensor_name} at {anchor_utc}: "
                    f"{[(record_source_identity_key(r), r.sensor_value) for r in candidates]}"
                ),
            )
        )
    elif any_quality_diff:
        conflicts.append(
            TelemetryConflict(
                conflict_id=_conflict_id("qual", asset_type, asset_id, sensor_name, anchor_utc),
                category=ConflictCategory.QUALITY_DISAGREEMENT,
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                aligned_timestamp_utc=anchor_utc,
                records=tuple(candidates),
                blocking=True,
                details=(
                    f"Quality disagreement for {asset_id}.{sensor_name} at {anchor_utc}: "
                    f"{[(record_source_identity_key(r), r.source_quality) for r in candidates]}"
                ),
            )
        )
    elif has_competing_sources and all(str(q).strip().lower() == "good" for q in quals):
        conflicts.append(
            TelemetryConflict(
                conflict_id=_conflict_id("eq", asset_type, asset_id, sensor_name, anchor_utc),
                category=ConflictCategory.EQUIVALENT_WITHIN_TOLERANCE,
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                aligned_timestamp_utc=anchor_utc,
                records=tuple(candidates),
                blocking=True,
                details=(
                    f"Equivalent Good observations from {len(distinct_sources)} sources for "
                    f"{asset_id}.{sensor_name} at {anchor_utc}; explicit Stage 4 ChannelSourcePolicy required."
                ),
            )
        )

    return conflicts, has_competing_sources


def _select_bucket_candidate(
    *,
    asset_type: str,
    asset_id: str,
    sensor_name: str,
    anchor_dt: datetime,
    anchor_utc: str,
    candidates: list[tuple[datetime, NormalizedTelemetryRecord]],
    config: AlignmentConfig,
) -> tuple[AlignmentSelectionEntry, list[NormalizedTelemetryRecord]]:
    """Select at most one candidate for a single channel bucket without arrival-order guessing."""
    raw_candidates = tuple(rec for _, rec in candidates)
    if len(candidates) == 1:
        return (
            AlignmentSelectionEntry(
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                bucket_anchor_utc=anchor_utc,
                selected_record=candidates[0][1],
                selection_reason="unique_candidate",
                all_candidates=raw_candidates,
                is_ambiguous=False,
            ),
            [],
        )

    policy = config.multi_candidate_policy
    if policy == MultiCandidatePolicy.BLOCK_ON_AMBIGUITY:
        return (
            AlignmentSelectionEntry(
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                bucket_anchor_utc=anchor_utc,
                selected_record=None,
                selection_reason="blocked:AMBIGUOUS_MULTI_CANDIDATE",
                all_candidates=raw_candidates,
                is_ambiguous=True,
            ),
            [],
        )

    if policy == MultiCandidatePolicy.EXPLICIT_EARLIEST:
        min_dt = min(dt for dt, _ in candidates)
        at_min = [rec for dt, rec in candidates if dt == min_dt]
        if len(at_min) > 1:
            return (
                AlignmentSelectionEntry(
                    asset_type=asset_type,
                    asset_id=asset_id,
                    sensor_name=sensor_name,
                    bucket_anchor_utc=anchor_utc,
                    selected_record=None,
                    selection_reason="blocked:AMBIGUOUS_MULTI_CANDIDATE_TIE",
                    all_candidates=raw_candidates,
                    is_ambiguous=True,
                ),
                [],
            )
        selected = at_min[0]
        superseded = [r for _, r in candidates if r is not selected]
        return (
            AlignmentSelectionEntry(
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                bucket_anchor_utc=anchor_utc,
                selected_record=selected,
                selection_reason="explicit_earliest",
                all_candidates=raw_candidates,
                is_ambiguous=False,
            ),
            superseded,
        )

    if policy == MultiCandidatePolicy.EXPLICIT_LATEST:
        max_dt = max(dt for dt, _ in candidates)
        at_max = [rec for dt, rec in candidates if dt == max_dt]
        if len(at_max) > 1:
            return (
                AlignmentSelectionEntry(
                    asset_type=asset_type,
                    asset_id=asset_id,
                    sensor_name=sensor_name,
                    bucket_anchor_utc=anchor_utc,
                    selected_record=None,
                    selection_reason="blocked:AMBIGUOUS_MULTI_CANDIDATE_TIE",
                    all_candidates=raw_candidates,
                    is_ambiguous=True,
                ),
                [],
            )
        selected = at_max[0]
        superseded = [r for _, r in candidates if r is not selected]
        return (
            AlignmentSelectionEntry(
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                bucket_anchor_utc=anchor_utc,
                selected_record=selected,
                selection_reason="explicit_latest",
                all_candidates=raw_candidates,
                is_ambiguous=False,
            ),
            superseded,
        )

    # MultiCandidatePolicy.EXPLICIT_NEAREST with NearestTieBreaker.BLOCK_ON_TIE
    distances = [((dt - anchor_dt).total_seconds(), rec) for dt, rec in candidates]
    min_dist = min(dist for dist, _ in distances)
    at_min = [rec for dist, rec in distances if abs(dist - min_dist) <= 1e-9]
    if len(at_min) > 1:
        # 2H.v1 left-edge buckets: equal minimum distance implies identical source_timestamp_utc
        return (
            AlignmentSelectionEntry(
                asset_type=asset_type,
                asset_id=asset_id,
                sensor_name=sensor_name,
                bucket_anchor_utc=anchor_utc,
                selected_record=None,
                selection_reason="blocked:AMBIGUOUS_NEAREST_TIE",
                all_candidates=raw_candidates,
                is_ambiguous=True,
            ),
            [],
        )

    selected = at_min[0]
    superseded = [r for _, r in candidates if r is not selected]
    return (
        AlignmentSelectionEntry(
            asset_type=asset_type,
            asset_id=asset_id,
            sensor_name=sensor_name,
            bucket_anchor_utc=anchor_utc,
            selected_record=selected,
            selection_reason=f"nearest_to_anchor(delta={min_dist:.6f}s)",
            all_candidates=raw_candidates,
            is_ambiguous=False,
        ),
        superseded,
    )


def align_asset_records(
    records: list[NormalizedTelemetryRecord],
    *,
    asset_type: str,
    asset_id: str,
    config: AlignmentConfig | None = None,
    value_epsilon: float = 1e-9,
    stale_threshold_sec: float = 300.0,
    max_future_skew_sec: float = 5.0,
) -> AlignmentReport:
    """Align one asset's telemetry using 2H.v1 deterministic UTC bucketing & conflict detection."""
    from src.asset_registry import get_asset_spec

    cfg = config or AlignmentConfig()
    spec = get_asset_spec(asset_type)

    aligned_candidates: list[tuple[datetime, NormalizedTelemetryRecord]] = []
    unaligned_records: list[NormalizedTelemetryRecord] = []
    conflicts: list[TelemetryConflict] = []

    # Track per-source max seen source_timestamp_utc in arrival order for out-of-order detection
    max_src_dt_by_source: dict[str, datetime] = {}

    for rec in records:
        if rec.timezone_status not in ("aware_utc_normalized", "localized_from_user_timezone"):
            unaligned_records.append(rec)
            continue
        src_dt = _parse_utc_dt(rec.source_timestamp_utc)
        if src_dt is None:
            unaligned_records.append(rec)
            continue

        aligned_candidates.append((src_dt, rec))

        # Independent STALE_OR_DELAYED classification (lag, future skew, out-of-order)
        src_key = record_source_identity_key(rec)
        recv_dt = _parse_utc_dt(rec.received_timestamp)
        reasons: list[str] = []
        lag_sec: float | None = None
        if recv_dt is not None:
            lag_sec = (recv_dt - src_dt).total_seconds()
            if rec.is_stale or (math.isfinite(stale_threshold_sec) and lag_sec > stale_threshold_sec):
                reasons.append(f"stale_lag={lag_sec:.2f}s")
            if lag_sec < -abs(max_future_skew_sec):
                reasons.append(f"future_skew={lag_sec:.2f}s")

        prev_max = max_src_dt_by_source.get(src_key)
        if prev_max is not None and src_dt < prev_max:
            reasons.append("out_of_order_arrival")
        if prev_max is None or src_dt > prev_max:
            max_src_dt_by_source[src_key] = src_dt

        if reasons:
            conflicts.append(
                TelemetryConflict(
                    conflict_id=_conflict_id(
                        "stale", asset_type, asset_id, rec.sensor_name, rec.source_timestamp_utc, src_key
                    ),
                    category=ConflictCategory.STALE_OR_DELAYED,
                    asset_type=spec.asset_type,
                    asset_id=asset_id,
                    sensor_name=rec.sensor_name,
                    aligned_timestamp_utc=rec.source_timestamp_utc,
                    records=(rec,),
                    blocking=False,
                    details="; ".join(reasons),
                )
            )

    # Sort strictly by physical source_timestamp_utc (never arrival order)
    aligned_candidates.sort(key=lambda item: (item[0], record_source_identity_key(item[1]), item[1].sensor_name))

    # Build deterministic anchors T_k
    anchors: list[datetime] = []
    if cfg.mode == AlignmentMode.EXACT_UTC:
        seen_dt: set[datetime] = set()
        for dt, _ in aligned_candidates:
            if dt not in seen_dt:
                seen_dt.add(dt)
                anchors.append(dt)
    else:
        tol = cfg.tolerance_sec
        current_anchor: datetime | None = None
        for dt, _ in aligned_candidates:
            if current_anchor is None or (dt - current_anchor).total_seconds() > tol:
                current_anchor = dt
                anchors.append(dt)

    # Map each candidate to its deterministic left-edge bucket index
    bucket_map: dict[tuple[datetime, str], list[tuple[datetime, NormalizedTelemetryRecord]]] = {}
    anchor_idx = 0
    for dt, rec in aligned_candidates:
        while anchor_idx + 1 < len(anchors) and dt >= anchors[anchor_idx + 1]:
            anchor_idx += 1
        anchor_dt = anchors[anchor_idx]
        bucket_map.setdefault((anchor_dt, rec.sensor_name), []).append((dt, rec))

    entries: list[AlignmentSelectionEntry] = []
    ambiguous_entries: list[AlignmentSelectionEntry] = []
    superseded_all: list[NormalizedTelemetryRecord] = []
    competing_channels: set[str] = set()
    preview_rows: list[dict[str, Any]] = []

    # Track channel-level competing sources across the entire window too
    sources_per_channel: dict[str, set[str]] = {}
    for _, rec in aligned_candidates:
        sources_per_channel.setdefault(rec.sensor_name, set()).add(record_source_identity_key(rec))
    for ch, srcs in sources_per_channel.items():
        if len(srcs) > 1:
            competing_channels.add(ch)

    for anchor_dt in anchors:
        anchor_utc = anchor_dt.isoformat()
        row: dict[str, Any] = {"timestamp": anchor_utc, spec.id_column: asset_id}
        for ch in spec.sensor_channels:
            row[ch] = None
            cands = bucket_map.get((anchor_dt, ch), [])
            if not cands:
                continue

            raw_cands = [r for _, r in cands]
            bucket_conflicts, bucket_competing = _classify_cross_record_conflicts(
                asset_type=spec.asset_type,
                asset_id=asset_id,
                sensor_name=ch,
                anchor_utc=anchor_utc,
                candidates=raw_cands,
                value_epsilon=value_epsilon,
            )
            conflicts.extend(bucket_conflicts)
            if bucket_competing:
                competing_channels.add(ch)

            entry, superseded = _select_bucket_candidate(
                asset_type=spec.asset_type,
                asset_id=asset_id,
                sensor_name=ch,
                anchor_dt=anchor_dt,
                anchor_utc=anchor_utc,
                candidates=cands,
                config=cfg,
            )
            entries.append(entry)
            if entry.is_ambiguous:
                ambiguous_entries.append(entry)
            if superseded:
                superseded_all.extend(superseded)
            if entry.selected_record is not None and not bucket_competing:
                row[ch] = entry.selected_record.sensor_value

        preview_rows.append(row)

    return AlignmentReport(
        asset_type=spec.asset_type,
        asset_id=asset_id,
        config=cfg,
        anchors_utc=tuple(a.isoformat() for a in anchors),
        entries=tuple(entries),
        ambiguous_entries=tuple(ambiguous_entries),
        superseded_candidates=tuple(superseded_all),
        unaligned_records=tuple(unaligned_records),
        conflicts=tuple(conflicts),
        competing_channels=tuple(sorted(competing_channels)),
        preview_rows=tuple(preview_rows),
    )
