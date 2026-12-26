"""Immutable connectivity and normalized telemetry data models (Phase 2F & Phase 2H Stage 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any


ALIGNMENT_ALGO_VERSION = "2H.v1"


class ConnectionProtocol(str, Enum):
    """Supported read-only industrial telemetry protocols."""

    MQTT = "mqtt"
    OPCUA = "opcua"


class ConnectionState(str, Enum):
    """Deterministic connection lifecycle states."""

    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    CONNECTED = "CONNECTED"
    DEGRADED = "DEGRADED"
    RECONNECTING = "RECONNECTING"
    ERROR = "ERROR"


class TelemetryProvenance(str, Enum):
    """Explicit origin classification for telemetry records (never inferred from protocol)."""

    SIMULATED_CSV = "simulated_csv"
    USER_CSV = "user_csv"
    SIMULATED_MQTT = "simulated_mqtt"
    EXTERNAL_MQTT = "external_mqtt"
    SIMULATED_OPCUA = "simulated_opcua"
    EXTERNAL_OPCUA = "external_opcua"
    UNKNOWN = "unknown"


_SIMULATED_PROVENANCES = frozenset(
    {
        TelemetryProvenance.SIMULATED_CSV,
        TelemetryProvenance.SIMULATED_MQTT,
        TelemetryProvenance.SIMULATED_OPCUA,
    }
)
_NON_SIMULATED_PROVENANCES = frozenset(
    {
        TelemetryProvenance.USER_CSV,
        TelemetryProvenance.EXTERNAL_MQTT,
        TelemetryProvenance.EXTERNAL_OPCUA,
    }
)


def classify_provenance_simulation(
    provenance: TelemetryProvenance | str,
) -> tuple[TelemetryProvenance, bool | None]:
    """Validate provenance and return (TelemetryProvenance, tri_state_is_simulated).

    Tri-state simulation semantics:
    - True: known simulated source
    - False: known user-provided or external source
    - None: unknown provenance (never silently classified as simulated or external)
    """
    if isinstance(provenance, TelemetryProvenance):
        prov = provenance
    elif isinstance(provenance, str):
        try:
            prov = TelemetryProvenance(provenance.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid telemetry provenance: '{provenance}'.") from exc
    else:
        raise ValueError(f"Invalid telemetry provenance type: {type(provenance).__name__}.")

    if prov in _SIMULATED_PROVENANCES:
        return prov, True
    if prov in _NON_SIMULATED_PROVENANCES:
        return prov, False
    return TelemetryProvenance.UNKNOWN, None


class ConflictCategory(str, Enum):
    """Deterministic cross-source / duplicate telemetry conflict classifications."""

    EXACT_DUPLICATE = "EXACT_DUPLICATE"
    VALUE_CONFLICT = "VALUE_CONFLICT"
    QUALITY_DISAGREEMENT = "QUALITY_DISAGREEMENT"
    EQUIVALENT_WITHIN_TOLERANCE = "EQUIVALENT_WITHIN_TOLERANCE"
    STALE_OR_DELAYED = "STALE_OR_DELAYED"


class AlignmentMode(str, Enum):
    """Supported timestamp alignment modes for multi-protocol composition."""

    EXACT_UTC = "exact_utc"
    WINDOWED_UTC = "windowed_utc"


class MultiCandidatePolicy(str, Enum):
    """Deterministic policy when multiple observations fall in one channel's alignment bucket."""

    BLOCK_ON_AMBIGUITY = "block_on_ambiguity"
    EXPLICIT_NEAREST = "explicit_nearest"
    EXPLICIT_LATEST = "explicit_latest"
    EXPLICIT_EARLIEST = "explicit_earliest"


class NearestTieBreaker(str, Enum):
    """Tie-breaker policy for EXPLICIT_NEAREST under 2H.v1 left-edge buckets (BLOCK_ON_TIE only)."""

    BLOCK_ON_TIE = "block_on_tie"


@dataclass(frozen=True)
class AssetSensorMapping:
    """Maps a protocol-specific topic or OPC UA node ID to a registered asset sensor."""

    source_key: str
    asset_type: str
    asset_id: str
    sensor_name: str
    expected_unit: str
    unit_verified: bool = False


@dataclass(frozen=True)
class ConnectionStatusSnapshot:
    """Immutable snapshot of a telemetry connection's current status."""

    connection_id: str
    protocol: str
    endpoint_id: str
    state: ConnectionState
    last_successful_communication: str | None
    last_error: str | None
    reconnection_count: int
    asset_mappings: tuple[AssetSensorMapping, ...] = ()


@dataclass(frozen=True)
class SourceIdentity:
    """Full source identity preserved across normalization, alignment, and conflicts."""

    source_provenance: str
    source_protocol: str
    source_endpoint_id: str
    connection_id: str | None = None

    def __post_init__(self) -> None:
        prov, _ = classify_provenance_simulation(self.source_provenance)
        object.__setattr__(self, "source_provenance", prov.value)


@dataclass(frozen=True)
class NormalizedTelemetryRecord:
    """Canonical protocol-agnostic telemetry observation preserving provenance & quality."""

    asset_type: str
    asset_id: str
    sensor_name: str
    sensor_value: float | None
    expected_unit: str
    source_timestamp: str | None
    received_timestamp: str
    source_protocol: str
    source_endpoint_id: str
    source_quality: str
    message_id: str | None = None
    is_valid: bool = False
    is_stale: bool = False
    is_trusted: bool = False
    validation_issues: tuple[str, ...] = field(default_factory=tuple)
    raw_unit: str | None = None
    metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)
    source_provenance: str = TelemetryProvenance.UNKNOWN.value
    is_simulated: bool | None = None
    unit_verified: bool = False
    source_timestamp_utc: str | None = None
    timezone_status: str = "unknown"
    connection_id: str | None = None

    def __post_init__(self) -> None:
        prov, expected_sim = classify_provenance_simulation(self.source_provenance)
        object.__setattr__(self, "source_provenance", prov.value)
        if self.is_simulated is not None and not isinstance(self.is_simulated, bool):
            raise ValueError("is_simulated must be True, False, or None.")
        if expected_sim is None:
            if self.is_simulated is not None:
                raise ValueError(
                    "Unknown provenance must have is_simulated=None; cannot classify as simulated or external."
                )
        elif self.is_simulated is None:
            object.__setattr__(self, "is_simulated", expected_sim)
        elif self.is_simulated != expected_sim:
            raise ValueError(
                f"is_simulated={self.is_simulated} contradicts provenance '{prov.value}'."
            )


def _parse_utc_aware_iso(raw_ts: str, label: str) -> datetime:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise ValueError(f"{label} must be a non-empty ISO-8601 UTC timestamp string.")
    text = raw_ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{label} is not a valid ISO-8601 timestamp: '{raw_ts}'.") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware (UTC): '{raw_ts}'.")
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class TimeRangeSourceRule:
    """Explicit time-bounded source selection rule [start_utc, end_utc) for a sensor channel."""

    start_utc: str
    end_utc: str
    source_key: str
    approved_by_user: bool = False

    def __post_init__(self) -> None:
        start_dt = _parse_utc_aware_iso(self.start_utc, "start_utc")
        end_dt = _parse_utc_aware_iso(self.end_utc, "end_utc")
        if start_dt >= end_dt:
            raise ValueError("TimeRangeSourceRule requires start_utc strictly before end_utc.")
        if not isinstance(self.source_key, str) or not self.source_key.strip():
            raise ValueError("TimeRangeSourceRule.source_key must be a non-empty string.")
        object.__setattr__(self, "start_utc", start_dt.isoformat())
        object.__setattr__(self, "end_utc", end_dt.isoformat())


@dataclass(frozen=True)
class ChannelSourcePolicy:
    """Explicit per-channel source pin or non-overlapping time-range transition rules."""

    sensor_name: str
    pinned_source_key: str | None = None
    time_ranges: tuple[TimeRangeSourceRule, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_name, str) or not self.sensor_name.strip():
            raise ValueError("ChannelSourcePolicy.sensor_name must be a non-empty string.")
        has_pin = isinstance(self.pinned_source_key, str) and bool(self.pinned_source_key.strip())
        has_ranges = bool(self.time_ranges)
        if has_pin and has_ranges:
            raise ValueError(
                f"ChannelSourcePolicy for '{self.sensor_name}' cannot set both "
                "pinned_source_key and time_ranges."
            )
        if has_ranges:
            parsed = sorted(
                (
                    (
                        _parse_utc_aware_iso(r.start_utc, "start_utc"),
                        _parse_utc_aware_iso(r.end_utc, "end_utc"),
                        r,
                    )
                    for r in self.time_ranges
                ),
                key=lambda item: (item[0], item[1]),
            )
            for idx in range(len(parsed) - 1):
                if parsed[idx][1] > parsed[idx + 1][0]:
                    raise ValueError(
                        f"ChannelSourcePolicy for '{self.sensor_name}' has overlapping time_ranges."
                    )
            object.__setattr__(self, "time_ranges", tuple(item[2] for item in parsed))


@dataclass(frozen=True)
class AlignmentConfig:
    """Immutable timestamp alignment configuration bound to approval snapshot hashes."""

    mode: AlignmentMode = AlignmentMode.EXACT_UTC
    tolerance_sec: float = 0.0
    multi_candidate_policy: MultiCandidatePolicy = MultiCandidatePolicy.BLOCK_ON_AMBIGUITY
    nearest_tie_breaker: NearestTieBreaker = NearestTieBreaker.BLOCK_ON_TIE
    algo_version: str = ALIGNMENT_ALGO_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.tolerance_sec, bool) or not isinstance(self.tolerance_sec, (int, float)):
            raise ValueError("tolerance_sec must be a finite non-negative number.")
        tol = float(self.tolerance_sec)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance_sec must be >= 0.0 and finite.")
        object.__setattr__(self, "tolerance_sec", tol)
        if self.mode == AlignmentMode.EXACT_UTC and tol != 0.0:
            raise ValueError("EXACT_UTC alignment mode requires tolerance_sec == 0.0.")
        if self.algo_version != ALIGNMENT_ALGO_VERSION:
            raise ValueError(f"Unsupported alignment algo_version '{self.algo_version}'.")


@dataclass(frozen=True)
class TelemetryConflict:
    """Immutable record of a cross-source conflict or quality disagreement preserving all evidence."""

    conflict_id: str
    category: ConflictCategory
    asset_type: str
    asset_id: str
    sensor_name: str
    aligned_timestamp_utc: str | None
    records: tuple[NormalizedTelemetryRecord, ...]
    blocking: bool = True
    details: str = ""


@dataclass(frozen=True)
class AlignmentSelectionEntry:
    """Audit entry for a single channel's bucket alignment decision."""

    asset_type: str
    asset_id: str
    sensor_name: str
    bucket_anchor_utc: str
    selected_record: NormalizedTelemetryRecord | None
    selection_reason: str
    all_candidates: tuple[NormalizedTelemetryRecord, ...] = ()
    is_ambiguous: bool = False


@dataclass(frozen=True)
class AnalysisApprovalToken:
    """Immutable approval token bound to a specific telemetry snapshot & alignment/source config."""

    asset_type: str
    asset_id: str
    snapshot_hash: str
    approved_at_utc: str
    alignment_algo_version: str = ALIGNMENT_ALGO_VERSION
    units_confirmed: bool = False
    approved_by_user_id: str | None = None
    approved_by_username: str | None = None
    approved_role: str | None = None
    approval_token_id: int | None = None
    site_id: str = "default"

    @property
    def attribution_label(self) -> str:
        if self.approved_by_username:
            return self.approved_by_username
        if self.approved_by_user_id:
            return self.approved_by_user_id
        return "legacy_unattributed"


@dataclass(frozen=True)
class AssetTelemetrySummary:
    """Eight-dimension independent trust & readiness summary (no opaque aggregate score)."""

    asset_type: str
    asset_id: str
    connection_health: tuple[tuple[str, str], ...] = ()
    message_validity: str = "FAIL"
    source_quality: str = "UNKNOWN"
    timestamp_integrity: str = "FAIL"
    unit_verification: str = "UNVERIFIED"
    data_completeness: str = "EMPTY"
    analysis_eligibility: str = "BLOCKED"
    maintenance_decision_trust: str = "UNTRUSTED"
    blocking_reasons: tuple[str, ...] = ()
    snapshot_hash: str | None = None
