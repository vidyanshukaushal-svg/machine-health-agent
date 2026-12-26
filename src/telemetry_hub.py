"""Unified Telemetry Hub for bounded multi-source ingestion (Phase 2H Stages 2 & 3).

Stores canonical NormalizedTelemetryRecord instances isolated by (asset_type, asset_id)
with deterministic FIFO eviction, source-scoped deduplication, cross-source conflict
inspection, and 2H.v1 deterministic UTC timestamp alignment.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any, Iterable

from src.connectivity.conflict_resolver import (
    AlignmentReport,
    align_asset_records,
    build_scoped_dedup_key,
    record_source_identity_key,
)
from src.connectivity.models import (
    AlignmentConfig,
    AnalysisApprovalToken,
    ChannelSourcePolicy,
    NormalizedTelemetryRecord,
)
from src.historical_monitoring import analyze_motor_history
from src.maintenance_decision import build_maintenance_decision
from src.motor_analysis import analyze_motor_with_quality
from src.storage.repository import TelemetryRepository
from src.telemetry_trust import (
    PreparedAnalysisSnapshot,
    TrustDimensionResult,
    build_aligned_wide_dataframe,
    compute_snapshot_hash,
    enforce_channel_source_policies,
    evaluate_eight_trust_dimensions,
)


class UnifiedTelemetryHub:
    """In-memory, asset-isolated bounded store for canonical telemetry records."""

    def __init__(
        self,
        max_records_per_asset: int = 2000,
        repository: TelemetryRepository | None = None,
        site_id: str = "default",
    ) -> None:
        if (
            isinstance(max_records_per_asset, bool)
            or not isinstance(max_records_per_asset, int)
            or max_records_per_asset <= 0
        ):
            raise ValueError("max_records_per_asset must be a positive integer.")
        from src.security.models import normalize_site_id

        self.site_id = normalize_site_id(site_id)
        self.max_records_per_asset = max_records_per_asset
        self._repository = repository
        self._buckets: dict[tuple[str, str], deque[NormalizedTelemetryRecord]] = {}
        self._counters: dict[tuple[str, str], dict[str, int]] = {}
        self._seen_dedup_keys: dict[tuple[str, str], deque[tuple[Any, ...]]] = {}
        self._seen_dedup_sets: dict[tuple[str, str], set[tuple[Any, ...]]] = {}
        self._duplicate_evidence: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self._max_dedup_history = max(max_records_per_asset * 4, 2000)

    @staticmethod
    def _asset_key(asset_type: str, asset_id: str) -> tuple[str, str]:
        return (str(asset_type or "").strip().lower(), str(asset_id or "").strip())

    def _ensure_bucket(
        self, key: tuple[str, str]
    ) -> tuple[deque[NormalizedTelemetryRecord], dict[str, int]]:
        if key not in self._buckets:
            self._buckets[key] = deque()
            self._counters[key] = {
                "accepted_count": 0,
                "dropped_count": 0,
                "raw_arrival_count": 0,
                "duplicate_count": 0,
            }
            self._seen_dedup_keys[key] = deque()
            self._seen_dedup_sets[key] = set()
            self._duplicate_evidence[key] = deque(maxlen=self._max_dedup_history)
        return self._buckets[key], self._counters[key]

    def ingest_records(self, records: Iterable[NormalizedTelemetryRecord]) -> int:
        """Ingest canonical NormalizedTelemetryRecord objects with source-scoped deduplication."""
        if records is None:
            return 0
        rec_list = list(records)
        if not rec_list:
            return 0
        for rec in rec_list:
            if not isinstance(rec, NormalizedTelemetryRecord):
                raise TypeError(
                    f"Expected NormalizedTelemetryRecord, got {type(rec).__name__}."
                )
        if self._repository is not None:
            self._repository.save_telemetry_records(rec_list, site_id=self.site_id)
        return self._ingest_in_memory(rec_list)

    def _ingest_in_memory(self, rec_list: list[NormalizedTelemetryRecord]) -> int:
        ingested = 0
        for rec in rec_list:
            key = self._asset_key(rec.asset_type, rec.asset_id)
            bucket, counters = self._ensure_bucket(key)
            counters["raw_arrival_count"] += 1

            dedup_key = build_scoped_dedup_key(rec)
            seen_set = self._seen_dedup_sets[key]
            seen_queue = self._seen_dedup_keys[key]
            if dedup_key in seen_set:
                counters["duplicate_count"] += 1
                self._duplicate_evidence[key].append(
                    {
                        "dedup_key": dedup_key,
                        "source_identity": record_source_identity_key(rec),
                        "message_id": rec.message_id,
                        "sensor_name": rec.sensor_name,
                        "source_timestamp": rec.source_timestamp,
                        "received_timestamp": rec.received_timestamp,
                    }
                )
                continue

            seen_queue.append(dedup_key)
            seen_set.add(dedup_key)
            while len(seen_queue) > self._max_dedup_history:
                evicted = seen_queue.popleft()
                seen_set.discard(evicted)

            if len(bucket) >= self.max_records_per_asset:
                bucket.popleft()
                counters["dropped_count"] += 1
            bucket.append(rec)
            counters["accepted_count"] += 1
            ingested += 1
        return ingested

    def hydrate_from_repository(self, asset_type: str, asset_id: str) -> int:
        """Hydrate bounded in-memory hub for one asset from the configured repository."""
        if self._repository is None:
            return 0
        persisted = self._repository.get_telemetry_records(
            asset_type, asset_id, limit=self.max_records_per_asset, site_id=self.site_id
        )
        return self._ingest_in_memory(persisted)

    def get_records(self, asset_type: str, asset_id: str) -> list[NormalizedTelemetryRecord]:
        """Return retained records for (asset_type, asset_id) in deterministic ingestion order."""
        key = self._asset_key(asset_type, asset_id)
        bucket = self._buckets.get(key)
        return list(bucket) if bucket is not None else []

    def get_all_records(self) -> list[NormalizedTelemetryRecord]:
        """Return all retained records across all assets in deterministic key & ingestion order."""
        out: list[NormalizedTelemetryRecord] = []
        for key in sorted(self._buckets.keys()):
            out.extend(self._buckets[key])
        return out

    def get_asset_ids(self, asset_type: str | None = None) -> list[str]:
        """Return sorted asset IDs, optionally filtered by asset_type."""
        if asset_type is None:
            return sorted({aid for (_, aid) in self._buckets.keys()})
        target_type = str(asset_type).strip().lower()
        return sorted({aid for (atype, aid) in self._buckets.keys() if atype == target_type})

    def get_asset_summary(self, asset_type: str, asset_id: str) -> dict[str, Any]:
        """Return per-asset retention counters and preserved source/provenance metadata."""
        key = self._asset_key(asset_type, asset_id)
        bucket = self._buckets.get(key)
        counters = self._counters.get(key, {"accepted_count": 0, "dropped_count": 0})
        records = list(bucket) if bucket is not None else []
        return {
            "asset_type": key[0],
            "asset_id": key[1],
            "max_records_per_asset": self.max_records_per_asset,
            "accepted_count": counters["accepted_count"],
            "dropped_count": counters["dropped_count"],
            "current_record_count": len(records),
            "protocols": tuple(sorted({r.source_protocol for r in records})),
            "provenances": tuple(sorted({r.source_provenance for r in records})),
            "sensors": tuple(sorted({r.sensor_name for r in records})),
            "endpoints": tuple(sorted({r.source_endpoint_id for r in records})),
        }

    def get_deduplication_summary(self, asset_type: str, asset_id: str) -> dict[str, Any]:
        """Return raw arrival, scoped duplicate counts, and retained duplicate evidence."""
        key = self._asset_key(asset_type, asset_id)
        counters = self._counters.get(
            key,
            {"raw_arrival_count": 0, "accepted_count": 0, "duplicate_count": 0, "dropped_count": 0},
        )
        return {
            "asset_type": key[0],
            "asset_id": key[1],
            "raw_arrival_count": counters["raw_arrival_count"],
            "accepted_count": counters["accepted_count"],
            "duplicate_count": counters["duplicate_count"],
            "dropped_count": counters["dropped_count"],
            "duplicate_evidence": list(self._duplicate_evidence.get(key, ())),
        }

    def build_alignment_report(
        self,
        asset_type: str,
        asset_id: str,
        *,
        config: AlignmentConfig | None = None,
        value_epsilon: float = 1e-9,
        stale_threshold_sec: float = 300.0,
        max_future_skew_sec: float = 5.0,
    ) -> AlignmentReport:
        """Run deterministic 2H.v1 timestamp alignment and conflict inspection for one asset."""
        records = self.get_records(asset_type, asset_id)
        return align_asset_records(
            records,
            asset_type=asset_type,
            asset_id=asset_id,
            config=config,
            value_epsilon=value_epsilon,
            stale_threshold_sec=stale_threshold_sec,
            max_future_skew_sec=max_future_skew_sec,
        )

    def prepare_analysis_snapshot(
        self,
        asset_type: str,
        asset_id: str,
        *,
        channel_policies: dict[str, ChannelSourcePolicy] | list[ChannelSourcePolicy] | tuple[ChannelSourcePolicy, ...] | None = None,
        alignment_config: AlignmentConfig | None = None,
        connection_health_snapshots: dict[str, dict[str, Any]] | None = None,
        window_start_utc: str | None = None,
        window_end_utc: str | None = None,
        source_timezone_overrides: dict[str, str] | None = None,
        approval_token: AnalysisApprovalToken | None = None,
        value_epsilon: float = 1e-9,
        stale_threshold_sec: float = 300.0,
        max_future_skew_sec: float = 5.0,
    ) -> PreparedAnalysisSnapshot:
        """Evaluate source policies, 2H.v1 alignment, 8-dimension trust, and deterministic snapshot hash."""
        cfg = alignment_config or AlignmentConfig()
        all_records = self.get_records(asset_type, asset_id)

        policy_eval = enforce_channel_source_policies(
            all_records,
            asset_type=asset_type,
            channel_policies=channel_policies,
        )

        # Align the policy-selected records; also inspect all_records for conflict/completeness awareness
        selected_alignment = align_asset_records(
            list(policy_eval.selected_records),
            asset_type=asset_type,
            asset_id=asset_id,
            config=cfg,
            value_epsilon=value_epsilon,
            stale_threshold_sec=stale_threshold_sec,
            max_future_skew_sec=max_future_skew_sec,
        )

        policies_tuple = (
            tuple(channel_policies.values())
            if isinstance(channel_policies, dict)
            else tuple(channel_policies or ())
        )
        wide_df = build_aligned_wide_dataframe(selected_alignment, asset_type, asset_id)

        snap_hash = compute_snapshot_hash(
            site_id=self.site_id,
            asset_type=str(asset_type).strip().lower(),
            asset_id=str(asset_id).strip(),
            all_records=all_records,
            source_policies=policies_tuple,
            alignment_config=cfg,
            alignment_report=selected_alignment,
            policy_evaluation=policy_eval,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            source_timezone_overrides=source_timezone_overrides,
            value_epsilon=value_epsilon,
            stale_threshold_sec=stale_threshold_sec,
            max_future_skew_sec=max_future_skew_sec,
        )

        trust_report, ready_for_approval, blocking_reasons = evaluate_eight_trust_dimensions(
            asset_type=asset_type,
            asset_id=asset_id,
            all_records=all_records,
            policy_evaluation=policy_eval,
            alignment_report=selected_alignment,
            wide_df=wide_df,
            snapshot_hash=snap_hash,
            connection_health_snapshots=connection_health_snapshots,
            approval_token=approval_token,
        )

        return PreparedAnalysisSnapshot(
            asset_type=trust_report.asset_type,
            asset_id=trust_report.asset_id,
            snapshot_hash=snap_hash,
            alignment_config=cfg,
            source_policies=policies_tuple,
            policy_evaluation=policy_eval,
            alignment_report=selected_alignment,
            trust_report=trust_report,
            wide_df=wide_df,
            ready_for_approval=ready_for_approval,
            blocking_reasons=blocking_reasons,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            site_id=self.site_id,
        )

    @staticmethod
    def approve_snapshot(
        prepared_snapshot: PreparedAnalysisSnapshot,
        *,
        approved_by_user: bool = False,
        approved_at: datetime | None = None,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> AnalysisApprovalToken:
        """Create an immutable snapshot-bound AnalysisApprovalToken after live RBAC authorization."""
        if not isinstance(prepared_snapshot, PreparedAnalysisSnapshot):
            raise TypeError("prepared_snapshot must be a PreparedAnalysisSnapshot instance.")

        from src.security.audit_log import AuditLogService
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None:
            raise AuthenticationError(
                "Authentication required: auth_service must be provided for approve_snapshot."
            )
        if not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError(
                "Authentication required: session_secret must be provided for approve_snapshot."
            )

        ctx, norm_site = authorize_site_access(
            auth_service,
            session_secret,
            prepared_snapshot.site_id,
            Permission.APPROVE_SNAPSHOT,
            audit_service=AuditLogService(auth_service._repo),
            resource_type="analysis_snapshot",
            resource_id=prepared_snapshot.snapshot_hash,
        )

        if not prepared_snapshot.ready_for_approval:
            raise ValueError(
                "Snapshot is not eligible for approval: "
                + "; ".join(prepared_snapshot.blocking_reasons)
            )
        ts = approved_at or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return AnalysisApprovalToken(
            asset_type=prepared_snapshot.asset_type,
            asset_id=prepared_snapshot.asset_id,
            snapshot_hash=prepared_snapshot.snapshot_hash,
            approved_at_utc=ts.astimezone(timezone.utc).isoformat(),
            alignment_algo_version=prepared_snapshot.alignment_config.algo_version,
            units_confirmed=True,
            approved_by_user_id=ctx.user_id,
            approved_by_username=ctx.username,
            approved_role=ctx.role.value,
            site_id=norm_site,
        )

    def run_approved_analysis(
        self,
        asset_type: str,
        asset_id: str,
        *,
        approval_token: AnalysisApprovalToken | None,
        channel_policies: dict[str, ChannelSourcePolicy] | list[ChannelSourcePolicy] | tuple[ChannelSourcePolicy, ...] | None = None,
        alignment_config: AlignmentConfig | None = None,
        connection_health_snapshots: dict[str, dict[str, Any]] | None = None,
        window_start_utc: str | None = None,
        window_end_utc: str | None = None,
        source_timezone_overrides: dict[str, str] | None = None,
        value_epsilon: float = 1e-9,
        stale_threshold_sec: float = 300.0,
        max_future_skew_sec: float = 5.0,
        reference_time: Any = None,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> dict[str, Any]:
        """Validate live session/RBAC + live snapshot + token immediately before execution."""
        from src.security.audit_log import AuditLogService
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None:
            raise AuthenticationError(
                "Authentication required: auth_service must be provided for run_approved_analysis."
            )
        if not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError(
                "Authentication required: session_secret must be provided for run_approved_analysis."
            )

        exec_ctx, _ = authorize_site_access(
            auth_service,
            session_secret,
            self.site_id,
            Permission.RUN_APPROVED_ANALYSIS,
            audit_service=AuditLogService(auth_service._repo),
            resource_type="analysis_execution",
            resource_id=f"{asset_type}:{asset_id}",
        )
        if approval_token is not None and approval_token.site_id != self.site_id:
            raise ValueError(
                f"Approval token site_id '{approval_token.site_id}' does not match hub site_id '{self.site_id}'."
            )
        exec_uid = exec_ctx.user_id
        exec_uname = exec_ctx.username
        exec_role = exec_ctx.role.value
        prepared = self.prepare_analysis_snapshot(
            asset_type,
            asset_id,
            channel_policies=channel_policies,
            alignment_config=alignment_config,
            connection_health_snapshots=connection_health_snapshots,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            source_timezone_overrides=source_timezone_overrides,
            approval_token=approval_token,
            value_epsilon=value_epsilon,
            stale_threshold_sec=stale_threshold_sec,
            max_future_skew_sec=max_future_skew_sec,
        )
        if prepared.trust_report.analysis_eligibility.state != "ELIGIBLE":
            raise ValueError(
                "Analysis blocked: " + prepared.trust_report.analysis_eligibility.explanation
            )

        wide_df = prepared.wide_df.copy(deep=True)
        selected_recs = list(prepared.policy_evaluation.selected_records)
        provenances = tuple(sorted({r.source_provenance for r in selected_recs}))
        sources_used = tuple(sorted({record_source_identity_key(r) for r in selected_recs}))

        if prepared.asset_type == "motor":
            ma = analyze_motor_with_quality(wide_df, motor_id=prepared.asset_id, reference_time=reference_time)
            hist = analyze_motor_history(wide_df, prepared.asset_id)
            dec = build_maintenance_decision(
                motor_analysis=ma,
                history=hist,
                data_quality=ma.get("data_quality"),
                asset_type="motor",
            )
            ma["maintenance_decision"] = dec
            dq = ma.get("data_quality") if isinstance(ma.get("data_quality"), dict) else {}
            is_maint_trusted = bool(dq.get("is_analysis_trusted", False)) and bool(
                dec.get("is_analysis_trusted", False)
            )
            maint_dim = TrustDimensionResult(
                dimension="maintenance_decision_trust",
                state="TRUSTED" if is_maint_trusted else "UNTRUSTED",
                evidence={
                    "quality_score": dq.get("quality_score"),
                    "quality_category": dq.get("quality_category"),
                    "urgency": dec.get("urgency"),
                },
                explanation=(
                    "Motor data-quality and recovery validation passed."
                    if is_maint_trusted
                    else f"Motor data-quality/recovery validation failed; urgency='{dec.get('urgency')}'."
                ),
                blocks_analysis=False,
                blocks_trusted_diagnosis=not is_maint_trusted,
            )
            trust_report, _, _ = evaluate_eight_trust_dimensions(
                asset_type=prepared.asset_type,
                asset_id=prepared.asset_id,
                all_records=self.get_records(asset_type, asset_id),
                policy_evaluation=prepared.policy_evaluation,
                alignment_report=prepared.alignment_report,
                wide_df=wide_df,
                snapshot_hash=prepared.snapshot_hash,
                connection_health_snapshots=connection_health_snapshots,
                approval_token=approval_token,
                maintenance_decision_trust_override=maint_dim,
            )
            return {
                "site_id": self.site_id,
                "asset_type": "motor",
                "asset_id": prepared.asset_id,
                "snapshot_hash": prepared.snapshot_hash,
                "approval_token": approval_token,
                "wide_df": wide_df,
                "alignment_report": prepared.alignment_report,
                "trust_report": trust_report,
                "provenances": provenances,
                "sources_used": sources_used,
                "motor_analysis": ma,
                "history": hist,
                "maintenance_decision": dec,
                "executed_by_user_id": exec_uid,
                "executed_by_username": exec_uname,
                "executed_role": exec_role,
                "approved_by_user_id": approval_token.approved_by_user_id if approval_token else None,
                "approved_by_username": approval_token.approved_by_username if approval_token else None,
                "approved_role": approval_token.approved_role if approval_token else None,
            }

        # Pump integration using existing pump_analysis + pump_statistics
        from src.pump_analysis import analyze_pump_fleet
        from src.pump_statistics import (
            calculate_pump_statistics_from_df,
            calculate_pump_statistics_table_from_df,
        )

        pump_analyses = analyze_pump_fleet(wide_df, reference_time=reference_time)
        pa = pump_analyses.get(prepared.asset_id, {})
        pump_stats = calculate_pump_statistics_from_df(wide_df)
        stats_table = calculate_pump_statistics_table_from_df(wide_df)
        dq = pa.get("data_quality") if isinstance(pa.get("data_quality"), dict) else {}
        dec = pa.get("maintenance_decision") if isinstance(pa.get("maintenance_decision"), dict) else {}
        is_maint_trusted = bool(dq.get("is_analysis_trusted", False)) and bool(
            dec.get("is_analysis_trusted", False)
        )
        maint_dim = TrustDimensionResult(
            dimension="maintenance_decision_trust",
            state="TRUSTED" if is_maint_trusted else "UNTRUSTED",
            evidence={
                "quality_score": dq.get("quality_score"),
                "quality_category": dq.get("quality_category"),
                "urgency": dec.get("urgency"),
            },
            explanation=(
                "Pump data-quality and recovery validation passed."
                if is_maint_trusted
                else f"Pump data-quality/recovery validation failed; urgency='{dec.get('urgency')}'."
            ),
            blocks_analysis=False,
            blocks_trusted_diagnosis=not is_maint_trusted,
        )
        trust_report, _, _ = evaluate_eight_trust_dimensions(
            asset_type=prepared.asset_type,
            asset_id=prepared.asset_id,
            all_records=self.get_records(asset_type, asset_id),
            policy_evaluation=prepared.policy_evaluation,
            alignment_report=prepared.alignment_report,
            wide_df=wide_df,
            snapshot_hash=prepared.snapshot_hash,
            connection_health_snapshots=connection_health_snapshots,
            approval_token=approval_token,
            maintenance_decision_trust_override=maint_dim,
        )
        return {
            "site_id": self.site_id,
            "asset_type": "pump",
            "asset_id": prepared.asset_id,
            "snapshot_hash": prepared.snapshot_hash,
            "approval_token": approval_token,
            "wide_df": wide_df,
            "alignment_report": prepared.alignment_report,
            "trust_report": trust_report,
            "provenances": provenances,
            "sources_used": sources_used,
            "pump_analysis": pa,
            "pump_statistics": pump_stats,
            "stats_table": stats_table,
            "executed_by_user_id": exec_uid,
            "executed_by_username": exec_uname,
            "executed_role": exec_role,
            "approved_by_user_id": approval_token.approved_by_user_id if approval_token else None,
            "approved_by_username": approval_token.approved_by_username if approval_token else None,
            "approved_role": approval_token.approved_role if approval_token else None,
        }

    def clear(self) -> None:
        """Remove all stored records, deduplication state, and counters."""
        self._buckets.clear()
        self._counters.clear()
        self._seen_dedup_keys.clear()
        self._seen_dedup_sets.clear()
        self._duplicate_evidence.clear()
