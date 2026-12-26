"""Historical Query Service using repository abstractions (zero direct SQL) — Phase 3B.1."""

from __future__ import annotations

from typing import Any

from src.connectivity.models import NormalizedTelemetryRecord
from src.storage.repository import (
    StorageIntegrityError,
    TelemetryPageResult,
    TelemetryRepository,
    TelemetryWindowQuery,
)
from src.telemetry_hub import UnifiedTelemetryHub


class HistoricalQueryService:
    """Safely queries bounded historical telemetry and hydrates UnifiedTelemetryHub."""

    def __init__(self, repository: TelemetryRepository) -> None:
        if not isinstance(repository, TelemetryRepository):
            raise TypeError("repository must be a TelemetryRepository instance.")
        self._repo = repository

    def query_history(
        self,
        query: TelemetryWindowQuery,
        *,
        require_healthy: bool = True,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> TelemetryPageResult:
        """Query bounded historical records; fails closed if auth, site access, or storage health fails."""
        from src.security.audit_log import AuditLogService
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError(
                "Authentication required: auth_service and session_secret must be provided for query_history."
            )
        authorize_site_access(
            auth_service,
            session_secret,
            query.site_id,
            Permission.VIEW_HISTORIAN,
            audit_service=AuditLogService(auth_service._repo),
            resource_type="telemetry_historian",
            resource_id=f"{query.asset_type}:{query.asset_id}",
        )
        return self.query_history_internal_trusted(query, require_healthy=require_healthy)

    def query_history_internal_trusted(
        self,
        query: TelemetryWindowQuery,
        *,
        require_healthy: bool = True,
    ) -> TelemetryPageResult:
        """Trusted internal/test historical query path (caller is responsible for authorization)."""
        if require_healthy:
            health = self._repo.check_storage_health()
            if not health.healthy:
                raise StorageIntegrityError(
                    f"Historian storage is unhealthy ({health.error_detail or health.integrity_check_result}); "
                    "historical query refused."
                )
        return self._repo.query_telemetry_window(query)

    def load_window_into_hub(
        self,
        hub: UnifiedTelemetryHub,
        query: TelemetryWindowQuery,
        *,
        auth_service: Any = None,
        session_secret: str | None = None,
    ) -> dict[str, Any]:
        """Hydrate bounded historical window into UnifiedTelemetryHub after live site authorization."""
        from src.security.audit_log import AuditLogService
        from src.security.models import AuthenticationError
        from src.security.rbac import Permission, authorize_site_access

        if not isinstance(hub, UnifiedTelemetryHub):
            raise TypeError("hub must be a UnifiedTelemetryHub instance.")
        if query.site_id != hub.site_id:
            raise ValueError(
                f"Query site_id '{query.site_id}' does not match hub site_id '{hub.site_id}'."
            )
        if auth_service is None or not isinstance(session_secret, str) or not session_secret.strip():
            raise AuthenticationError(
                "Authentication required: auth_service and session_secret must be provided for load_window_into_hub."
            )
        authorize_site_access(
            auth_service,
            session_secret,
            query.site_id,
            Permission.VIEW_HISTORIAN,
            audit_service=AuditLogService(auth_service._repo),
            resource_type="telemetry_historian",
            resource_id=f"{query.asset_type}:{query.asset_id}",
        )
        return self.load_window_into_hub_internal_trusted(hub, query)

    def load_window_into_hub_internal_trusted(
        self,
        hub: UnifiedTelemetryHub,
        query: TelemetryWindowQuery,
    ) -> dict[str, Any]:
        """Trusted internal/test hub hydration path (caller is responsible for authorization)."""
        if not isinstance(hub, UnifiedTelemetryHub):
            raise TypeError("hub must be a UnifiedTelemetryHub instance.")
        if query.site_id != hub.site_id:
            raise ValueError(
                f"Query site_id '{query.site_id}' does not match hub site_id '{hub.site_id}'."
            )
        health = self._repo.check_storage_health()
        if not health.healthy:
            raise StorageIntegrityError(
                f"Historian storage is unhealthy ({health.error_detail or health.integrity_check_result}); "
                "cannot hydrate hub from untrusted storage."
            )

        loaded_records: list[NormalizedTelemetryRecord] = []
        current_query = query
        has_more_beyond_cap = False

        while len(loaded_records) < hub.max_records_per_asset:
            page = self._repo.query_telemetry_window(current_query)
            if not page.records:
                break
            remaining = hub.max_records_per_asset - len(loaded_records)
            loaded_records.extend(page.records[:remaining])
            if len(page.records) > remaining or (page.has_more and len(loaded_records) >= hub.max_records_per_asset):
                has_more_beyond_cap = True
                break
            if not page.has_more:
                break
            if current_query.include_unaligned:
                current_query = TelemetryWindowQuery(
                    asset_type=current_query.asset_type,
                    asset_id=current_query.asset_id,
                    sensor_names=current_query.sensor_names,
                    include_unaligned=True,
                    page_size=current_query.page_size,
                    unaligned_cursor_id=page.next_unaligned_cursor_id,
                    site_id=current_query.site_id,
                )
            else:
                current_query = TelemetryWindowQuery(
                    asset_type=current_query.asset_type,
                    asset_id=current_query.asset_id,
                    start_utc=current_query.start_utc,
                    end_utc=current_query.end_utc,
                    sensor_names=current_query.sensor_names,
                    include_unaligned=False,
                    page_size=current_query.page_size,
                    cursor=page.next_cursor,
                    site_id=current_query.site_id,
                )

        ingested = hub._ingest_in_memory(loaded_records) if loaded_records else 0
        return {
            "loaded_count": ingested,
            "has_more_beyond_hub_cap": has_more_beyond_cap,
            "health_checked_at_utc": health.checked_at_utc,
        }
