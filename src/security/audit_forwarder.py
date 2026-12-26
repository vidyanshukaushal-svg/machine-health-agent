"""HTTPS External Audit Event Forwarder (Phase 3D.2).

Forwards existing persisted events from SQLite append-only `audit_events` to an
external HTTPS destination with TLS certificate + hostname verification, bounded
retries, and Idempotency-Key headers.

Delivery Semantics:
  At-least-once (best-effort within a process lifecycle; NOT crash-safe across
  process restarts because schema v3 does not include durable forwarding checkpoints).
  Never modifies, deletes, or blocks local `audit_events` persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import ssl
import time
from typing import Any, Callable
import urllib.error
import urllib.request
from urllib.parse import urlparse

from src.connectivity.config import redact_error_message
from src.security.audit_log import AuditEventRecord, AuditLogService, sanitize_audit_metadata

_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class AuditForwardReport:
    """Outcome summary of one external audit forwarding batch."""

    attempted: int
    delivered: int
    failed: int
    delivered_event_ids: tuple[str, ...]
    failed_event_ids: tuple[str, ...]
    last_error_redacted: str | None = None


def build_safe_audit_payload(event: AuditEventRecord) -> dict[str, Any]:
    """Build a sanitized JSON payload preserving identity and attribution without secrets."""
    return {
        "event_id": event.event_id,
        "occurred_at_utc": event.occurred_at_utc,
        "actor_user_id": event.actor_user_id,
        "actor_username": event.actor_username,
        "actor_role": event.actor_role,
        "action": event.action,
        "resource_type": event.resource_type,
        "resource_id": event.resource_id,
        "outcome": event.outcome,
        "snapshot_hash": event.snapshot_hash,
        "approval_token_id": event.approval_token_id,
        "correlation_id": event.correlation_id,
        "metadata": sanitize_audit_metadata(event.metadata),
    }


def _is_transient_http_error(exc: Exception) -> bool:
    if isinstance(exc, ssl.SSLError):
        # Certificate / handshake / hostname verification failures are permanent security rejections.
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code) in _TRANSIENT_HTTP_CODES
    if isinstance(exc, (urllib.error.URLError, TimeoutError)):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, ssl.SSLError):
            return False
        return True
    return False


class ExternalAuditForwarder:
    """At-least-once HTTPS external audit forwarder preserving local SQLite immutability."""

    def __init__(
        self,
        audit_service: AuditLogService,
        *,
        destination_url: str,
        token_env_var: str | None = None,
        ca_cert_path: Path | str | None = None,
        timeout_sec: float = 5.0,
        max_retries: int = 2,
        retry_delay_sec: float = 0.5,
        transport: Callable[[urllib.request.Request, float, ssl.SSLContext], int] | None = None,
    ) -> None:
        if not isinstance(audit_service, AuditLogService):
            raise TypeError("audit_service must be an AuditLogService instance.")
        parsed = urlparse(str(destination_url or "").strip())
        if (parsed.scheme or "").lower() != "https" or not parsed.hostname:
            raise ValueError("External audit destination_url must use https:// with a valid host.")
        if parsed.username or parsed.password:
            raise ValueError("External audit destination_url must not embed credentials.")
        if float(timeout_sec) <= 0:
            raise ValueError("timeout_sec must be positive.")
        if int(max_retries) < 0:
            raise ValueError("max_retries must be non-negative.")

        self._audit = audit_service
        self.destination_url = str(destination_url).strip()
        self.token_env_var = token_env_var
        self.ca_cert_path = Path(ca_cert_path) if ca_cert_path else None
        if self.ca_cert_path is not None and not self.ca_cert_path.is_file():
            raise ValueError(f"Audit forwarder CA certificate not found: '{self.ca_cert_path.name}'.")
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.retry_delay_sec = float(retry_delay_sec)
        self._transport = transport or self._default_https_transport
        self._delivered_in_session: set[str] = set()

    def _build_ssl_context(self) -> ssl.SSLContext:
        ctx = ssl.create_default_context(
            cafile=str(self.ca_cert_path) if self.ca_cert_path is not None else None
        )
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        return ctx

    @staticmethod
    def _default_https_transport(
        req: urllib.request.Request,
        timeout: float,
        ssl_ctx: ssl.SSLContext,
    ) -> int:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
            return int(getattr(resp, "status", 200))

    def _post_event(self, event: AuditEventRecord) -> None:
        payload_bytes = json.dumps(build_safe_audit_payload(event), sort_keys=True).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": event.event_id,
        }
        if self.token_env_var:
            token = os.environ.get(self.token_env_var)
            if token:
                headers["Authorization"] = f"Bearer {token}"

        req = urllib.request.Request(
            self.destination_url,
            data=payload_bytes,
            headers=headers,
            method="POST",
        )
        ssl_ctx = self._build_ssl_context()
        status = self._transport(req, self.timeout_sec, ssl_ctx)
        if status < 200 or status >= 300:
            raise urllib.error.HTTPError(
                self.destination_url,
                status,
                f"Unexpected HTTP status {status}",
                hdrs=None,
                fp=None,
            )

    def forward_pending_events(
        self,
        *,
        limit: int = 200,
        max_events: int | None = None,
    ) -> AuditForwardReport:
        """Keyset-paginate all persisted audit_events in chronological order and forward un-delivered events."""
        page_size = max(1, min(1000, int(limit)))
        delivered_ids: list[str] = []
        failed_ids: list[str] = []
        last_err: str | None = None
        attempted = 0

        cursor: tuple[str, int] | None = None
        while True:
            events, next_cursor = self._audit.query_events_chronological(
                after_occurred_at_utc=cursor[0] if cursor else None,
                after_seq_id=cursor[1] if cursor else None,
                limit=page_size,
            )
            if not events:
                break

            for ev in events:
                if max_events is not None and attempted >= max_events:
                    return AuditForwardReport(
                        attempted=attempted,
                        delivered=len(delivered_ids),
                        failed=len(failed_ids),
                        delivered_event_ids=tuple(delivered_ids),
                        failed_event_ids=tuple(failed_ids),
                        last_error_redacted=last_err,
                    )
                if ev.event_id in self._delivered_in_session:
                    continue
                attempted += 1
                attempt = 0
                while True:
                    try:
                        self._post_event(ev)
                        self._delivered_in_session.add(ev.event_id)
                        delivered_ids.append(ev.event_id)
                        break
                    except Exception as exc:
                        if _is_transient_http_error(exc) and attempt < self.max_retries:
                            attempt += 1
                            time.sleep(self.retry_delay_sec * attempt)
                            continue
                        failed_ids.append(ev.event_id)
                        last_err = redact_error_message(str(exc))
                        break

            if next_cursor is None:
                break
            cursor = next_cursor

        return AuditForwardReport(
            attempted=attempted,
            delivered=len(delivered_ids),
            failed=len(failed_ids),
            delivered_event_ids=tuple(delivered_ids),
            failed_event_ids=tuple(failed_ids),
            last_error_redacted=last_err,
        )
