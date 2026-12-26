"""Deterministic Maintenance Decision Intelligence engine (V1.3 Phase 1).

Transforms precomputed motor health, sensor metrics, historical monitoring,
trend dynamics, persistence streaks, data-quality trust metadata, and optional
priority context into explainable maintenance recommendations and inspection
checklists.

Design guarantees:
- Pure deterministic rules only: never performs raw sensor analysis, never
  recomputes historical/persistence engines, never alters motor health classes,
  and never calls Gemini.
- Honest scope: all urgency levels and triggers are illustrative proof-of-concept
  decision-support aids—never certified industrial limits, RUL predictions, or
  confirmed mechanical fault diagnoses.
"""

import math

from src.data_quality import (
    ALLOWED_RECOVERY_RESET_REASONS,
    DEFAULT_QUALITY_CONFIG,
    PENALTY_RELEASE_CATEGORIES,
)
from src.historical_monitoring import DEFAULT_PERSISTENCE_REQUIRED_COUNT

MIN_REQUIRED_READINGS = 2


URGENCY_VERIFY_TELEMETRY = "Verify Telemetry First"
URGENCY_URGENT_REVIEW = "Urgent Review"
URGENCY_PRIORITY_INSPECTION = "Priority Inspection"
URGENCY_ELEVATED_WATCHLIST = "Elevated Watchlist"
URGENCY_ROUTINE_MONITORING = "Routine Monitoring"

URGENCY_LEVEL_ORDER = {
    URGENCY_VERIFY_TELEMETRY: 1,
    URGENCY_URGENT_REVIEW: 2,
    URGENCY_PRIORITY_INSPECTION: 3,
    URGENCY_ELEVATED_WATCHLIST: 4,
    URGENCY_ROUTINE_MONITORING: 5,
}

KNOWN_SENSORS = ("temperature", "vibration", "rpm")

QUALITY_CATEGORY_CANONICAL = {
    "good": "Good",
    "fair": "Fair",
    "poor": "Poor",
    "insufficient data": "Insufficient Data",
}

PERSISTENCE_STATUS_CANONICAL = {
    "persistent warning": "Persistent Warning",
    "no persistent warning": "No Persistent Warning",
}

SENSOR_DISPLAY_INFO = {
    "temperature": ("Temperature", "°C"),
    "vibration": ("Vibration", "mm/s"),
    "rpm": ("RPM", "RPM"),
}

LOTO_SAFETY_REMINDER = (
    "Follow site-specific isolation and lock-out/tag-out procedures before any "
    "close physical inspection (safety reminder only—not a complete safety procedure)."
)

DECISION_DISCLAIMER = (
    "Prototype Decision-Support Notice: This output comes from an early prototype "
    "decision-support system. Urgency levels and triggers are illustrative demonstration "
    "settings—not certified industrial limits—and are not substitutes for OEM guidance, "
    "qualified engineering inspection, or applicable standards. No remaining useful life "
    "(RUL) or failure probability is calculated, and sensor patterns alone do not establish "
    "confirmed mechanical faults."
)


def _as_dict(value):
    """Return value if it is a dict, otherwise an empty dict."""
    return value if isinstance(value, dict) else {}


def _is_finite_number(value):
    """Return True if value is a finite real int/float (excluding bool)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(num)


def _parse_optional_nonneg_int(value):
    """Parse a valid non-negative integer count safely, or return None on invalid input."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer() or value < 0:
            return None
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or not stripped.isascii() or not stripped.isdigit():
            return None
        try:
            return int(stripped)
        except (TypeError, ValueError, OverflowError):
            return None
    try:
        if not _is_finite_number(value):
            return None
        num = float(value)
        if not num.is_integer() or num < 0:
            return None
        return int(num)
    except (TypeError, ValueError, OverflowError):
        return None


def _build_default_service_context(service_records=None):
    """Return safe Phase-1 service-record hook metadata without parsing external logs."""
    if service_records is None:
        return {
            "records_supplied": False,
            "record_count": 0,
            "last_service_date": None,
            "notes": [
                "No historical service records supplied (optional future maintenance-history hook)."
            ],
        }

    if isinstance(service_records, (list, tuple)):
        count = len(service_records)
    elif isinstance(service_records, dict):
        count = 1 if service_records else 0
    else:
        count = 0

    if count == 0:
        return {
            "records_supplied": False,
            "record_count": 0,
            "last_service_date": None,
            "notes": [
                "No historical service records supplied (optional future maintenance-history hook)."
            ],
        }

    return {
        "records_supplied": True,
        "record_count": count,
        "last_service_date": None,
        "notes": [
            f"{count} external service record reference(s) attached; automated service-log parsing is reserved for a later stage."
        ],
    }


def _resolve_motor_id(analysis, hist, dyn, pers, prio, asset_type=None):
    """Resolve asset identifier from supplied inputs without inventing missing data."""
    candidates = [
        analysis.get("motor_name"),
        analysis.get("motor_id"),
        analysis.get("pump_id"),
        analysis.get("asset_id"),
        prio.get("motor_id"),
        prio.get("asset_id"),
        hist.get("motor_id"),
        hist.get("asset_id"),
        pers.get("motor_id"),
        pers.get("asset_id"),
        dyn.get("motor_id"),
        dyn.get("asset_id"),
    ]
    for item in candidates:
        if isinstance(item, str) and item.strip():
            return item.strip()
    if isinstance(asset_type, str) and asset_type.strip().lower() == "pump":
        return "Unknown Pump"
    return "Unknown Motor"


def _resolve_expected_sensors(expected_sensors=None, asset_type=None):
    """Resolve expected sensor channel tuple from explicit list, asset_registry, or motor default."""
    if expected_sensors is not None:
        if not isinstance(expected_sensors, (list, tuple)):
            raise ValueError("expected_sensors must be a non-empty list or tuple of sensor names")
        cleaned = tuple(s.strip() for s in expected_sensors if isinstance(s, str) and s.strip())
        if not cleaned:
            raise ValueError("expected_sensors must contain at least one valid sensor name")
        return cleaned

    if isinstance(asset_type, str) and asset_type.strip():
        from src.asset_registry import get_asset_spec

        return get_asset_spec(asset_type).sensor_channels

    return KNOWN_SENSORS


def _resolve_overall_status(analysis, prio):
    """Resolve overall_status safely without passing NaN/malformed objects as statuses."""
    raw = analysis.get("overall_status")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raw = prio.get("overall_status")
    if isinstance(raw, str) and raw.strip():
        return raw.strip(), False
    if raw is None:
        return "Insufficient Data", False
    return "Insufficient Data", True


def _resolve_reading_count(analysis, hist, dyn, pers, prio):
    """Resolve reading_count conservatively; return (count_or_none, key_present)."""
    for source in (hist, dyn, pers, analysis, prio):
        if "reading_count" in source:
            return _parse_optional_nonneg_int(source.get("reading_count")), True
    return None, False


def _resolve_required_persistence_count(pers):
    """Resolve validated required consecutive count, falling back to V1.1 default."""
    req = _parse_optional_nonneg_int(pers.get("required_count"))
    if req is not None and req >= 1:
        return req
    sensor_persistence = _as_dict(pers.get("sensor_persistence"))
    for sp in sensor_persistence.values():
        if isinstance(sp, dict):
            sp_req = _parse_optional_nonneg_int(sp.get("required_count"))
            if sp_req is not None and sp_req >= 1:
                return sp_req
    return DEFAULT_PERSISTENCE_REQUIRED_COUNT


_REQUIRED_RECOVERY_FIELDS = (
    "required_clean_streak",
    "consecutive_clean_observations",
    "max_clean_streak_observed",
    "recovery_achieved",
    "latest_observation_valid",
    "current_freshness_valid",
    "historical_penalties_released",
    "last_reset_reason",
    "recovery_required_for_trust",
    "recovery_required_for_penalty_release",
    "provisional_trailing_flatline_active",
)


def _is_strict_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def validate_recovery_metadata(recovery, data_quality=None):
    """Validate canonical 11-field recovery metadata and its consistency with quality evidence.

    Returns (is_valid: bool, error_reason: str | None) without mutating inputs.
    """
    if not isinstance(recovery, dict):
        return False, "recovery metadata must be a dictionary"

    missing = [k for k in _REQUIRED_RECOVERY_FIELDS if k not in recovery]
    if missing:
        return False, f"recovery metadata missing required field(s): {', '.join(missing)}"

    for bool_key in (
        "recovery_achieved",
        "latest_observation_valid",
        "current_freshness_valid",
        "historical_penalties_released",
        "recovery_required_for_trust",
        "recovery_required_for_penalty_release",
        "provisional_trailing_flatline_active",
    ):
        if not isinstance(recovery.get(bool_key), bool):
            return False, f"recovery field '{bool_key}' must be a boolean"

    req_streak = recovery.get("required_clean_streak")
    consec = recovery.get("consecutive_clean_observations")
    max_streak = recovery.get("max_clean_streak_observed")
    if not _is_strict_int(req_streak) or req_streak < 1:
        return False, "recovery field 'required_clean_streak' must be an integer >= 1"
    if not _is_strict_int(consec) or consec < 0:
        return False, "recovery field 'consecutive_clean_observations' must be an integer >= 0"
    if not _is_strict_int(max_streak) or max_streak < 0 or consec > max_streak:
        return False, "recovery field 'max_clean_streak_observed' must be >= consecutive_clean_observations"

    last_reason = recovery.get("last_reset_reason")
    if last_reason is not None:
        if not isinstance(last_reason, str) or last_reason not in ALLOWED_RECOVERY_RESET_REASONS:
            return False, "recovery field 'last_reset_reason' must be None or a recognized reset reason"

    achieved = recovery["recovery_achieved"]
    latest_valid = recovery["latest_observation_valid"]
    fresh_valid = recovery["current_freshness_valid"]
    penalties_released = recovery["historical_penalties_released"]
    req_trust = recovery["recovery_required_for_trust"]
    req_penalty = recovery["recovery_required_for_penalty_release"]
    provisional_active = recovery["provisional_trailing_flatline_active"]

    if achieved:
        if consec < req_streak:
            return False, "recovery_achieved=True contradicts consecutive_clean_observations < required_clean_streak"
        if not latest_valid:
            return False, "recovery_achieved=True contradicts latest_observation_valid=False"
        if not fresh_valid:
            return False, "recovery_achieved=True contradicts current_freshness_valid=False"
        if provisional_active:
            return False, "recovery_achieved=True contradicts provisional_trailing_flatline_active=True"

    if penalties_released and (not achieved or not req_penalty):
        return False, "historical_penalties_released=True requires recovery_achieved=True and recovery_required_for_penalty_release=True"

    if isinstance(data_quality, dict):
        issue_counts = data_quality.get("issue_counts")
        if isinstance(issue_counts, dict):
            expected_req_penalty = any(
                isinstance(issue_counts.get(cat, 0), int)
                and not isinstance(issue_counts.get(cat, 0), bool)
                and issue_counts.get(cat, 0) > 0
                for cat in PENALTY_RELEASE_CATEGORIES
            )
            if req_penalty != expected_req_penalty:
                return False, "recovery_required_for_penalty_release contradicts data_quality issue_counts"

            imp_count = issue_counts.get("implausible_readings", 0)
            if req_trust and (not isinstance(imp_count, int) or isinstance(imp_count, bool) or imp_count <= 0):
                return False, "recovery_required_for_trust=True contradicts zero implausible_readings"

            stale_count = issue_counts.get("freshness_stale", 0)
            if isinstance(stale_count, int) and not isinstance(stale_count, bool) and stale_count > 0 and fresh_valid:
                return False, "current_freshness_valid=True contradicts freshness_stale > 0"

        if data_quality.get("freshness_check_status") == "checked_stale" and fresh_valid:
            return False, "current_freshness_valid=True contradicts freshness_check_status='checked_stale'"

        ti = data_quality.get("timestamp_integrity")
        if isinstance(ti, dict) and ti.get("integrity_passed") is False and latest_valid:
            return False, "latest_observation_valid=True contradicts timestamp_integrity integrity_passed=False"

    return True, None


def _is_full_quality_report(dq):
    return isinstance(dq, dict) and any(
        k in dq for k in ("issue_counts", "timestamp_integrity", "record_count", "score_breakdown", "findings")
    )


def _resolve_quality_metadata(analysis, prio, data_quality, require_recovery=None):
    """Extract, normalize, and cross-check data-quality trust fields conservatively."""
    dq = _as_dict(data_quality)
    if not dq:
        dq = _as_dict(analysis.get("data_quality"))

    if "quality_score" in dq:
        raw_score = dq["quality_score"]
        has_raw_score = raw_score is not None
    elif "quality_score" in analysis:
        raw_score = analysis["quality_score"]
        has_raw_score = raw_score is not None
    elif "data_quality_score" in prio:
        raw_score = prio["data_quality_score"]
        has_raw_score = raw_score is not None
    else:
        raw_score = None
        has_raw_score = False

    contradictions = []
    q_score = None
    invalid_score = False
    if has_raw_score:
        if _is_finite_number(raw_score):
            num_score = float(raw_score)
            if 0.0 <= num_score <= 100.0:
                q_score = num_score
            else:
                invalid_score = True
                contradictions.append(
                    f"Out-of-range quality score ({raw_score!r}; expected 0-100) treated conservatively as UNTRUSTED."
                )
        else:
            invalid_score = True
            contradictions.append(
                f"Malformed quality score ({raw_score!r}; expected finite 0-100) treated conservatively as UNTRUSTED."
            )

    if "quality_category" in dq:
        raw_cat = dq["quality_category"]
        has_raw_cat = raw_cat is not None
    elif "quality_category" in analysis:
        raw_cat = analysis["quality_category"]
        has_raw_cat = raw_cat is not None
    elif "data_quality_category" in prio:
        raw_cat = prio["data_quality_category"]
        has_raw_cat = raw_cat is not None
    else:
        raw_cat = None
        has_raw_cat = False

    q_cat = None
    invalid_category = False
    if has_raw_cat:
        if isinstance(raw_cat, str):
            norm_cat = " ".join(raw_cat.strip().lower().split())
            if norm_cat in QUALITY_CATEGORY_CANONICAL:
                q_cat = QUALITY_CATEGORY_CANONICAL[norm_cat]
            else:
                invalid_category = True
                contradictions.append(
                    f"Unrecognized quality category ({raw_cat!r}) treated conservatively as UNTRUSTED."
                )
        else:
            invalid_category = True
            contradictions.append(
                f"Malformed quality category ({type(raw_cat).__name__}) treated conservatively as UNTRUSTED."
            )

    cat_thresholds = DEFAULT_QUALITY_CONFIG["category_thresholds"]
    good_min = cat_thresholds["good_min"]
    fair_min = cat_thresholds["fair_min"]

    inferred_cat_from_score = None
    if q_score is not None:
        if q_score >= good_min:
            inferred_cat_from_score = "Good"
        elif q_score >= fair_min:
            inferred_cat_from_score = "Fair"
        else:
            inferred_cat_from_score = "Poor"

    effective_cat = None if invalid_category else (q_cat if q_cat is not None else inferred_cat_from_score)

    trust_summary = dq.get("trust_summary") or analysis.get("trust_summary") or prio.get("trust_warning")

    # Locate explicit trust value while preserving presence vs omission
    if "is_analysis_trusted" in dq:
        explicit_trust_raw = dq["is_analysis_trusted"]
        has_explicit_trust = True
    elif "is_analysis_trusted" in analysis:
        explicit_trust_raw = analysis["is_analysis_trusted"]
        has_explicit_trust = True
    elif "is_analysis_trusted" in prio:
        explicit_trust_raw = prio["is_analysis_trusted"]
        has_explicit_trust = True
    else:
        explicit_trust_raw = None
        has_explicit_trust = False

    malformed_trust = False
    if has_explicit_trust:
        if isinstance(explicit_trust_raw, bool):
            explicit_trusted = explicit_trust_raw
        else:
            # Conservative handling: never treat non-boolean values (e.g. "False", "True", 1) as trusted
            explicit_trusted = False
            malformed_trust = True
            contradictions.append(
                f"Malformed trust flag ({type(explicit_trust_raw).__name__}) treated conservatively as UNTRUSTED."
            )
    else:
        explicit_trusted = None

    untrusted_category = effective_cat in ("Poor", "Insufficient Data")
    low_score = q_score is not None and q_score < fair_min
    score_cat_conflict = (
        q_cat is not None
        and inferred_cat_from_score is not None
        and (
            (q_cat in ("Good", "Fair") and low_score)
            or (q_cat in ("Poor", "Insufficient Data") and q_score >= fair_min)
        )
    )
    if score_cat_conflict:
        contradictions.append(
            f"Contradictory quality metadata: quality_category='{q_cat}' conflicts with "
            f"quality_score={q_score} (inferred '{inferred_cat_from_score}')."
        )

    all_quality_absent = (
        (not has_raw_score)
        and (not has_raw_cat)
        and (not has_explicit_trust)
    )

    recovery_meta = None
    recovery_invalid_reason = None
    should_validate_recovery = (
        (require_recovery is True)
        or ("recovery" in dq)
        or _is_full_quality_report(dq)
    )
    if require_recovery is False:
        should_validate_recovery = False
    if should_validate_recovery:
        raw_recovery = dq.get("recovery") if "recovery" in dq else None
        rec_ok, rec_err = validate_recovery_metadata(raw_recovery, data_quality=dq)
        if rec_ok:
            recovery_meta = dict(raw_recovery)
        else:
            recovery_invalid_reason = rec_err or "invalid or missing recovery metadata"
            contradictions.append(
                f"Recovery metadata validation failed ({recovery_invalid_reason}); enforcing Verify Telemetry First."
            )

    if explicit_trusted is False:
        is_trusted = False
        if not malformed_trust and not invalid_category and not invalid_score and (
            effective_cat in ("Good", "Fair") and not low_score
        ):
            contradictions.append(
                f"Contradictory quality metadata: is_analysis_trusted=False conflicts with "
                f"quality_category='{effective_cat}'; maintaining UNTRUSTED."
            )
    elif explicit_trusted is True:
        if untrusted_category or low_score or invalid_category or invalid_score:
            is_trusted = False
            reason_bits = []
            if effective_cat is not None and untrusted_category:
                reason_bits.append(f"quality_category='{effective_cat}'")
            if low_score:
                reason_bits.append(f"quality_score={q_score}")
            if invalid_category:
                reason_bits.append("invalid quality_category")
            if invalid_score:
                reason_bits.append("invalid quality_score")
            contradictions.append(
                "Contradictory quality metadata: is_analysis_trusted=True conflicts with "
                + ", ".join(reason_bits)
                + "; enforcing Verify Telemetry First."
            )
        else:
            is_trusted = True
    elif all_quality_absent:
        # Fail closed when score, category, and explicit trust flag are all absent
        is_trusted = False
    else:
        is_trusted = not (untrusted_category or low_score or invalid_category or invalid_score)

    if recovery_invalid_reason is not None:
        is_trusted = False
    elif recovery_meta is not None:
        if not recovery_meta["latest_observation_valid"] or not recovery_meta["current_freshness_valid"]:
            is_trusted = False
        if recovery_meta["recovery_required_for_trust"] and not recovery_meta["recovery_achieved"]:
            is_trusted = False

    return {
        "is_analysis_trusted": is_trusted,
        "quality_score": q_score,
        "quality_category": effective_cat,
        "explicit_category_missing": (not invalid_category) and q_cat is None and inferred_cat_from_score is not None,
        "quality_metadata_missing": all_quality_absent,
        "trust_summary": str(trust_summary) if isinstance(trust_summary, str) and trust_summary.strip() else None,
        "recovery": recovery_meta,
        "contradictions": contradictions,
        "malformed_trust": malformed_trust,
    }


def _resolve_persistence_metadata(pers, required_count):
    """Reconcile persistence fields conservatively and surface contradictions/malformed values."""
    conflicts = []
    if not pers:
        return {
            "sensor_persistence": {},
            "persistent_sensors": [],
            "recovered_persistent_sensors": [],
            "has_persistent_warning": False,
            "persistence_status": "No Persistent Warning",
            "has_persistence_metadata_issue": False,
            "contradictions": conflicts,
        }

    has_issue = False
    raw_sp = pers.get("sensor_persistence")
    if "sensor_persistence" in pers and raw_sp is not None and not isinstance(raw_sp, dict):
        has_issue = True
        conflicts.append(
            f"Malformed persistence 'sensor_persistence' ({type(raw_sp).__name__}; expected dict)."
        )
    sensor_persistence = _as_dict(raw_sp)

    sp_persistent = []
    sp_non_persistent = []
    for s, sp in sensor_persistence.items():
        if not isinstance(sp, dict):
            has_issue = True
            conflicts.append(f"Malformed sensor persistence entry for '{s}' (expected dict).")
            continue

        raw_is_p = sp.get("is_persistent")
        if "is_persistent" in sp and raw_is_p is not None and not isinstance(raw_is_p, bool):
            has_issue = True
            conflicts.append(
                f"Malformed 'is_persistent' flag for sensor '{s}' ({type(raw_is_p).__name__}; expected bool)."
            )
            bool_p = None
        else:
            bool_p = raw_is_p if isinstance(raw_is_p, bool) else None

        raw_st = sp.get("status")
        norm_st = None
        if "status" in sp and raw_st is not None:
            if isinstance(raw_st, str):
                candidate = " ".join(raw_st.strip().lower().split())
                if candidate in PERSISTENCE_STATUS_CANONICAL:
                    norm_st = PERSISTENCE_STATUS_CANONICAL[candidate]
                else:
                    has_issue = True
                    conflicts.append(
                        f"Unrecognized persistence status '{raw_st}' for sensor '{s}'."
                    )
            else:
                has_issue = True
                conflicts.append(
                    f"Malformed persistence status ({type(raw_st).__name__}) for sensor '{s}'."
                )

        if bool_p is True and norm_st == "No Persistent Warning":
            has_issue = True
            conflicts.append(
                f"Contradictory persistence fields for sensor '{s}': is_persistent=True vs status='No Persistent Warning'."
            )
        elif bool_p is False and norm_st == "Persistent Warning":
            has_issue = True
            conflicts.append(
                f"Contradictory persistence fields for sensor '{s}': is_persistent=False vs status='Persistent Warning'."
            )

        if bool_p is True or norm_st == "Persistent Warning":
            sp_persistent.append(s)
        elif bool_p is False:
            sp_non_persistent.append(s)

    raw_ps_list = pers.get("persistent_sensors")
    has_ps_list = "persistent_sensors" in pers and raw_ps_list is not None
    listed_persistent = []
    if has_ps_list:
        if isinstance(raw_ps_list, list):
            for entry in raw_ps_list:
                if isinstance(entry, str) and entry.strip():
                    clean_s = entry.strip()
                    if clean_s not in listed_persistent:
                        listed_persistent.append(clean_s)
                else:
                    has_issue = True
                    conflicts.append(
                        "Malformed non-string entry in persistence 'persistent_sensors' list."
                    )
        else:
            has_issue = True
            conflicts.append(
                f"Malformed persistence 'persistent_sensors' ({type(raw_ps_list).__name__}; expected list)."
            )

    if has_ps_list and isinstance(raw_ps_list, list) and sensor_persistence:
        missing_in_list = [s for s in sp_persistent if s not in listed_persistent]
        contradicted_by_sp = [s for s in listed_persistent if s in sp_non_persistent]
        if missing_in_list or contradicted_by_sp:
            has_issue = True
            conflicts.append(
                "Contradictory persistence fields: 'persistent_sensors' list disagrees with per-sensor persistence entries."
            )

    # Combine without inventing unknown sensor names or dropping flagged ones
    persistent_sensors = list(sp_persistent)
    for s in listed_persistent:
        if s not in persistent_sensors:
            persistent_sensors.append(s)

    raw_has_pers = pers.get("has_persistent_warning")
    if "has_persistent_warning" in pers and raw_has_pers is not None:
        if isinstance(raw_has_pers, bool):
            explicit_bool = raw_has_pers
        else:
            explicit_bool = None
            has_issue = True
            conflicts.append(
                f"Malformed 'has_persistent_warning' flag ({type(raw_has_pers).__name__}; expected bool)."
            )
    else:
        explicit_bool = None

    raw_pers_status = pers.get("overall_persistence_status")
    explicit_status = None
    malformed_overall_status = False
    if "overall_persistence_status" in pers and raw_pers_status is not None:
        if isinstance(raw_pers_status, str):
            norm_overall = " ".join(raw_pers_status.strip().lower().split())
            if norm_overall in PERSISTENCE_STATUS_CANONICAL:
                explicit_status = PERSISTENCE_STATUS_CANONICAL[norm_overall]
            else:
                malformed_overall_status = True
                has_issue = True
                conflicts.append(
                    f"Unrecognized 'overall_persistence_status' ({raw_pers_status!r}) treated conservatively."
                )
        else:
            malformed_overall_status = True
            has_issue = True
            conflicts.append(
                f"Malformed 'overall_persistence_status' ({type(raw_pers_status).__name__}; expected str)."
            )

    any_positive = (
        len(persistent_sensors) > 0
        or explicit_bool is True
        or explicit_status == "Persistent Warning"
    )

    if explicit_bool is False and (explicit_status == "Persistent Warning" or persistent_sensors):
        has_issue = True
        conflicts.append(
            "Contradictory persistence metadata: has_persistent_warning=False conflicts with Persistent Warning status or persistent_sensors; preserving Persistent Warning conservatively."
        )
    if explicit_status == "No Persistent Warning" and (explicit_bool is True or persistent_sensors):
        has_issue = True
        conflicts.append(
            "Contradictory persistence metadata: overall_persistence_status='No Persistent Warning' conflicts with Persistent Warning flag or persistent_sensors; preserving Persistent Warning conservatively."
        )
    if explicit_bool is True and has_ps_list and isinstance(raw_ps_list, list) and not persistent_sensors and not sensor_persistence:
        has_issue = True
        conflicts.append(
            "Contradictory persistence metadata: has_persistent_warning=True alongside empty persistent_sensors=[]."
        )

    has_persistent_warning = any_positive
    if has_persistent_warning:
        persistence_status = "Persistent Warning"
    elif malformed_overall_status:
        persistence_status = "Unknown / Malformed"
    elif explicit_status == "No Persistent Warning":
        persistence_status = "No Persistent Warning"
    else:
        persistence_status = "No Persistent Warning"

    # Recovery requires validated max_s >= effective_req AND current streak < effective_req
    recovered_persistent_sensors = []
    for s in persistent_sensors:
        sp = sensor_persistence.get(s)
        if not isinstance(sp, dict):
            continue
        curr_s = _parse_optional_nonneg_int(sp.get("current_consecutive_anomalies"))
        max_s = _parse_optional_nonneg_int(sp.get("max_consecutive_anomalies"))
        sp_req = _parse_optional_nonneg_int(sp.get("required_count"))
        effective_req = sp_req if (sp_req is not None and sp_req >= 1) else required_count
        if (
            curr_s is not None
            and max_s is not None
            and max_s >= effective_req
            and curr_s < effective_req
        ):
            recovered_persistent_sensors.append(s)

    return {
        "sensor_persistence": sensor_persistence,
        "persistent_sensors": persistent_sensors,
        "recovered_persistent_sensors": recovered_persistent_sensors,
        "has_persistent_warning": has_persistent_warning,
        "persistence_status": persistence_status,
        "has_persistence_metadata_issue": has_issue,
        "contradictions": conflicts,
    }


def _extract_ordered_sensors(
    sensor_results, hist, dyn, pers, sensor_metrics, expected_sensors=KNOWN_SENSORS
):
    """Collect expected and any extra custom sensor channel names deterministically."""
    ordered = list(expected_sensors)
    for mapping in (
        sensor_results,
        _as_dict(hist.get("sensor_trends")),
        _as_dict(hist.get("anomaly_counts_by_sensor")),
        _as_dict(dyn.get("channel_dynamics")),
        _as_dict(pers.get("sensor_persistence")),
        _as_dict(sensor_metrics),
    ):
        for key in mapping:
            if key not in ordered:
                ordered.append(key)
    return ordered


def _classify_urgency_and_pattern(
    overall_status,
    invalid_overall_status,
    sensor_results,
    missing_expected_sensors,
    reading_count,
    quality_meta,
    has_persistent_warning,
    has_persistence_metadata_issue,
    persistent_sensors,
    recovered_persistent_sensors,
    worsening_sensors,
    historical_anomaly_count,
    any_drift_paused=False,
):
    """Apply explicit deterministic precedence rules to determine urgency & pattern."""
    is_trusted = quality_meta["is_analysis_trusted"]
    quality_category = quality_meta["quality_category"]
    statuses = list(sensor_results.values())

    active_anomalous = [s for s, st in sensor_results.items() if st == "Anomaly Detected"]
    has_zero_baseline = any(st == "Zero Baseline" for st in statuses)
    has_incomplete_sensor = any(
        st not in {"Normal Behaviour", "Anomaly Detected"} for st in statuses
    )
    insufficient_reading_count = (
        reading_count is not None and reading_count < MIN_REQUIRED_READINGS
    )
    known_overall = {"Normal", "Warning", "Critical", "Insufficient Data"}

    # Precedence 1: Verify Telemetry First
    if (
        not is_trusted
        or not sensor_results
        or missing_expected_sensors
        or insufficient_reading_count
        or invalid_overall_status
        or overall_status == "Insufficient Data"
        or overall_status not in known_overall
        or has_incomplete_sensor
    ):
        if not is_trusted:
            pattern = "untrusted_telemetry"
        elif has_zero_baseline:
            pattern = "zero_baseline_telemetry"
        elif missing_expected_sensors:
            pattern = "incomplete_channel_coverage"
        elif insufficient_reading_count:
            pattern = "insufficient_reading_count"
        else:
            pattern = "insufficient_telemetry"
        return URGENCY_VERIFY_TELEMETRY, URGENCY_LEVEL_ORDER[URGENCY_VERIFY_TELEMETRY], pattern

    # Determine dominant anomaly pattern label from trusted observations
    active_set = set(active_anomalous)
    persistent_set = set(persistent_sensors)
    other_active = sorted(active_set - set(KNOWN_SENSORS))
    if "temperature" in active_set and "vibration" in active_set:
        base_pattern = (
            "multi_channel_persistent_thermal_vibration"
            if has_persistent_warning
            else "multi_channel_thermal_vibration"
        )
    elif overall_status == "Critical":
        base_pattern = "multi_channel_persistent_anomalies" if has_persistent_warning else "multi_channel_anomalies"
    elif "vibration" in active_set:
        base_pattern = (
            "persistent_vibration_abnormality"
            if "vibration" in persistent_set or has_persistent_warning
            else "short_run_vibration_spike"
        )
    elif "temperature" in active_set:
        base_pattern = (
            "persistent_thermal_drift"
            if "temperature" in persistent_set or has_persistent_warning
            else "short_run_thermal_deviation"
        )
    elif "rpm" in active_set:
        base_pattern = (
            "persistent_rpm_instability"
            if "rpm" in persistent_set or has_persistent_warning
            else "short_run_rpm_deviation"
        )
    elif other_active:
        base_pattern = (
            "persistent_auxiliary_channel_abnormality"
            if has_persistent_warning
            else "short_run_auxiliary_channel_deviation"
        )
    elif recovered_persistent_sensors:
        base_pattern = "recovered_historical_persistence"
    elif has_persistent_warning:
        base_pattern = "flagged_historical_persistence"
    elif worsening_sensors or (historical_anomaly_count is not None and historical_anomaly_count > 0):
        base_pattern = "historical_drift_or_prior_anomalies"
    else:
        base_pattern = "routine_stable"

    hist_cnt = historical_anomaly_count if historical_anomaly_count is not None else 0

    # Precedence 2: Urgent Review
    if overall_status == "Critical" or (
        overall_status == "Warning"
        and (
            has_persistent_warning
            or len(worsening_sensors) >= 2
            or hist_cnt >= 5
        )
    ):
        return URGENCY_URGENT_REVIEW, URGENCY_LEVEL_ORDER[URGENCY_URGENT_REVIEW], base_pattern

    # Precedence 3: Priority Inspection
    if overall_status == "Warning" or (
        overall_status == "Normal" and (has_persistent_warning or len(worsening_sensors) >= 1)
    ):
        return URGENCY_PRIORITY_INSPECTION, URGENCY_LEVEL_ORDER[URGENCY_PRIORITY_INSPECTION], base_pattern

    # Precedence 4: Elevated Watchlist (conservative: unavailable reading_count, malformed persistence, or paused baseline drift cannot grant Routine Monitoring)
    if overall_status == "Normal" and (
        hist_cnt >= 1
        or quality_category == "Fair"
        or reading_count is None
        or has_persistence_metadata_issue
        or any_drift_paused
    ):
        if base_pattern == "routine_stable" and any_drift_paused:
            watchlist_pattern = "baseline_drift_paused"
        elif base_pattern == "routine_stable" and has_persistence_metadata_issue:
            watchlist_pattern = "inconsistent_persistence_metadata"
        elif base_pattern == "routine_stable" and reading_count is None:
            watchlist_pattern = "reading_count_unavailable"
        else:
            watchlist_pattern = base_pattern
        return URGENCY_ELEVATED_WATCHLIST, URGENCY_LEVEL_ORDER[URGENCY_ELEVATED_WATCHLIST], watchlist_pattern

    # Precedence 5: Routine Monitoring
    return URGENCY_ROUTINE_MONITORING, URGENCY_LEVEL_ORDER[URGENCY_ROUTINE_MONITORING], "routine_stable"


def _build_evidence_lines(
    overall_status,
    reading_count,
    quality_meta,
    sensor_results,
    missing_expected_sensors,
    ordered_sensors,
    sensor_metrics,
    anomaly_counts,
    has_total_anomalies_key,
    total_anomalies_parsed,
    sensor_trends,
    channel_dynamics,
    sensor_persistence,
    persistence_status,
    required_count,
):
    """Assemble factual evidence bullets solely from valid present computed inputs."""
    evidence = [f"Overall health status (observed deterministic rule): {overall_status}."]

    if reading_count is not None:
        if reading_count < MIN_REQUIRED_READINGS:
            evidence.append(
                f"Historical reading count: {reading_count} (below minimum {MIN_REQUIRED_READINGS} required for baseline analysis)."
            )
        else:
            evidence.append(
                f"Historical reading count: {reading_count} (meets minimum {MIN_REQUIRED_READINGS} readings for baseline comparison)."
            )
    else:
        evidence.append(
            f"Historical reading count: unavailable (minimum {MIN_REQUIRED_READINGS} valid readings could not be verified)."
        )

    if quality_meta["quality_score"] is not None or quality_meta["quality_category"] is not None:
        trust_word = "Trusted" if quality_meta["is_analysis_trusted"] else "UNTRUSTED"
        score_part = (
            f"{quality_meta['quality_score']}/100"
            if quality_meta["quality_score"] is not None
            else "score unavailable"
        )
        cat_part = quality_meta["quality_category"] or "Unknown"
        inferred_note = " (derived from quality score)" if quality_meta["explicit_category_missing"] else ""
        evidence.append(f"Data quality gate: {score_part} ({cat_part}{inferred_note}) — Analysis Trust: {trust_word}.")
    elif quality_meta.get("quality_metadata_missing"):
        evidence.append(
            "Data quality gate: quality metadata unavailable (score, category, and trust flag omitted) — Analysis Trust marked UNTRUSTED."
        )
    elif not quality_meta["is_analysis_trusted"]:
        evidence.append("Data quality gate: Analysis Trust marked UNTRUSTED.")

    if missing_expected_sensors:
        evidence.append(
            f"Missing expected sensor channel(s): {', '.join(missing_expected_sensors)}."
        )

    for sensor in ordered_sensors:
        label, unit = SENSOR_DISPLAY_INFO.get(sensor, (str(sensor).capitalize(), ""))
        unit_suffix = f" {unit}" if unit else ""
        parts = []

        if sensor in sensor_results:
            parts.append(f"status={sensor_results[sensor]}")

        ch_m = _as_dict(_as_dict(sensor_metrics).get(sensor))
        latest_val = ch_m.get("latest")
        prior_avg = ch_m.get("historical_avg")
        pct_dev = ch_m.get("pct_deviation")
        if _is_finite_number(latest_val):
            parts.append(f"latest={latest_val}{unit_suffix}")
        if _is_finite_number(prior_avg):
            parts.append(f"prior_avg={prior_avg}{unit_suffix}")
        if _is_finite_number(pct_dev):
            parts.append(f"pct_deviation={pct_dev}%")

        if sensor in anomaly_counts:
            parsed_anom = _parse_optional_nonneg_int(anomaly_counts.get(sensor))
            if parsed_anom is not None:
                parts.append(f"historical_anomalies={parsed_anom}")
            else:
                parts.append("historical_anomalies=unavailable")

        t_info = _as_dict(sensor_trends.get(sensor))
        if isinstance(t_info.get("direction"), str) and t_info["direction"].strip():
            parts.append(f"trend={t_info['direction'].strip()}")

        d_info = _as_dict(channel_dynamics.get(sensor))
        rate_obs = d_info.get("rate_per_observation")
        rate_hr = d_info.get("rate_per_hour")
        spacing = _as_dict(d_info.get("timestamp_spacing"))
        if _is_finite_number(rate_obs):
            if spacing.get("supports_time_rate") and _is_finite_number(rate_hr):
                parts.append(
                    f"rate={rate_obs:+.2f}{unit_suffix}/reading ({rate_hr:+.2f}{unit_suffix}/hr)"
                )
            else:
                parts.append(f"rate={rate_obs:+.2f}{unit_suffix}/reading")

        max_pos = d_info.get("maximum_positive_jump")
        max_drop = d_info.get("maximum_drop")
        if _is_finite_number(max_pos):
            parts.append(f"max_positive_jump={max_pos:+.2f}{unit_suffix}")
        if _is_finite_number(max_drop) and float(max_drop) > 0:
            parts.append(f"max_drop=-{float(max_drop):.2f}{unit_suffix}")

        p_info = _as_dict(sensor_persistence.get(sensor))
        if p_info:
            curr_s = _parse_optional_nonneg_int(p_info.get("current_consecutive_anomalies"))
            max_s = _parse_optional_nonneg_int(p_info.get("max_consecutive_anomalies"))
            curr_disp = str(curr_s) if curr_s is not None else "unavailable"
            max_disp = str(max_s) if max_s is not None else "unavailable"
            req_part = f" (threshold {required_count})" if required_count is not None else ""
            parts.append(f"consecutive_streak={curr_disp} current / {max_disp} max{req_part}")

        if parts:
            evidence.append(f"{label}: {'; '.join(parts)}.")

    if has_total_anomalies_key:
        count_disp = str(total_anomalies_parsed) if total_anomalies_parsed is not None else "unavailable"
        evidence.append(
            f"Historical fleet timeline for this motor: {count_disp} anomaly event(s); "
            f"persistence verdict={persistence_status}."
        )

    return evidence


def _build_conflicting_evidence(
    overall_status,
    reading_count,
    quality_meta,
    pers_meta,
    sensor_results,
    missing_expected_sensors,
    has_persistent_warning,
    persistent_sensors,
    recovered_persistent_sensors,
    worsening_sensors,
    improving_sensors,
    historical_anomaly_count,
):
    """Detect and preserve contradictory signals rather than silently discarding them."""
    conflicts = list(quality_meta.get("contradictions") or [])
    conflicts.extend(pers_meta.get("contradictions") or [])
    active_anomalous = [s for s, st in sensor_results.items() if st == "Anomaly Detected"]
    incomplete_sensors = [
        s for s, st in sensor_results.items() if st not in {"Normal Behaviour", "Anomaly Detected"}
    ]

    if reading_count is not None and reading_count < MIN_REQUIRED_READINGS and overall_status in {
        "Normal",
        "Warning",
        "Critical",
    }:
        conflicts.append(
            f"Historical reading count ({reading_count}) is below minimum {MIN_REQUIRED_READINGS} required "
            f"for baseline analysis, conflicting with reported status '{overall_status}'."
        )

    if not quality_meta["is_analysis_trusted"] and (
        active_anomalous or worsening_sensors or has_persistent_warning or overall_status in {"Critical", "Warning"}
    ):
        abnormal_list = ", ".join(active_anomalous or worsening_sensors or persistent_sensors or [overall_status])
        conflicts.append(
            f"Data quality is {quality_meta['quality_category'] or 'Untrusted'}, yet raw unverified signals "
            f"show abnormal behavior ({abnormal_list}). Verify sensor integrity before acting."
        )

    if missing_expected_sensors and (
        overall_status in {"Normal", "Warning", "Critical"} or active_anomalous
    ):
        conflicts.append(
            f"Expected sensor channel(s) missing ({', '.join(missing_expected_sensors)}), conflicting with "
            f"reported status '{overall_status}'."
        )

    if overall_status == "Insufficient Data" and (active_anomalous or worsening_sensors):
        conflicts.append(
            f"Incomplete channel coverage ({', '.join(incomplete_sensors + missing_expected_sensors) or 'missing channel'}) "
            f"prevents full classification while {', '.join(active_anomalous or worsening_sensors)} shows abnormal or worsening telemetry."
        )

    hist_cnt = historical_anomaly_count if historical_anomaly_count is not None else 0

    if overall_status == "Normal" and recovered_persistent_sensors:
        conflicts.append(
            f"Latest reading status is Normal, but earlier readings reached Persistent Warning on: "
            f"{', '.join(recovered_persistent_sensors)} (streak later reset/recovered)."
        )
    elif overall_status == "Normal" and has_persistent_warning:
        p_note = ", ".join(persistent_sensors) if persistent_sensors else "unspecified sensor(s)"
        conflicts.append(
            f"Latest reading status is Normal, while persistence remains flagged on {p_note}."
        )
    elif overall_status == "Normal" and (worsening_sensors or hist_cnt > 0):
        conflicts.append(
            f"Latest reading status is Normal, but history includes {hist_cnt} anomaly event(s) "
            f"and/or worsening trend(s) ({', '.join(worsening_sensors) or 'none'})."
        )

    if overall_status in {"Critical", "Warning"} and improving_sensors:
        conflicts.append(
            f"Improving trend observed on {', '.join(improving_sensors)}, while active overall status remains "
            f"{overall_status} (improving single-channel trend does not clear active alerts)."
        )

    # Always preserve recovered persistence alongside another active anomaly or non-Normal status
    if recovered_persistent_sensors and overall_status != "Normal":
        conflicts.append(
            f"Earlier persistent streak on {', '.join(recovered_persistent_sensors)} reset/recovered before or outside "
            "the latest reading while overall motor status remains non-Normal."
        )

    return conflicts


def _build_inspection_checklist(
    urgency,
    overall_status,
    reading_count,
    quality_meta,
    sensor_results,
    missing_expected_sensors,
    has_persistent_warning,
    persistent_sensors,
    recovered_persistent_sensors,
    worsening_sensors,
    channel_dynamics,
    required_count,
):
    """Generate pattern-based technician inspection steps framed strictly as checks to verify."""
    checklist = []
    needs_loto_note = False

    def _add_item(category, priority, check, trigger_reason):
        checklist.append(
            {
                "category": category,
                "priority": priority,
                "check": check,
                "trigger_reason": trigger_reason,
            }
        )

    active_anomalous = [s for s, st in sensor_results.items() if st == "Anomaly Detected"]
    zero_sensors = [s for s, st in sensor_results.items() if st == "Zero Baseline"]
    insufficient_sensors = [
        s for s, st in sensor_results.items()
        if st not in {"Normal Behaviour", "Anomaly Detected", "Zero Baseline"}
    ]
    insufficient_reading_count = (
        reading_count is not None and reading_count < MIN_REQUIRED_READINGS
    )

    # 1. Telemetry Verification first whenever untrusted / missing / incomplete / zero-baseline / < min readings
    if (
        not quality_meta["is_analysis_trusted"]
        or overall_status == "Insufficient Data"
        or missing_expected_sensors
        or insufficient_reading_count
        or zero_sensors
        or insufficient_sensors
    ):
        if not quality_meta["is_analysis_trusted"]:
            if quality_meta.get("quality_metadata_missing"):
                trust_label = "quality metadata unavailable"
            elif quality_meta["quality_category"]:
                trust_label = quality_meta["quality_category"]
            else:
                trust_label = "Untrusted"
            _add_item(
                "Telemetry Verification",
                "Required First",
                "Inspect raw sensor log entries, wiring continuity, and transmitter health before scheduling mechanical repairs.",
                f"Telemetry marked UNTRUSTED ({trust_label}). "
                + (
                    f"Raw unverified anomalies seen on {', '.join(active_anomalous)}."
                    if active_anomalous
                    else "Automated conclusions are blocked until valid readings and quality metadata are verified."
                ),
            )
        if missing_expected_sensors:
            _add_item(
                "Telemetry Verification",
                "Required First",
                f"Restore telemetry reporting for missing expected sensor channel(s): {', '.join(missing_expected_sensors)}.",
                f"Missing expected channel(s): {', '.join(missing_expected_sensors)}.",
            )
        if insufficient_reading_count:
            _add_item(
                "Telemetry Verification",
                "Required First",
                f"Collect at least {MIN_REQUIRED_READINGS} valid chronological readings per channel before relying on baseline comparisons.",
                f"Historical reading count is {reading_count} (minimum {MIN_REQUIRED_READINGS} required).",
            )
        if zero_sensors:
            _add_item(
                "Telemetry Verification",
                "Required First",
                f"Verify whether zero-valued prior baseline on {', '.join(zero_sensors)} reflects stopped equipment idle periods or sensor signal dropout.",
                f"Channel(s) reported Zero Baseline ({', '.join(zero_sensors)}).",
            )
        if insufficient_sensors or (
            overall_status == "Insufficient Data"
            and not missing_expected_sensors
            and not insufficient_reading_count
        ):
            _add_item(
                "Telemetry Verification",
                "Required First",
                "Collect additional valid readings across all channels and inspect acquisition intervals for missing or invalid entries.",
                f"Incomplete sensor coverage ({', '.join(insufficient_sensors) or overall_status}).",
            )
        if not checklist:
            _add_item(
                "Telemetry Verification",
                "Required First",
                "Verify telemetry completeness and formatting before making maintenance decisions.",
                "Telemetry failed completeness or trust validation.",
            )
        return checklist

    # 2. Combined Thermal + Vibration Abnormalities (e.g., Motor_02 persistent multi-channel)
    active_set = set(active_anomalous)
    if "temperature" in active_set and "vibration" in active_set:
        needs_loto_note = True
        pers_note = (
            f"Persistent anomalies on {', '.join(sorted(set(persistent_sensors) & {'temperature', 'vibration'}))} "
            f"(>= {required_count} consecutive readings)"
            if (set(persistent_sensors) & {"temperature", "vibration"})
            else "Simultaneous active temperature and vibration deviations"
        )
        _add_item(
            "Thermal & Mechanical Inspection",
            "High",
            "Inspect cooling airflow, fan cowl, and ventilation openings for obstruction, and verify winding/housing temperatures with a calibrated handheld instrument.",
            f"{pers_note} (thermal channel deviation).",
        )
        _add_item(
            "Mechanical & Vibration Inspection",
            "High",
            "Inspect rotor/shaft alignment, coupling condition, bearing lubrication status, and baseplate mounting bolts for looseness (without assuming part failure prior to physical check).",
            f"{pers_note} (vibration channel deviation).",
        )
    else:
        if "vibration" in active_set or "vibration" in worsening_sensors:
            needs_loto_note = True
            vib_dyn = _as_dict(channel_dynamics.get("vibration"))
            is_vib_pers = "vibration" in persistent_sensors
            trig = (
                f"Persistent vibration anomalies (>= {required_count} consecutive abnormal readings)."
                if is_vib_pers
                else (
                    f"Short-run vibration spike (max positive jump {vib_dyn.get('maximum_positive_jump')} mm/s)."
                    if _is_finite_number(vib_dyn.get("maximum_positive_jump"))
                    else "Active vibration deviation or worsening trend."
                )
            )
            _add_item(
                "Mechanical & Vibration Inspection",
                "High" if urgency in {URGENCY_URGENT_REVIEW, URGENCY_PRIORITY_INSPECTION} else "Standard",
                "Inspect rotor/fan balance, coupling hardware, base fasteners, bearing housing seating, and accelerometer mount security, and check for recent process load changes.",
                trig,
            )

        if "temperature" in active_set or "temperature" in worsening_sensors:
            needs_loto_note = True
            is_temp_pers = "temperature" in persistent_sensors
            _add_item(
                "Thermal & Cooling Inspection",
                "High" if urgency in {URGENCY_URGENT_REVIEW, URGENCY_PRIORITY_INSPECTION} else "Standard",
                "Inspect cooling fan operation, airflow clearance, heat-sink fin cleanliness, ambient temperature conditions, and sensor probe contact.",
                f"Persistent thermal drift (>= {required_count} consecutive readings)."
                if is_temp_pers
                else "Thermal deviation or worsening upward temperature trend.",
            )

    if "rpm" in active_set or "rpm" in worsening_sensors:
        needs_loto_note = True
        is_rpm_pers = "rpm" in persistent_sensors
        _add_item(
            "Speed & Drive Inspection",
            "High" if urgency in {URGENCY_URGENT_REVIEW, URGENCY_PRIORITY_INSPECTION} else "Standard",
            "Inspect drive/VFD speed reference, belt or coupling slip, driven equipment load fluctuations, and tachometer pickup alignment.",
            f"Persistent RPM anomalies (>= {required_count} consecutive abnormal readings)."
            if is_rpm_pers
            else "RPM deviation detected or worsening speed-drift magnitude.",
        )

    # Custom / unknown abnormal sensor channels (non-temperature/vibration/rpm)
    unknown_abnormal = sorted(
        (set(active_anomalous) | set(worsening_sensors)) - set(KNOWN_SENSORS)
    )
    if unknown_abnormal:
        needs_loto_note = True
        has_unknown_pers = bool(set(unknown_abnormal) & set(persistent_sensors))
        _add_item(
            "Auxiliary Channel Inspection",
            "High" if urgency in {URGENCY_URGENT_REVIEW, URGENCY_PRIORITY_INSPECTION} else "Standard",
            f"Inspect sensor calibration, physical operating conditions, and log history for auxiliary channel(s): {', '.join(unknown_abnormal)} (without assuming component failure).",
            f"Persistent anomalies (>= {required_count} consecutive readings threshold) on non-standard channel(s): {', '.join(unknown_abnormal)}."
            if has_unknown_pers
            else f"Abnormal or worsening telemetry on non-standard channel(s): {', '.join(unknown_abnormal)}.",
        )

    # 3. Persistent warning without per-sensor detail or uncovered active/recovered channel check
    covered_sensors = active_set | set(worsening_sensors) | set(recovered_persistent_sensors)
    uncovered_persistent = [s for s in persistent_sensors if s not in covered_sensors]
    if has_persistent_warning and (uncovered_persistent or not persistent_sensors):
        needs_loto_note = True
        pers_detail = (
            f"Persistent Warning flagged on {', '.join(uncovered_persistent)} (>= {required_count} consecutive readings threshold)."
            if uncovered_persistent
            else f"Persistent Warning flagged (>= {required_count} consecutive readings threshold) without per-sensor breakdown."
        )
        _add_item(
            "Persistent Anomaly Follow-Up",
            "High" if urgency == URGENCY_URGENT_REVIEW else "Standard",
            "Inspect motor operating conditions and recent telemetry logs across all channels to verify the source of flagged persistent anomalies.",
            pers_detail,
        )

    # 4. Recovered historical persistent streak follow-up
    if recovered_persistent_sensors:
        _add_item(
            "Historical Streak Follow-Up",
            "Standard",
            f"Verify operating load and maintenance shift logs during the earlier persistent anomaly window on {', '.join(recovered_persistent_sensors)} to check whether transient stress could recur.",
            f"Earlier persistent warning streak (>= {required_count} consecutive readings threshold) reset on {', '.join(recovered_persistent_sensors)}.",
        )

    # 5. Watchlist or fallback safety net so no non-routine decision has an empty checklist
    if urgency == URGENCY_ELEVATED_WATCHLIST and not checklist:
        if reading_count is None:
            _add_item(
                "Follow-Up Monitoring",
                "Standard",
                "Confirm reading history completeness across all channels and monitor during the next operating cycle before classifying as Routine Monitoring.",
                f"Historical reading count unavailable (minimum {MIN_REQUIRED_READINGS} valid readings not verified), or minor non-persistent/Fair quality caution.",
            )
        else:
            _add_item(
                "Follow-Up Monitoring",
                "Standard",
                "Verify periodic inspection logs and monitor the affected channel during the next operating cycle for any repeat deviations.",
                "Prior non-persistent historical anomaly or Fair data quality caution.",
            )

    if urgency != URGENCY_ROUTINE_MONITORING and not checklist:
        _add_item(
            "Supervisor Review",
            "Standard",
            "Verify latest telemetry logs and schedule technician review matching the assigned advisory urgency.",
            f"Decision urgency classified as {urgency}.",
        )

    # 6. Clean routine monitoring
    if urgency == URGENCY_ROUTINE_MONITORING and not checklist:
        _add_item(
            "Routine Operation",
            "Standard",
            "Continue scheduled periodic monitoring and routine visual/auditory operator checks under normal plant schedule.",
            "All channels within illustrative baseline variation with no concerning historical signals.",
        )

    if needs_loto_note:
        _add_item(
            "Technician Safety Reminder",
            "Required First",
            LOTO_SAFETY_REMINDER,
            "Close physical motor, cooling, coupling, or sensor inspection suggested above.",
        )
        checklist.insert(0, checklist.pop())

    return checklist


def _has_timestamp_integrity_failure(hist, data_quality, analysis):
    """Evaluate timestamp integrity across history, data_quality, and analysis.

    Fails closed on any explicit integrity failure flag, malformed timestamp_integrity
    entry, or missing integrity_passed when timestamp_integrity metadata is present
    and no authoritative source establishes integrity_passed is True.
    """
    containers = [
        _as_dict(hist),
        _as_dict(data_quality),
        _as_dict(_as_dict(analysis).get("data_quality")),
    ]
    present_dicts = []
    for container in containers:
        if "timestamp_integrity" not in container:
            continue
        raw_ti = container.get("timestamp_integrity")
        if not isinstance(raw_ti, dict) or not raw_ti:
            return True
        present_dicts.append(raw_ti)

    if not present_dicts:
        return False

    has_authoritative_pass = False
    for ti in present_dicts:
        if (
            ti.get("integrity_passed") is False
            or ti.get("latest_arrival_valid") is False
            or ti.get("all_invalid") is True
            or ti.get("has_ambiguous_tz") is True
            or ti.get("has_mixed_tz") is True
            or ti.get("invalid_source_timezone") is True
            or ti.get("latest_timestamp_conflicting") is True
        ):
            return True
        if ti.get("integrity_passed") is True:
            has_authoritative_pass = True

    return not has_authoritative_pass


def _build_maintenance_decision_impl(
    motor_analysis=None,
    history=None,
    trend_dynamics=None,
    persistence=None,
    sensor_metrics=None,
    priority_info=None,
    data_quality=None,
    service_records=None,
    require_recovery=None,
    expected_sensors=None,
    asset_type=None,
):
    """Internal implementation for deterministic maintenance decisions."""
    analysis = _as_dict(motor_analysis)
    hist = _as_dict(history)
    dyn = _as_dict(trend_dynamics)
    pers = _as_dict(persistence)
    metrics = _as_dict(sensor_metrics)
    prio = _as_dict(priority_info)
    dq_dict = _as_dict(data_quality)

    resolved_asset_type = (
        asset_type
        or analysis.get("asset_type")
        or dq_dict.get("asset_type")
    )
    resolved_expected_sensors = _resolve_expected_sensors(
        expected_sensors=expected_sensors,
        asset_type=resolved_asset_type,
    )

    motor_id = _resolve_motor_id(
        analysis, hist, dyn, pers, prio, asset_type=resolved_asset_type
    )
    overall_status, invalid_overall_status = _resolve_overall_status(analysis, prio)
    reading_count, _ = _resolve_reading_count(analysis, hist, dyn, pers, prio)
    sensor_results = _as_dict(analysis.get("sensor_results"))
    missing_expected_sensors = [s for s in resolved_expected_sensors if s not in sensor_results]
    quality_meta = _resolve_quality_metadata(
        analysis, prio, data_quality, require_recovery=require_recovery
    )
    dup_summary = _as_dict(hist.get("duplicate_summary"))
    if (
        _has_timestamp_integrity_failure(hist, data_quality, analysis)
        or dup_summary.get("latest_timestamp_conflicting") is True
    ):
        quality_meta["is_analysis_trusted"] = False
    any_drift_paused = bool(hist.get("any_drift_paused", False))

    anomaly_counts = _as_dict(hist.get("anomaly_counts_by_sensor"))
    has_total_anomalies_key = ("total_anomalies" in hist) or ("historical_anomaly_count" in prio)
    raw_total_anomalies = hist.get("total_anomalies", prio.get("historical_anomaly_count"))
    total_anomalies_parsed = _parse_optional_nonneg_int(raw_total_anomalies)

    sensor_trends = _as_dict(hist.get("sensor_trends"))
    worsening_sensors = [
        s for s, info in sensor_trends.items()
        if isinstance(info, dict) and info.get("direction") == "Worsening"
    ]
    improving_sensors = [
        s for s, info in sensor_trends.items()
        if isinstance(info, dict) and info.get("direction") == "Improving"
    ]
    if not worsening_sensors and isinstance(prio.get("worsening_sensors"), list):
        worsening_sensors = [str(s) for s in prio["worsening_sensors"] if isinstance(s, str)]
    if not improving_sensors and isinstance(prio.get("improving_sensors"), list):
        improving_sensors = [str(s) for s in prio["improving_sensors"] if isinstance(s, str)]

    channel_dynamics = _as_dict(dyn.get("channel_dynamics"))
    required_count = _resolve_required_persistence_count(pers)
    pers_meta = _resolve_persistence_metadata(pers, required_count)
    sensor_persistence = pers_meta["sensor_persistence"]
    persistent_sensors = pers_meta["persistent_sensors"]
    recovered_persistent_sensors = pers_meta["recovered_persistent_sensors"]
    has_persistent_warning = pers_meta["has_persistent_warning"]
    persistence_status = pers_meta["persistence_status"]
    has_persistence_metadata_issue = pers_meta["has_persistence_metadata_issue"]

    ordered_sensors = _extract_ordered_sensors(
        sensor_results, hist, dyn, pers, metrics, expected_sensors=resolved_expected_sensors
    )

    urgency, urgency_level, detected_pattern = _classify_urgency_and_pattern(
        overall_status=overall_status,
        invalid_overall_status=invalid_overall_status,
        sensor_results=sensor_results,
        missing_expected_sensors=missing_expected_sensors,
        reading_count=reading_count,
        quality_meta=quality_meta,
        has_persistent_warning=has_persistent_warning,
        has_persistence_metadata_issue=has_persistence_metadata_issue,
        persistent_sensors=persistent_sensors,
        recovered_persistent_sensors=recovered_persistent_sensors,
        worsening_sensors=worsening_sensors,
        historical_anomaly_count=total_anomalies_parsed,
        any_drift_paused=any_drift_paused,
    )

    conflicting_evidence = _build_conflicting_evidence(
        overall_status=overall_status,
        reading_count=reading_count,
        quality_meta=quality_meta,
        pers_meta=pers_meta,
        sensor_results=sensor_results,
        missing_expected_sensors=missing_expected_sensors,
        has_persistent_warning=has_persistent_warning,
        persistent_sensors=persistent_sensors,
        recovered_persistent_sensors=recovered_persistent_sensors,
        worsening_sensors=worsening_sensors,
        improving_sensors=improving_sensors,
        historical_anomaly_count=total_anomalies_parsed,
    )

    evidence = _build_evidence_lines(
        overall_status=overall_status,
        reading_count=reading_count,
        quality_meta=quality_meta,
        sensor_results=sensor_results,
        missing_expected_sensors=missing_expected_sensors,
        ordered_sensors=ordered_sensors,
        sensor_metrics=metrics,
        anomaly_counts=anomaly_counts,
        has_total_anomalies_key=has_total_anomalies_key,
        total_anomalies_parsed=total_anomalies_parsed,
        sensor_trends=sensor_trends,
        channel_dynamics=channel_dynamics,
        sensor_persistence=sensor_persistence,
        persistence_status=persistence_status,
        required_count=required_count,
    )

    # Accurate, trigger-specific deterministic reasoning
    reasoning = []
    if urgency == URGENCY_VERIFY_TELEMETRY:
        if not quality_meta["is_analysis_trusted"]:
            if quality_meta.get("quality_metadata_missing"):
                reasoning.append(
                    f"Urgency set to '{URGENCY_VERIFY_TELEMETRY}' because data-quality metadata "
                    "(quality score, category, and trust flag) was not supplied; telemetry cannot be "
                    "assumed trusted."
                )
            else:
                reasoning.append(
                    f"Urgency set to '{URGENCY_VERIFY_TELEMETRY}' because telemetry trust gate is False "
                    f"(quality category: {quality_meta['quality_category'] or 'Unavailable / Untrusted'})."
                )
        elif missing_expected_sensors:
            reasoning.append(
                f"Urgency set to '{URGENCY_VERIFY_TELEMETRY}' because expected sensor coverage is incomplete "
                f"(missing channels: {', '.join(missing_expected_sensors)})."
            )
        elif reading_count is not None and reading_count < MIN_REQUIRED_READINGS:
            reasoning.append(
                f"Urgency set to '{URGENCY_VERIFY_TELEMETRY}' because historical reading count is {reading_count} "
                f"(minimum {MIN_REQUIRED_READINGS} valid readings required for baseline comparison)."
            )
        else:
            reasoning.append(
                f"Urgency set to '{URGENCY_VERIFY_TELEMETRY}' because channel/baseline telemetry is incomplete "
                f"(overall status: {overall_status}; pattern: {detected_pattern})."
            )
    elif urgency == URGENCY_URGENT_REVIEW:
        if overall_status == "Critical" and has_persistent_warning:
            p_str = ", ".join(persistent_sensors) if persistent_sensors else "historical status"
            reasoning.append(
                f"Urgency set to '{URGENCY_URGENT_REVIEW}' because motor has Critical active multi-channel "
                f"anomalies combined with Persistent Warning (>= {required_count} consecutive threshold) on {p_str}."
            )
        elif overall_status == "Critical":
            reasoning.append(
                f"Urgency set to '{URGENCY_URGENT_REVIEW}' because active overall status is Critical "
                "(2 or more concurrent sensor anomalies)."
            )
        elif has_persistent_warning:
            p_str = ", ".join(persistent_sensors) if persistent_sensors else "historical records"
            reasoning.append(
                f"Urgency escalated to '{URGENCY_URGENT_REVIEW}' because active Warning status is reinforced "
                f"by Persistent Warning consecutive anomalies (>= {required_count} consecutive threshold) on {p_str}."
            )
        elif len(worsening_sensors) >= 2:
            reasoning.append(
                f"Urgency escalated to '{URGENCY_URGENT_REVIEW}' because active Warning status is reinforced "
                f"by worsening trends across multiple channels ({', '.join(worsening_sensors)})."
            )
        else:
            reasoning.append(
                f"Urgency escalated to '{URGENCY_URGENT_REVIEW}' because active Warning status is reinforced "
                f"by elevated historical anomaly frequency ({total_anomalies_parsed} events)."
            )
    elif urgency == URGENCY_PRIORITY_INSPECTION:
        if overall_status == "Warning":
            reasoning.append(
                f"Urgency set to '{URGENCY_PRIORITY_INSPECTION}' because active Warning telemetry shows "
                f"deviation without meeting persistent multi-reading escalation (>={required_count} consecutive)."
            )
        elif recovered_persistent_sensors:
            reasoning.append(
                f"Urgency set to '{URGENCY_PRIORITY_INSPECTION}' because although latest status is Normal, "
                f"recovered historical persistence (>= {required_count} consecutive threshold) was recorded on {', '.join(recovered_persistent_sensors)}."
            )
        elif has_persistent_warning:
            reasoning.append(
                f"Urgency set to '{URGENCY_PRIORITY_INSPECTION}' because although latest status is Normal, "
                f"a historical Persistent Warning flag (>= {required_count} consecutive threshold) requires inspection."
            )
        else:
            reasoning.append(
                f"Urgency set to '{URGENCY_PRIORITY_INSPECTION}' because although latest status is Normal, "
                f"worsening sensor trend(s) require verification on {', '.join(worsening_sensors)}."
            )
    elif urgency == URGENCY_ELEVATED_WATCHLIST:
        if has_persistence_metadata_issue and not (
            (total_anomalies_parsed is not None and total_anomalies_parsed >= 1)
            or quality_meta["quality_category"] == "Fair"
        ):
            reasoning.append(
                f"Urgency set to '{URGENCY_ELEVATED_WATCHLIST}' because latest readings are Normal, "
                "but contradictory or malformed persistence metadata must be verified before granting Routine Monitoring."
            )
        elif reading_count is None and not (
            (total_anomalies_parsed is not None and total_anomalies_parsed >= 1)
            or quality_meta["quality_category"] == "Fair"
        ):
            reasoning.append(
                f"Urgency set to '{URGENCY_ELEVATED_WATCHLIST}' because latest readings are Normal, "
                f"but historical reading count is unavailable so minimum {MIN_REQUIRED_READINGS} valid readings "
                "cannot be confirmed for Routine Monitoring."
            )
        elif reading_count is None:
            reasoning.append(
                f"Urgency set to '{URGENCY_ELEVATED_WATCHLIST}' because latest readings are Normal, with minor "
                "non-persistent historical anomalies or Fair data-quality cautions noted, and historical reading "
                f"count is unavailable (minimum {MIN_REQUIRED_READINGS} readings unverified)."
            )
        else:
            reasoning.append(
                f"Urgency set to '{URGENCY_ELEVATED_WATCHLIST}' because latest readings are Normal, with minor "
                "non-persistent historical anomalies or Fair data-quality cautions noted."
            )
    else:
        reasoning.append(
            f"Urgency set to '{URGENCY_ROUTINE_MONITORING}' because all channels are Normal, trusted, "
            f"supported by verified baseline count (>= {MIN_REQUIRED_READINGS} readings), non-worsening, "
            "and free of historical anomaly streaks."
        )

    if reading_count is None and urgency != URGENCY_ELEVATED_WATCHLIST:
        reasoning.append(
            f"Historical reading count is unavailable; minimum {MIN_REQUIRED_READINGS} valid readings could not be verified from history inputs."
        )
    if recovered_persistent_sensors and overall_status != "Normal":
        reasoning.append(
            f"Recovered historical persistence retained for audit visibility on: {', '.join(recovered_persistent_sensors)}."
        )
    if conflicting_evidence:
        reasoning.append(
            f"Detected {len(conflicting_evidence)} conflicting signal(s) preserved transparently without overriding evidence."
        )

    action_map = {
        URGENCY_VERIFY_TELEMETRY: (
            "Verify raw sensor telemetry, wiring, missing channels, reading counts, and zero-baseline records before making maintenance decisions."
        ),
        URGENCY_URGENT_REVIEW: (
            "Schedule prompt human engineering inspection of affected channels and review historical trends before continued operation."
        ),
        URGENCY_PRIORITY_INSPECTION: (
            "Schedule timely technician inspection of contributing sensor channels and verify physical operating conditions."
        ),
        URGENCY_ELEVATED_WATCHLIST: (
            "Keep motor under close scheduled watch and inspect logs during next routine maintenance check."
        ),
        URGENCY_ROUTINE_MONITORING: (
            "Continue routine scheduled monitoring with standard periodic human checks."
        ),
    }
    recommended_action = action_map[urgency]
    deterministic_summary = (
        f"{motor_id} is classified as '{urgency}' (observed overall status: {overall_status}; "
        f"persistence: {persistence_status}; pattern: {detected_pattern}). {reasoning[0]} {recommended_action}"
    )

    checklist = _build_inspection_checklist(
        urgency=urgency,
        overall_status=overall_status,
        reading_count=reading_count,
        quality_meta=quality_meta,
        sensor_results=sensor_results,
        missing_expected_sensors=missing_expected_sensors,
        has_persistent_warning=has_persistent_warning,
        persistent_sensors=persistent_sensors,
        recovered_persistent_sensors=recovered_persistent_sensors,
        worsening_sensors=worsening_sensors,
        channel_dynamics=channel_dynamics,
        required_count=required_count,
    )

    service_context = _build_default_service_context(service_records=service_records)

    result = {
        "motor_id": motor_id,
        "asset_id": motor_id,
        "overall_status": overall_status,
        "urgency": urgency,
        "urgency_level": urgency_level,
        "is_analysis_trusted": quality_meta["is_analysis_trusted"],
        "data_quality_score": quality_meta["quality_score"],
        "data_quality_category": quality_meta["quality_category"],
        "persistence_status": persistence_status,
        "persistent_sensors": persistent_sensors,
        "detected_pattern": detected_pattern,
        "recommended_action": recommended_action,
        "deterministic_summary": deterministic_summary,
        "evidence": evidence,
        "reasoning": reasoning,
        "conflicting_evidence": conflicting_evidence,
        "inspection_checklist": checklist,
        "service_context": service_context,
        "disclaimer": DECISION_DISCLAIMER,
    }
    if isinstance(resolved_asset_type, str) and resolved_asset_type.strip():
        result["asset_type"] = resolved_asset_type.strip().lower()
    if quality_meta.get("recovery") is not None:
        result["recovery"] = quality_meta["recovery"]
    return result


def build_maintenance_decision(
    motor_analysis=None,
    history=None,
    trend_dynamics=None,
    persistence=None,
    sensor_metrics=None,
    priority_info=None,
    data_quality=None,
    service_records=None,
    expected_sensors=None,
    asset_type=None,
):
    """Build a deterministic, evidence-linked maintenance decision recommendation.

    Enforces canonical recovery metadata validation on full quality reports and
    any supplied recovery payload. Never calls Gemini.
    """
    return _build_maintenance_decision_impl(
        motor_analysis=motor_analysis,
        history=history,
        trend_dynamics=trend_dynamics,
        persistence=persistence,
        sensor_metrics=sensor_metrics,
        priority_info=priority_info,
        data_quality=data_quality,
        service_records=service_records,
        require_recovery=True,
        expected_sensors=expected_sensors,
        asset_type=asset_type,
    )


def build_maintenance_decision_legacy_compat(
    motor_analysis=None,
    history=None,
    trend_dynamics=None,
    persistence=None,
    sensor_metrics=None,
    priority_info=None,
    data_quality=None,
    service_records=None,
    expected_sensors=None,
    asset_type=None,
):
    """Explicit legacy/test compatibility wrapper without recovery-contract enforcement.

    Must have zero production callers; retained solely for legacy unit tests that
    supply partial quality metadata mocks without a recovery dictionary.
    """
    return _build_maintenance_decision_impl(
        motor_analysis=motor_analysis,
        history=history,
        trend_dynamics=trend_dynamics,
        persistence=persistence,
        sensor_metrics=sensor_metrics,
        priority_info=priority_info,
        data_quality=data_quality,
        service_records=service_records,
        require_recovery=False,
        expected_sensors=expected_sensors,
        asset_type=asset_type,
    )


_CANONICAL_QUALITY_CATEGORIES = frozenset({"Good", "Fair", "Poor", "Insufficient Data"})
_CANONICAL_CHECKLIST_KEYS = frozenset({"category", "priority", "check", "trigger_reason"})


def validate_decision_payload(
    decision,
    expected_motor_id=None,
    fair_min_threshold=60.0,
    require_disclaimer=False,
    require_nonempty_rationale=False,
    require_nonempty_checklist=False,
):
    """Canonical structural, trust, identity, and nested-element validator for maintenance decisions.

    Returns (is_valid: bool, error_reason: str | None) without mutating decision.
    """
    if isinstance(fair_min_threshold, bool) or not isinstance(fair_min_threshold, (int, float)):
        return False, "invalid fair_min_threshold configuration (expected finite 0-100)"
    try:
        fair_min_val = float(fair_min_threshold)
    except (OverflowError, TypeError, ValueError):
        return False, "invalid fair_min_threshold configuration (expected finite 0-100)"
    if not math.isfinite(fair_min_val) or fair_min_val < 0.0 or fair_min_val > 100.0:
        return False, "invalid fair_min_threshold configuration (expected finite 0-100)"

    if not isinstance(decision, dict) or not decision:
        return False, "decision payload must be a non-empty dictionary"

    required_keys = [
        "motor_id",
        "overall_status",
        "urgency",
        "urgency_level",
        "is_analysis_trusted",
        "deterministic_summary",
        "recommended_action",
        "reasoning",
        "evidence",
        "conflicting_evidence",
        "inspection_checklist",
    ]
    if require_disclaimer:
        required_keys.append("disclaimer")

    missing = [k for k in required_keys if k not in decision]
    if missing:
        return False, f"missing required field(s): {', '.join(missing)}"

    for str_key in (
        "motor_id",
        "overall_status",
        "urgency",
        "deterministic_summary",
        "recommended_action",
    ):
        val = decision.get(str_key)
        if not isinstance(val, str) or not val.strip():
            return False, f"field '{str_key}' must be a non-empty string"

    if "disclaimer" in decision and decision["disclaimer"] is not None:
        if not isinstance(decision["disclaimer"], str) or not decision["disclaimer"].strip():
            return False, "field 'disclaimer' must be a non-empty string"
    elif require_disclaimer:
        return False, "field 'disclaimer' must be a non-empty string"

    if isinstance(expected_motor_id, str) and expected_motor_id.strip():
        if decision["motor_id"].strip() != expected_motor_id.strip():
            return False, "decision motor_id does not match target motor"

    urgency = decision["urgency"].strip()
    if urgency not in URGENCY_LEVEL_ORDER:
        return False, "unrecognized urgency value"

    urgency_level = decision.get("urgency_level")
    if isinstance(urgency_level, bool) or not isinstance(urgency_level, int):
        return False, "field 'urgency_level' must be an integer"
    if urgency_level != URGENCY_LEVEL_ORDER[urgency]:
        return False, f"contradictory urgency_level for urgency '{urgency}'"

    is_trusted = decision.get("is_analysis_trusted")
    if not isinstance(is_trusted, bool):
        return False, "field 'is_analysis_trusted' must be a boolean"

    q_score = decision.get("data_quality_score")
    if q_score is not None:
        if (
            isinstance(q_score, bool)
            or not isinstance(q_score, (int, float))
            or not math.isfinite(float(q_score))
            or float(q_score) < 0.0
            or float(q_score) > 100.0
        ):
            return False, "field 'data_quality_score' must be None or finite 0-100"
        q_score = float(q_score)

    q_cat = decision.get("data_quality_category")
    if q_cat is not None:
        if not isinstance(q_cat, str):
            return False, "field 'data_quality_category' must be None or a recognized category"
        q_cat_clean = q_cat.strip()
        if q_cat_clean not in _CANONICAL_QUALITY_CATEGORIES:
            return False, "unrecognized data_quality_category value"
        q_cat = q_cat_clean

    if is_trusted and (
        q_cat in ("Poor", "Insufficient Data")
        or (q_score is not None and q_score < fair_min_val)
    ):
        return False, "contradictory is_analysis_trusted=True with Poor/low quality metadata"

    if "recovery" in decision and decision["recovery"] is not None:
        rec_ok, rec_err = validate_recovery_metadata(decision["recovery"])
        if not rec_ok:
            return False, f"invalid decision recovery metadata: {rec_err}"
        rec_obj = decision["recovery"]
        if is_trusted and (
            not rec_obj["latest_observation_valid"]
            or not rec_obj["current_freshness_valid"]
            or (rec_obj["recovery_required_for_trust"] and not rec_obj["recovery_achieved"])
        ):
            return False, "contradictory is_analysis_trusted=True with invalid/unrecovered recovery metadata"

    for opt_str_key in ("persistence_status", "detected_pattern"):
        if opt_str_key in decision and decision[opt_str_key] is not None:
            if not isinstance(decision[opt_str_key], str) or not decision[opt_str_key].strip():
                return False, f"field '{opt_str_key}' must be a non-empty string when supplied"

    if "persistent_sensors" in decision and decision["persistent_sensors"] is not None:
        ps = decision["persistent_sensors"]
        if not isinstance(ps, list) or any(not isinstance(item, str) or not item.strip() for item in ps):
            return False, "field 'persistent_sensors' must be a list of non-empty strings"

    for list_key in ("reasoning", "evidence", "conflicting_evidence"):
        raw_list = decision.get(list_key)
        if not isinstance(raw_list, list):
            return False, f"field '{list_key}' must be a list of strings"
        if require_nonempty_rationale and list_key in ("reasoning", "evidence") and not raw_list:
            return False, f"field '{list_key}' must not be empty"
        for item in raw_list:
            if not isinstance(item, str) or not item.strip():
                return False, f"field '{list_key}' must contain non-empty strings only"

    raw_checklist = decision.get("inspection_checklist")
    if not isinstance(raw_checklist, list):
        return False, "field 'inspection_checklist' must be a list of step dicts"
    if require_nonempty_checklist and not raw_checklist:
        return False, "field 'inspection_checklist' must not be empty"
    for step in raw_checklist:
        if not isinstance(step, dict) or not _CANONICAL_CHECKLIST_KEYS.issubset(step.keys()):
            return False, "each inspection_checklist entry must be a dict with category, priority, check, trigger_reason"
        for req_k in _CANONICAL_CHECKLIST_KEYS:
            if not isinstance(step.get(req_k), str) or not step[req_k].strip():
                return False, f"inspection_checklist step field '{req_k}' must be a non-empty string"

    return True, None
