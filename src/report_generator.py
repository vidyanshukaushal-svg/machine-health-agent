"""PDF maintenance report generator for the Machine Health Intelligence Agent.

Builds downloadable in-memory PDF reports using ReportLab from already-computed
deterministic motor analyses, sensor metrics, and optional cached Gemini output.
"""

from datetime import datetime
import io
import math
import re
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.data_audit import build_audit_findings_table, generate_correction_suggestions
from src.data_quality import (
    DEFAULT_QUALITY_CONFIG,
    QUALITY_SETTINGS_DISCLAIMER,
    assess_fleet_data_quality,
)
from src.gemini_explainer import build_deterministic_fleet_summary, summarize_motor_metrics
from src.historical_monitoring import _prepare_motor_dataframe, analyze_motor_history
from src.maintenance_decision import (
    DECISION_DISCLAIMER,
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_LEVEL_ORDER,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    validate_decision_payload,
)
from src.maintenance_explainer import generate_maintenance_explanation
from src.maintenance_priority import rank_fleet_priorities
from src.motor_analysis import analyze_motor, analyze_motor_with_quality

STATUS_HEX_COLORS = {
    "Normal": "#10B981",
    "Warning": "#F59E0B",
    "Critical": "#EF4444",
    "Insufficient Data": "#64748B",
}

PRIORITY_HEX_COLORS = {
    "High Priority": "#EF4444",
    "Medium Priority": "#F59E0B",
    "Insufficient Data": "#64748B",
    "Routine Monitoring": "#10B981",
}

URGENCY_HEX_COLORS = {
    URGENCY_VERIFY_TELEMETRY: "#EF4444",
    URGENCY_URGENT_REVIEW: "#EF4444",
    URGENCY_PRIORITY_INSPECTION: "#F59E0B",
    URGENCY_ELEVATED_WATCHLIST: "#2563EB",
    URGENCY_ROUTINE_MONITORING: "#10B981",
}

_ALLOWED_PDF_QUALITY_CATEGORIES = frozenset({"Good", "Fair", "Poor", "Insufficient Data"})
_CHECKLIST_REQUIRED_KEYS = frozenset({"category", "priority", "check", "trigger_reason"})
_XML_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

CHANNEL_DEFS = [
    ("temperature", "Temperature", "°C", "avg_temperature", "max_temperature", None),
    ("vibration", "Vibration", "mm/s", "avg_vibration", "max_vibration", None),
    ("rpm", "RPM", "RPM", "avg_rpm", "max_rpm", "min_rpm"),
]


def _clean_pdf_text(value):
    """Strip XML-illegal ASCII control chars while keeping normal whitespace intact."""
    return _XML_CONTROL_CHARS_RE.sub("", str(value))


def _is_missing(value):
    """Return True if value is None, empty/whitespace string, non-finite float, or NaN."""
    if value is None:
        return True
    if isinstance(value, str):
        return not _clean_pdf_text(value).strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return not math.isfinite(float(value))
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return False


def _safe_text(value, default="N/A"):
    """Convert any value to XML-escaped text safe for ReportLab Paragraphs."""
    if _is_missing(value):
        fallback = _clean_pdf_text(default)
        return xml_escape(fallback if fallback.strip() else "N/A")
    cleaned = _clean_pdf_text(value)
    if not cleaned.strip():
        fallback = _clean_pdf_text(default)
        return xml_escape(fallback if fallback.strip() else "N/A")
    return xml_escape(cleaned)


def _format_value(value, unit=""):
    """Format a numeric or optional value cleanly with its engineering unit."""
    if _is_missing(value):
        return "N/A"
    return f"{value} {unit}".strip()


def _format_summary_stats(motor_stats, avg_key, max_key, min_key, unit):
    """Build a compact summary statistics string for a single sensor channel."""
    if not isinstance(motor_stats, dict) or not motor_stats:
        return "N/A"

    parts = []
    if not _is_missing(motor_stats.get(avg_key)):
        parts.append(f"Avg: {motor_stats[avg_key]} {unit}")
    if min_key and not _is_missing(motor_stats.get(min_key)):
        parts.append(f"Min: {motor_stats[min_key]} {unit}")
    if not _is_missing(motor_stats.get(max_key)):
        parts.append(f"Max: {motor_stats[max_key]} {unit}")

    return ", ".join(parts) if parts else "N/A"


def _build_report_styles():
    """Return shared ReportLab ParagraphStyles for motor and fleet PDF reports."""
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=styles["Heading1"],
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        ),
        "section": ParagraphStyle(
            "SectionHeader",
            parent=styles["Heading2"],
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=12,
            spaceAfter=6,
        ),
        "subsection": ParagraphStyle(
            "SubSectionHeader",
            parent=styles["Heading3"],
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#1E293B"),
        ),
        "disclaimer": ParagraphStyle(
            "DisclaimerStyle",
            parent=styles["Normal"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#334155"),
        ),
    }


def _build_disclaimer_box(disclaimer_style, custom_text=None):
    """Build a styled disclaimer box for simulated demonstration reports."""
    text = custom_text or (
        "<b>Disclaimer:</b> All sensor readings, percentage thresholds, rankings, and "
        "explanations in this report are based on simulated demonstration data for learning "
        "purposes only. This report is not a validated industrial safety limit or failure "
        "prediction and must not replace qualified engineering inspection."
    )
    box = Table([[Paragraph(text, disclaimer_style)]], colWidths=[7.2 * inch])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return box


DEFAULT_DATASET_LABEL = "Built-In Sample Data"


def _resolve_dataset_label(dataset_label=None):
    """Return a non-empty dataset provenance label for PDF metadata and notes."""
    if dataset_label is None:
        return DEFAULT_DATASET_LABEL
    text = str(dataset_label).strip()
    return text or DEFAULT_DATASET_LABEL


def _get_pdf_fair_min_threshold():
    """Return shared data-quality fair_min threshold safely without failing on config issues."""
    try:
        raw = DEFAULT_QUALITY_CONFIG.get("category_thresholds", {}).get("fair_min", 60.0)
        if not isinstance(raw, bool) and isinstance(raw, (int, float)):
            val = float(raw)
            if math.isfinite(val) and 0.0 <= val <= 100.0:
                return val
    except Exception:
        pass
    return 60.0


def _format_safe_decision_error(error_reason, max_chars=160):
    """Sanitize and bound a PDF decision validation error string safely."""
    if not isinstance(error_reason, str):
        return ""
    cleaned = " ".join(_clean_pdf_text(error_reason).split()).strip()
    if not cleaned:
        return ""
    if max_chars is not None and max_chars > 3 and len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return _safe_text(cleaned, default="")


def _validate_and_normalize_decision_for_pdf(decision, expected_motor_id=None):
    """Strictly validate an optional maintenance_decision dict for PDF rendering.

    Returns (normalized_dict_or_none, error_reason_or_none).
    Missing, malformed, or contradictory fields fail closed.
    """
    is_valid, err_reason = validate_decision_payload(
        decision,
        expected_motor_id=expected_motor_id,
        fair_min_threshold=_get_pdf_fair_min_threshold(),
    )
    if not is_valid:
        return None, err_reason

    cleaned_strs = {
        k: _clean_pdf_text(decision[k]).strip()
        for k in (
            "motor_id",
            "overall_status",
            "urgency",
            "deterministic_summary",
            "recommended_action",
        )
    }
    urgency = cleaned_strs["urgency"]
    urgency_level = decision["urgency_level"]
    is_trusted = decision["is_analysis_trusted"]
    q_score = float(decision["data_quality_score"]) if decision.get("data_quality_score") is not None else None
    q_cat = _clean_pdf_text(decision["data_quality_category"]).strip() if decision.get("data_quality_category") is not None else None

    persistence_status = decision.get("persistence_status")
    if persistence_status is not None:
        persistence_status = _clean_pdf_text(persistence_status).strip()
    persistent_sensors = [
        _clean_pdf_text(item).strip()
        for item in (decision.get("persistent_sensors") or [])
    ]
    detected_pattern = decision.get("detected_pattern")
    if detected_pattern is not None:
        detected_pattern = _clean_pdf_text(detected_pattern).strip()

    cleaned_lists = {}
    for list_key in ("reasoning", "evidence", "conflicting_evidence"):
        raw_list = decision.get(list_key)
        if not isinstance(raw_list, list):
            return None, f"field '{list_key}' must be a list of strings"
        items = []
        for entry in raw_list:
            if not isinstance(entry, str) or not _clean_pdf_text(entry).strip():
                return None, f"field '{list_key}' must contain non-empty strings"
            items.append(_clean_pdf_text(entry).strip())
        cleaned_lists[list_key] = items

    raw_checklist = decision.get("inspection_checklist")
    if not isinstance(raw_checklist, list):
        return None, "field 'inspection_checklist' must be a list of step dictionaries"
    cleaned_checklist = []
    for step in raw_checklist:
        if not isinstance(step, dict) or not _CHECKLIST_REQUIRED_KEYS.issubset(step.keys()):
            return None, "each inspection_checklist entry must be a dict with required fields"
        cleaned_step = {}
        for req_k in ("priority", "category", "check", "trigger_reason"):
            val = step.get(req_k)
            if not isinstance(val, str) or not _clean_pdf_text(val).strip():
                return None, f"inspection_checklist step field '{req_k}' must be a non-empty string"
            cleaned_step[req_k] = _clean_pdf_text(val).strip()
        cleaned_checklist.append(cleaned_step)

    disclaimer = decision.get("disclaimer")
    if disclaimer is not None:
        if not isinstance(disclaimer, str) or not _clean_pdf_text(disclaimer).strip():
            return None, "field 'disclaimer' must be a non-empty string when supplied"
        disclaimer = _clean_pdf_text(disclaimer).strip()
    else:
        disclaimer = DECISION_DISCLAIMER

    return {
        "motor_id": cleaned_strs["motor_id"],
        "overall_status": cleaned_strs["overall_status"],
        "urgency": urgency,
        "urgency_level": urgency_level,
        "is_analysis_trusted": is_trusted,
        "data_quality_score": q_score,
        "data_quality_category": q_cat,
        "persistence_status": persistence_status,
        "persistent_sensors": persistent_sensors,
        "detected_pattern": detected_pattern,
        "deterministic_summary": cleaned_strs["deterministic_summary"],
        "recommended_action": cleaned_strs["recommended_action"],
        "reasoning": cleaned_lists["reasoning"],
        "evidence": cleaned_lists["evidence"],
        "conflicting_evidence": cleaned_lists["conflicting_evidence"],
        "inspection_checklist": cleaned_checklist,
        "disclaimer": disclaimer,
    }, None


def generate_motor_report_pdf(
    motor_analysis,
    sensor_metrics=None,
    motor_stats=None,
    explanation_payload=None,
    generated_at=None,
    data_quality=None,
    dataset_label=DEFAULT_DATASET_LABEL,
    maintenance_decision=None,
    telemetry_metadata=None,
):
    """Generate a professional PDF maintenance report in memory and return PDF bytes."""
    if not isinstance(motor_analysis, dict):
        motor_analysis = {}

    effective_quality = (
        data_quality
        if isinstance(data_quality, dict)
        else motor_analysis.get("data_quality")
    )

    motor_name = str(motor_analysis.get("motor_name") or motor_analysis.get("motor_id") or "Unknown Motor")
    overall_status = str(motor_analysis.get("overall_status") or "Insufficient Data")
    sensor_results = motor_analysis.get("sensor_results")
    if not isinstance(sensor_results, dict):
        sensor_results = {}

    if not isinstance(sensor_metrics, dict):
        sensor_metrics = {}

    if motor_stats is not None and not isinstance(motor_stats, dict):
        if hasattr(motor_stats, "to_dict"):
            motor_stats = motor_stats.to_dict()
        else:
            motor_stats = {}

    # Reuse supplied explanation or fall back to deterministic rule-based explainer
    baseline = generate_maintenance_explanation(motor_analysis)
    active_explanation = (
        explanation_payload if isinstance(explanation_payload, dict) else baseline
    )
    decision_supplied = maintenance_decision is not None
    expected_motor = (
        motor_name
        if (motor_analysis.get("motor_name") or motor_analysis.get("motor_id"))
        else None
    )
    norm_decision, _decision_error = (
        _validate_and_normalize_decision_for_pdf(
            maintenance_decision, expected_motor_id=expected_motor
        )
        if decision_supplied
        else (None, None)
    )

    timestamp_str = (
        generated_at
        if isinstance(generated_at, str) and generated_at.strip()
        else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
        title=f"{motor_name} Maintenance Report",
        pageCompression=0,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )
    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerStyle",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
    )

    elements = []

    # 1. Title & Report Metadata
    resolved_label = _resolve_dataset_label(dataset_label)
    elements.append(
        Paragraph("Machine Health Intelligence — Maintenance Report", title_style)
    )
    elements.append(
        Paragraph(
            f"Generated: {_safe_text(timestamp_str)} | Dataset Source: {_safe_text(resolved_label)} | Simulated Thresholds",
            subtitle_style,
        )
    )
    if "reviewed" in resolved_label.lower():
        elements.append(
            Paragraph(
                "<i>Note: User-reviewed telemetry reflects approved data-quality cleaning only; "
                "it does not verify physical machine health improvement.</i>",
                body_style,
            )
        )

    status_color = colors.HexColor(
        STATUS_HEX_COLORS.get(overall_status, "#64748B")
    )
    meta_table = Table(
        [
            [
                Paragraph("<b>Motor ID</b>", table_cell_style),
                Paragraph(_safe_text(motor_name), table_cell_style),
                Paragraph("<b>Deterministic Overall Status</b>", table_cell_style),
                Paragraph(
                    f"<b><font color='#FFFFFF'>{_safe_text(overall_status)}</font></b>",
                    table_cell_style,
                ),
            ]
        ],
        colWidths=[1.1 * inch, 1.8 * inch, 2.2 * inch, 2.1 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (2, 0), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (3, 0), (3, 0), status_color),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(meta_table)

    # 1b. Data Quality & Reliability Gate (if supplied)
    if isinstance(effective_quality, dict):
        q_score = effective_quality.get("quality_score", "N/A")
        q_cat = effective_quality.get("quality_category", "Unknown")
        q_trusted = bool(effective_quality.get("is_analysis_trusted", True))
        q_trust_text = effective_quality.get("trust_summary", "")
        q_findings = effective_quality.get("findings") or []

        elements.append(Paragraph("Data Quality & Sensor Reliability", section_style))
        if not q_trusted:
            warn_box = Table(
                [
                    [
                        Paragraph(
                            f"<b>UNTRUSTED ANALYSIS WARNING ({_safe_text(q_cat)} — "
                            f"Score {_safe_text(q_score)}/100):</b> {_safe_text(q_trust_text)} "
                            "Deterministic health status is preserved for traceability only "
                            "and must not be relied upon without sensor verification.",
                            body_style,
                        )
                    ]
                ],
                colWidths=[7.2 * inch],
            )
            warn_box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                        ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#EF4444")),
                        ("TOPPADDING", (0, 0), (-1, -1), 8),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ]
                )
            )
            elements.append(warn_box)
        else:
            elements.append(
                Paragraph(
                    f"<b>Quality Score:</b> {_safe_text(q_score)}/100 "
                    f"({_safe_text(q_cat)}) &mdash; {_safe_text(q_trust_text)}",
                    body_style,
                )
            )
        for q_finding in q_findings[:5]:
            elements.append(Paragraph(f"&bull; {_safe_text(q_finding)}", body_style))

    # 1c. Deterministic Maintenance Decision (Authoritative Python Decision Section)
    elements.append(Paragraph("Deterministic Maintenance Decision", section_style))
    if norm_decision is not None:
        d_urg = norm_decision["urgency"]
        d_level = norm_decision["urgency_level"]
        d_status = norm_decision["overall_status"]
        d_trusted = norm_decision["is_analysis_trusted"]
        d_qscore = norm_decision.get("data_quality_score")
        d_qcat = norm_decision.get("data_quality_category")
        d_pers = norm_decision.get("persistence_status")
        d_psensors = norm_decision.get("persistent_sensors") or []
        d_pattern = norm_decision.get("detected_pattern")

        urg_color = colors.HexColor(URGENCY_HEX_COLORS.get(d_urg, "#64748B"))
        d_status_color = colors.HexColor(STATUS_HEX_COLORS.get(d_status, "#64748B"))
        pers_txt = d_pers or "N/A"
        if d_psensors:
            pers_txt = f"{pers_txt} ({', '.join(d_psensors)})"
        if d_qcat and d_qscore is not None:
            qual_txt = f"{d_qcat} ({d_qscore:.1f}/100)"
        elif d_qcat:
            qual_txt = d_qcat
        elif d_qscore is not None:
            qual_txt = f"{d_qscore:.1f}/100"
        else:
            qual_txt = "N/A"

        decision_meta = Table(
            [
                [
                    Paragraph("<b>Urgency</b>", table_cell_style),
                    Paragraph(
                        f"<b><font color='#FFFFFF'>{_safe_text(d_urg)} (Level {d_level}/5)</font></b>",
                        table_cell_style,
                    ),
                    Paragraph("<b>Maintenance Status</b>", table_cell_style),
                    Paragraph(
                        f"<b><font color='#FFFFFF'>{_safe_text(d_status)}</font></b>",
                        table_cell_style,
                    ),
                ],
                [
                    Paragraph("<b>Analysis Trust</b>", table_cell_style),
                    Paragraph(
                        _safe_text("Trusted" if d_trusted else "UNTRUSTED"),
                        table_cell_style,
                    ),
                    Paragraph("<b>Data Quality</b>", table_cell_style),
                    Paragraph(_safe_text(qual_txt), table_cell_style),
                ],
                [
                    Paragraph("<b>Persistence</b>", table_cell_style),
                    Paragraph(_safe_text(pers_txt), table_cell_style),
                    Paragraph("<b>Detected Pattern</b>", table_cell_style),
                    Paragraph(_safe_text(d_pattern or "N/A"), table_cell_style),
                ],
            ],
            colWidths=[1.25 * inch, 2.35 * inch, 1.45 * inch, 2.15 * inch],
        )
        decision_meta.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                    ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                    ("BACKGROUND", (1, 0), (1, 0), urg_color),
                    ("BACKGROUND", (3, 0), (3, 0), d_status_color),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(decision_meta)
        elements.append(Spacer(1, 6))

        if d_urg == URGENCY_VERIFY_TELEMETRY or not d_trusted:
            vt_msg = (
                "<b>VERIFY TELEMETRY FIRST:</b> Deterministic decision rules paused maintenance "
                "clearance until raw telemetry reliability, channel coverage, or historical continuity "
                "is verified. Do not treat this motor as healthy or cleared for operation."
                if d_urg == URGENCY_VERIFY_TELEMETRY
                else "<b>UNTRUSTED TELEMETRY DECISION:</b> Telemetry analysis is marked UNTRUSTED; "
                "verify sensor integrity before acting on this status."
            )
            vt_box = Table([[Paragraph(vt_msg, body_style)]], colWidths=[7.2 * inch])
            vt_box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                        ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#EF4444")),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ]
                )
            )
            elements.append(vt_box)
            elements.append(Spacer(1, 6))

        elements.append(
            Paragraph(
                f"<b>Deterministic Decision Explanation:</b> {_safe_text(norm_decision['deterministic_summary'])}",
                body_style,
            )
        )
        if norm_decision["reasoning"]:
            elements.append(Paragraph("<b>Decision Reasoning:</b>", body_style))
            for reason_item in norm_decision["reasoning"]:
                elements.append(Paragraph(f"&bull; {_safe_text(reason_item)}", body_style))

        elements.append(Paragraph("<b>Supporting Evidence:</b>", body_style))
        if norm_decision["evidence"]:
            for ev_item in norm_decision["evidence"]:
                elements.append(Paragraph(f"&bull; {_safe_text(ev_item)}", body_style))
        else:
            elements.append(
                Paragraph("No supporting evidence items supplied.", body_style)
            )

        if norm_decision["conflicting_evidence"]:
            elements.append(Paragraph("<b>Conflicting Evidence / Uncertainty:</b>", body_style))
            for conf_item in norm_decision["conflicting_evidence"]:
                elements.append(Paragraph(f"&bull; {_safe_text(conf_item)}", body_style))

        elements.append(Paragraph("<b>Inspection Checklist:</b>", body_style))
        if norm_decision["inspection_checklist"]:
            chk_rows = [
                [
                    Paragraph("<b>Priority</b>", table_cell_style),
                    Paragraph("<b>Category</b>", table_cell_style),
                    Paragraph("<b>Inspection Check</b>", table_cell_style),
                    Paragraph("<b>Trigger Reason</b>", table_cell_style),
                ]
            ]
            for step in norm_decision["inspection_checklist"]:
                chk_rows.append(
                    [
                        Paragraph(_safe_text(step["priority"]), table_cell_style),
                        Paragraph(_safe_text(step["category"]), table_cell_style),
                        Paragraph(_safe_text(step["check"]), table_cell_style),
                        Paragraph(_safe_text(step["trigger_reason"]), table_cell_style),
                    ]
                )
            chk_table = Table(
                chk_rows,
                colWidths=[1.1 * inch, 1.35 * inch, 2.75 * inch, 2.0 * inch],
            )
            chk_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            elements.append(chk_table)
        else:
            elements.append(
                Paragraph("No inspection checklist steps supplied.", body_style)
            )
    else:
        unavailable_msg = (
            "<b>Deterministic decision details unavailable &mdash; no authoritative "
            "maintenance decision or maintenance clearance is being asserted.</b>"
        )
        if decision_supplied:
            safe_reason = _format_safe_decision_error(_decision_error)
            unavailable_msg += (
                " Supplied decision payload failed structural or consistency validation"
                + (f" ({safe_reason})" if safe_reason else "")
                + "; manual engineering verification is required."
            )
        else:
            unavailable_msg += (
                " Authoritative decision object was not supplied by caller."
            )
        unavail_box = Table([[Paragraph(unavailable_msg, body_style)]], colWidths=[7.2 * inch])
        unavail_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2" if decision_supplied else "#FFFBEB")),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#EF4444" if decision_supplied else "#F59E0B")),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        elements.append(unavail_box)

    # 2. Sensor Summary & Historical Statistics Table
    elements.append(Paragraph("Sensor Telemetry & Historical Statistics", section_style))
    sensor_rows = [
        [
            Paragraph("<b>Channel</b>", table_cell_style),
            Paragraph("<b>Latest</b>", table_cell_style),
            Paragraph("<b>Prior Avg</b>", table_cell_style),
            Paragraph("<b>% Deviation</b>", table_cell_style),
            Paragraph("<b>Historical Stats</b>", table_cell_style),
            Paragraph("<b>Channel Status</b>", table_cell_style),
        ]
    ]

    for key, label, unit, avg_key, max_key, min_key in CHANNEL_DEFS:
        ch_metrics = sensor_metrics.get(key, {})
        if not isinstance(ch_metrics, dict):
            ch_metrics = {}
        latest_txt = _format_value(ch_metrics.get("latest"), unit)
        prior_txt = _format_value(ch_metrics.get("historical_avg"), unit)
        pct_val = ch_metrics.get("pct_deviation")
        pct_txt = f"{pct_val} %" if not _is_missing(pct_val) else "N/A"
        stats_txt = _format_summary_stats(
            motor_stats, avg_key, max_key, min_key, unit
        )
        ch_status = sensor_results.get(key, "Insufficient Data")

        sensor_rows.append(
            [
                Paragraph(_safe_text(label), table_cell_style),
                Paragraph(_safe_text(latest_txt), table_cell_style),
                Paragraph(_safe_text(prior_txt), table_cell_style),
                Paragraph(_safe_text(pct_txt), table_cell_style),
                Paragraph(_safe_text(stats_txt), table_cell_style),
                Paragraph(_safe_text(ch_status), table_cell_style),
            ]
        )

    sensor_table = Table(
        sensor_rows,
        colWidths=[
            0.95 * inch,
            0.9 * inch,
            0.9 * inch,
            0.9 * inch,
            2.25 * inch,
            1.3 * inch,
        ],
    )
    sensor_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(sensor_table)

    # 3. Detected Findings & Possible Causes to Investigate
    elements.append(Paragraph("Detected Anomalies & Normal Sensor Findings", section_style))
    for finding in baseline["findings"]:
        elements.append(Paragraph(f"&bull; {_safe_text(finding)}", body_style))

    if baseline["possible_causes_to_investigate"]:
        elements.append(Paragraph("Possible Causes to Investigate", section_style))
        for cause in baseline["possible_causes_to_investigate"]:
            elements.append(Paragraph(f"&bull; {_safe_text(cause)}", body_style))

    # 4. Maintenance Explanation (strictly separated advisory Gemini narrative vs deterministic fallback)
    raw_ai_text = (
        explanation_payload.get("ai_explanation")
        if isinstance(explanation_payload, dict)
        and explanation_payload.get("source") == "gemini"
        else None
    )
    clean_ai_text = (
        _clean_pdf_text(raw_ai_text).strip()
        if isinstance(raw_ai_text, str) and _clean_pdf_text(raw_ai_text).strip()
        else ""
    )
    quality_untrusted = isinstance(effective_quality, dict) and not effective_quality.get(
        "is_analysis_trusted", True
    )
    analysis_trusted_flag = motor_analysis.get("is_analysis_trusted") is not False
    gemini_provenance_valid = True
    if isinstance(explanation_payload, dict) and explanation_payload.get("source") == "gemini":
        if norm_decision is None:
            gemini_provenance_valid = False
        else:
            ai_motor = explanation_payload.get("motor_id")
            ai_urgency = explanation_payload.get("urgency")
            if (
                not isinstance(ai_motor, str)
                or not ai_motor.strip()
                or ai_motor.strip() != norm_decision["motor_id"]
                or not isinstance(ai_urgency, str)
                or not ai_urgency.strip()
                or ai_urgency.strip() != norm_decision["urgency"]
            ):
                gemini_provenance_valid = False

    allow_gemini_narrative = (
        norm_decision is not None
        and norm_decision["is_analysis_trusted"] is True
        and norm_decision["urgency"] != URGENCY_VERIFY_TELEMETRY
        and not quality_untrusted
        and analysis_trusted_flag
        and gemini_provenance_valid
        and bool(clean_ai_text)
    )

    if allow_gemini_narrative:
        raw_model_label = explanation_payload.get("model")
        model_label = (
            _clean_pdf_text(raw_model_label).strip()
            if isinstance(raw_model_label, str) and _clean_pdf_text(raw_model_label).strip()
            else "Gemini"
        )
        elements.append(Paragraph("AI Narrative — Advisory Only", section_style))
        advisory_rows = [
            [
                Paragraph(
                    f"<b>Source:</b> Gemini AI Maintenance Explanation (Model: {_safe_text(model_label)})",
                    table_cell_style,
                )
            ],
            [Paragraph(_safe_text(clean_ai_text), body_style)],
            [
                Paragraph(
                    "<i>Advisory summary generated by Gemini from the deterministic Python "
                    "decision. Gemini does not determine urgency, maintenance status, "
                    "telemetry trust, or recommended actions.</i>",
                    disclaimer_style,
                )
            ],
        ]
        advisory_box = Table(advisory_rows, colWidths=[7.2 * inch])
        advisory_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#3B82F6")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        elements.append(advisory_box)
        elements.append(Spacer(1, 6))
    else:
        elements.append(
            Paragraph(
                "Rule-Based Maintenance Explanation (Gemini Unavailable or Not Requested)",
                section_style,
            )
        )
        if norm_decision is None:
            safe_reason = _format_safe_decision_error(_decision_error)
            if decision_supplied:
                suppression_prefix = (
                    "Cached Gemini narrative was suppressed because the supplied maintenance decision failed validation"
                    if isinstance(explanation_payload, dict) and explanation_payload.get("source") == "gemini"
                    else "Supplied maintenance decision payload failed validation"
                )
            else:
                suppression_prefix = (
                    "Cached Gemini narrative was suppressed because an authoritative deterministic maintenance decision was not supplied"
                    if isinstance(explanation_payload, dict) and explanation_payload.get("source") == "gemini"
                    else "Authoritative deterministic maintenance decision was not supplied"
                )
            reason_suffix = f" ({safe_reason})" if safe_reason else ""
            elements.append(
                Paragraph(
                    f"<i>Note: {suppression_prefix}{reason_suffix}; no authoritative maintenance decision "
                    "or clearance is being asserted. Regenerate the deterministic decision before taking action.</i>",
                    body_style,
                )
            )
            summary_fallback = (
                "Authoritative decision summary unavailable (supplied decision failed validation). "
                if decision_supplied
                else "Authoritative decision summary unavailable (deterministic decision was not supplied). "
            ) + (
                "Single-point telemetry observations shown for traceability only—not an authoritative "
                "maintenance decision or clearance: " + " ".join(baseline["findings"])
            )
        else:
            if isinstance(explanation_payload, dict) and explanation_payload.get("source") == "gemini":
                elements.append(
                    Paragraph(
                        "<i>Note: Cached Gemini narrative was suppressed because an authoritative, "
                        "trusted deterministic decision (non-verification urgency) matching the current decision is required.</i>",
                        body_style,
                    )
                )
            elif (
                isinstance(explanation_payload, dict)
                and isinstance(explanation_payload.get("error"), str)
                and _clean_pdf_text(explanation_payload.get("error")).strip()
            ):
                elements.append(
                    Paragraph(
                        f"<i>Note: {_safe_text(explanation_payload.get('error'))}</i>",
                        body_style,
                    )
                )
            summary_fallback = norm_decision["deterministic_summary"]
        elements.append(Paragraph(_safe_text(summary_fallback), body_style))

    # 5. Recommended Maintenance Action
    elements.append(Paragraph("Recommended Maintenance Action", section_style))
    if norm_decision is not None:
        action_text = norm_decision["recommended_action"]
        if norm_decision["urgency"] == URGENCY_VERIFY_TELEMETRY or not norm_decision["is_analysis_trusted"] or quality_untrusted:
            action_bg = "#FEF2F2"
            action_border = "#EF4444"
        elif norm_decision["urgency"] in (URGENCY_URGENT_REVIEW, URGENCY_PRIORITY_INSPECTION):
            action_bg = "#FFFBEB"
            action_border = "#F59E0B"
        else:
            action_bg = "#ECFDF5"
            action_border = "#10B981"
    else:
        action_text = (
            "Deterministic decision details unavailable — no authoritative maintenance "
            "decision or maintenance clearance is being asserted. Verify raw telemetry "
            "and regenerate the deterministic decision before taking action."
        )
        action_bg = "#FEF2F2"
        action_border = "#EF4444"
    action_box = Table(
        [[Paragraph(f"<b>{_safe_text(action_text)}</b>", body_style)]],
        colWidths=[7.2 * inch],
    )
    action_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(action_bg)),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor(action_border)),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    elements.append(action_box)
    if norm_decision is None:
        elements.append(
            Paragraph(
                "<i>Note: Authoritative deterministic maintenance decision is unavailable or failed validation; "
                "regenerate the deterministic decision before taking maintenance action.</i>",
                body_style,
            )
        )
    elements.append(Spacer(1, 10))

    # 6. Simulated Data & Non-Validated Diagnosis Disclaimer
    disclaimer_text = (
        "<b>Disclaimer:</b> All sensor readings, percentage thresholds, and explanations in this "
        "report are based on simulated demonstration data for learning purposes only. This report "
        "is not a validated industrial diagnosis and must not replace qualified engineering inspection."
    )
    disclaimer_box = Table(
        [[Paragraph(disclaimer_text, disclaimer_style)]],
        colWidths=[7.2 * inch],
    )
    disclaimer_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    elements.append(disclaimer_box)

    if isinstance(telemetry_metadata, dict) and telemetry_metadata:
        elements.append(Spacer(1, 10))
        _append_telemetry_metadata_section(elements, telemetry_metadata, _build_report_styles())

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def build_fleet_report_data(
    df,
    stats_df=None,
    motor_analyses=None,
    priority_queue=None,
    fleet_summary_payload=None,
    generated_at=None,
    fleet_quality=None,
    dataset_label=DEFAULT_DATASET_LABEL,
):
    """Assemble deterministic fleet overview, priority queue, and per-motor details."""
    resolved_label = _resolve_dataset_label(dataset_label)
    timestamp_str = (
        generated_at
        if isinstance(generated_at, str) and generated_at.strip()
        else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        empty_counts = {"Normal": 0, "Warning": 0, "Critical": 0, "Insufficient Data": 0}
        empty_quality = (
            fleet_quality
            if isinstance(fleet_quality, dict)
            else assess_fleet_data_quality(df)
        )
        det_text, det_priorities = build_deterministic_fleet_summary(
            [], empty_counts, fleet_quality=empty_quality
        )
        summary = (
            fleet_summary_payload
            if isinstance(fleet_summary_payload, dict)
            else {
                "source": "fallback",
                "model": None,
                "summary_text": det_text,
                "recommended_priorities": det_priorities,
                "error": None,
            }
        )
        return {
            "generated_at": timestamp_str,
            "dataset_label": resolved_label,
            "latest_dataset_timestamp": "N/A",
            "total_motors": 0,
            "total_readings": 0,
            "status_counts": empty_counts,
            "fleet_quality": empty_quality,
            "priority_queue": [],
            "motor_details": [],
            "fleet_summary_payload": summary,
        }

    resolved_fleet_quality = (
        fleet_quality
        if isinstance(fleet_quality, dict)
        else assess_fleet_data_quality(df)
    )
    motor_quality_map = resolved_fleet_quality.get("motor_quality", {})

    queue = (
        priority_queue
        if isinstance(priority_queue, list)
        else rank_fleet_priorities(df, fleet_quality=resolved_fleet_quality)
    )

    latest_ts = "N/A"
    if "timestamp" in df.columns:
        parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce").dropna()
        if not parsed_ts.empty:
            latest_ts = parsed_ts.max().strftime("%Y-%m-%d %H:%M:%S")

    status_counts = {"Normal": 0, "Warning": 0, "Critical": 0, "Insufficient Data": 0}
    motor_details = []

    for priority_item in queue:
        motor_id = priority_item["motor_id"]
        motor_slice = df[df["motor_id"].astype(str) == str(motor_id)]
        motor_rows = _prepare_motor_dataframe(motor_slice)
        m_quality = motor_quality_map.get(str(motor_id))

        if isinstance(motor_analyses, dict) and motor_id in motor_analyses:
            motor_analysis = motor_analyses[motor_id]
        else:
            motor_analysis = analyze_motor_with_quality(
                motor_slice,
                motor_id=str(motor_id),
                print_report=False,
            )
            if isinstance(m_quality, dict):
                motor_analysis["data_quality"] = m_quality
                motor_analysis["quality_score"] = m_quality.get("quality_score")
                motor_analysis["quality_category"] = m_quality.get("quality_category")
                motor_analysis["is_analysis_trusted"] = bool(
                    m_quality.get("is_analysis_trusted", True)
                )
                motor_analysis["confidence_level"] = m_quality.get("confidence_level", "High")
                motor_analysis["trust_summary"] = m_quality.get("trust_summary", "")

        overall_status = motor_analysis.get("overall_status", "Insufficient Data")
        status_counts[overall_status] = status_counts.get(overall_status, 0) + 1

        motor_history = analyze_motor_history(motor_slice, motor_id)
        sensor_metrics = summarize_motor_metrics(motor_rows) if not motor_rows.empty else {}

        motor_stats = None
        if isinstance(stats_df, pd.DataFrame) and not stats_df.empty and "motor_id" in stats_df.columns:
            matched_stats = stats_df[stats_df["motor_id"].astype(str) == str(motor_id)]
            if not matched_stats.empty:
                motor_stats = matched_stats.iloc[0].to_dict()

        motor_details.append(
            {
                "motor_id": motor_id,
                "priority_item": priority_item,
                "motor_analysis": motor_analysis,
                "motor_history": motor_history,
                "motor_quality": m_quality,
                "sensor_metrics": sensor_metrics,
                "motor_stats": motor_stats,
                "baseline_explanation": generate_maintenance_explanation(motor_analysis),
            }
        )

    if isinstance(fleet_summary_payload, dict):
        active_summary = fleet_summary_payload
    else:
        det_text, det_priorities = build_deterministic_fleet_summary(
            queue, status_counts, fleet_quality=resolved_fleet_quality
        )
        active_summary = {
            "source": "fallback",
            "model": None,
            "summary_text": det_text,
            "recommended_priorities": det_priorities,
            "error": None,
        }

    return {
        "generated_at": timestamp_str,
        "dataset_label": resolved_label,
        "latest_dataset_timestamp": latest_ts,
        "total_motors": len(motor_details),
        "total_readings": len(df),
        "status_counts": status_counts,
        "fleet_quality": resolved_fleet_quality,
        "priority_queue": queue,
        "motor_details": motor_details,
        "fleet_summary_payload": active_summary,
    }


def generate_fleet_report_pdf(
    fleet_report_data,
    generated_at=None,
    dataset_label=None,
):
    """Generate a professional Fleet Maintenance Intelligence PDF and return bytes."""
    data = fleet_report_data if isinstance(fleet_report_data, dict) else {}
    resolved_label = _resolve_dataset_label(
        dataset_label if dataset_label is not None else data.get("dataset_label")
    )
    timestamp_str = (
        generated_at
        if isinstance(generated_at, str) and generated_at.strip()
        else str(data.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    latest_ts = str(data.get("latest_dataset_timestamp") or "N/A")
    total_motors = data.get("total_motors", 0)
    total_readings = data.get("total_readings", 0)
    status_counts = data.get("status_counts") or {}
    priority_queue = data.get("priority_queue") or []
    motor_details = data.get("motor_details") or []
    summary_payload = data.get("fleet_summary_payload") or {}

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
        title="Fleet Maintenance Intelligence Report",
        pageCompression=0,
    )

    styles = _build_report_styles()
    elements = []

    # 1. Header
    elements.append(
        Paragraph("Machine Health Intelligence — Fleet Maintenance Report", styles["title"])
    )
    elements.append(
        Paragraph(
            f"Generated: {_safe_text(timestamp_str)} | Dataset Source: {_safe_text(resolved_label)} | Latest Reading: {_safe_text(latest_ts)}",
            styles["subtitle"],
        )
    )
    if "reviewed" in resolved_label.lower():
        elements.append(
            Paragraph(
                "<i>Note: User-reviewed telemetry reflects human-approved data cleaning only "
                "and does not verify improved physical machine health.</i>",
                styles["body"],
            )
        )

    # 2. Fleet Health Overview
    elements.append(Paragraph("Fleet Health Overview", styles["section"]))
    overview_table = Table(
        [
            [
                Paragraph("<b>Total Motors</b>", styles["cell"]),
                Paragraph("<b>Total Readings</b>", styles["cell"]),
                Paragraph("<b><font color='#FFFFFF'>Normal</font></b>", styles["cell"]),
                Paragraph("<b><font color='#FFFFFF'>Warning</font></b>", styles["cell"]),
                Paragraph("<b><font color='#FFFFFF'>Critical</font></b>", styles["cell"]),
                Paragraph("<b><font color='#FFFFFF'>Insufficient Data</font></b>", styles["cell"]),
            ],
            [
                Paragraph(_safe_text(total_motors, "0"), styles["cell"]),
                Paragraph(_safe_text(total_readings, "0"), styles["cell"]),
                Paragraph(_safe_text(status_counts.get("Normal", 0), "0"), styles["cell"]),
                Paragraph(_safe_text(status_counts.get("Warning", 0), "0"), styles["cell"]),
                Paragraph(_safe_text(status_counts.get("Critical", 0), "0"), styles["cell"]),
                Paragraph(_safe_text(status_counts.get("Insufficient Data", 0), "0"), styles["cell"]),
            ],
        ],
        colWidths=[1.1 * inch, 1.15 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, 1.65 * inch],
    )
    overview_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (1, 0), colors.HexColor("#E2E8F0")),
                ("BACKGROUND", (2, 0), (2, 0), colors.HexColor(STATUS_HEX_COLORS["Normal"])),
                ("BACKGROUND", (3, 0), (3, 0), colors.HexColor(STATUS_HEX_COLORS["Warning"])),
                ("BACKGROUND", (4, 0), (4, 0), colors.HexColor(STATUS_HEX_COLORS["Critical"])),
                ("BACKGROUND", (5, 0), (5, 0), colors.HexColor(STATUS_HEX_COLORS["Insufficient Data"])),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(overview_table)

    # 2b. Fleet Data Quality & Sensor Reliability Overview
    fleet_quality = data.get("fleet_quality")
    if isinstance(fleet_quality, dict) and fleet_quality.get("summary_rows"):
        elements.append(Paragraph("Fleet Data Quality & Sensor Reliability", styles["section"]))
        untrusted_cnt = fleet_quality.get("untrusted_motor_count", 0)
        avg_q = fleet_quality.get("fleet_average_score", 0.0)
        if untrusted_cnt > 0:
            elements.append(
                Paragraph(
                    f"<b>WARNING:</b> {untrusted_cnt} motor(s) have untrusted telemetry "
                    f"(Fleet Avg Quality Score: {_safe_text(avg_q)}/100). Verify raw sensor data "
                    "before acting on untrusted health or priority classifications.",
                    styles["body"],
                )
            )
        else:
            elements.append(
                Paragraph(
                    f"Fleet Average Data Quality Score: <b>{_safe_text(avg_q)}/100</b> "
                    f"({_safe_text(fleet_quality.get('fleet_quality_category'))}). All motors passed reliability checks.",
                    styles["body"],
                )
            )
        q_rows = [
            [
                Paragraph("<b>Motor ID</b>", styles["cell"]),
                Paragraph("<b>Score</b>", styles["cell"]),
                Paragraph("<b>Quality</b>", styles["cell"]),
                Paragraph("<b>Trust</b>", styles["cell"]),
                Paragraph("<b>Missing</b>", styles["cell"]),
                Paragraph("<b>Invalid</b>", styles["cell"]),
                Paragraph("<b>Dup</b>", styles["cell"]),
                Paragraph("<b>Implaus</b>", styles["cell"]),
                Paragraph("<b>Spikes</b>", styles["cell"]),
                Paragraph("<b>Flat/Stale</b>", styles["cell"]),
            ]
        ]
        for row in fleet_quality.get("summary_rows", []):
            q_rows.append(
                [
                    Paragraph(_safe_text(row.get("Motor ID")), styles["cell"]),
                    Paragraph(_safe_text(row.get("Quality Score")), styles["cell"]),
                    Paragraph(_safe_text(row.get("Quality Category")), styles["cell"]),
                    Paragraph(_safe_text(row.get("Analysis Trust")), styles["cell"]),
                    Paragraph(_safe_text(row.get("Missing"), "0"), styles["cell"]),
                    Paragraph(_safe_text(row.get("Invalid"), "0"), styles["cell"]),
                    Paragraph(_safe_text(row.get("Duplicates"), "0"), styles["cell"]),
                    Paragraph(_safe_text(row.get("Implausible"), "0"), styles["cell"]),
                    Paragraph(_safe_text(row.get("Spikes"), "0"), styles["cell"]),
                    Paragraph(_safe_text(row.get("Flatline/Stale"), "0"), styles["cell"]),
                ]
            )
        q_table = Table(
            q_rows,
            colWidths=[0.85 * inch, 0.55 * inch, 0.9 * inch, 0.8 * inch, 0.65 * inch, 0.65 * inch, 0.55 * inch, 0.7 * inch, 0.65 * inch, 0.9 * inch],
        )
        q_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(q_table)

    # 3. Fleet-Level Summary (Gemini if cached, otherwise deterministic fallback)
    has_gemini = (
        summary_payload.get("source") == "gemini"
        and bool(str(summary_payload.get("summary_text") or "").strip())
    )
    if has_gemini:
        model_label = summary_payload.get("model") or "Gemini"
        elements.append(
            Paragraph(f"Gemini AI Fleet Summary ({_safe_text(model_label)})", styles["section"])
        )
    else:
        elements.append(
            Paragraph(
                "Deterministic Fleet Summary (Gemini Unavailable or Not Requested)",
                styles["section"],
            )
        )
        if summary_payload.get("error"):
            elements.append(
                Paragraph(f"<i>Note: {_safe_text(summary_payload.get('error'))}</i>", styles["body"])
            )

    summary_text = summary_payload.get("summary_text")
    if not summary_text:
        summary_text, _ = build_deterministic_fleet_summary(priority_queue, status_counts)
    elements.append(Paragraph(_safe_text(summary_text), styles["body"]))

    # 4. Recommended Inspection Priorities
    elements.append(Paragraph("Recommended Inspection Priorities", styles["section"]))
    rec_priorities = summary_payload.get("recommended_priorities") or []
    if not rec_priorities and priority_queue:
        _, rec_priorities = build_deterministic_fleet_summary(priority_queue, status_counts)
    if rec_priorities:
        for item in rec_priorities:
            elements.append(Paragraph(f"&bull; {_safe_text(item)}", styles["body"]))
    else:
        elements.append(Paragraph("No motor inspection priorities available.", styles["body"]))

    # 5. Ranked Maintenance Priority Queue Table
    elements.append(Paragraph("Ranked Maintenance Priority Queue", styles["section"]))
    if not priority_queue:
        elements.append(Paragraph("No motor priority records available.", styles["body"]))
    else:
        queue_rows = [
            [
                Paragraph("<b>Rank</b>", styles["cell"]),
                Paragraph("<b>Motor ID</b>", styles["cell"]),
                Paragraph("<b>Priority</b>", styles["cell"]),
                Paragraph("<b>Status</b>", styles["cell"]),
                Paragraph("<b>Active / Hist</b>", styles["cell"]),
                Paragraph("<b>Contributing Sensors</b>", styles["cell"]),
                Paragraph("<b>Recommended Action</b>", styles["cell"]),
            ]
        ]
        queue_styles = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]
        for row_num, item in enumerate(priority_queue, start=1):
            prio_cat = str(item.get("priority_category") or "Insufficient Data")
            prio_hex = PRIORITY_HEX_COLORS.get(prio_cat, "#64748B")
            queue_styles.append(("BACKGROUND", (2, row_num), (2, row_num), colors.HexColor(prio_hex)))
            contrib = ", ".join(item.get("contributing_sensors") or []) or "None"
            queue_rows.append(
                [
                    Paragraph(_safe_text(item.get("priority_rank", row_num)), styles["cell"]),
                    Paragraph(_safe_text(item.get("motor_id")), styles["cell"]),
                    Paragraph(f"<b><font color='#FFFFFF'>{_safe_text(prio_cat)}</font></b>", styles["cell"]),
                    Paragraph(_safe_text(item.get("overall_status")), styles["cell"]),
                    Paragraph(
                        _safe_text(f"{item.get('active_anomaly_count', 0)} / {item.get('historical_anomaly_count', 0)}"),
                        styles["cell"],
                    ),
                    Paragraph(_safe_text(contrib), styles["cell"]),
                    Paragraph(_safe_text(item.get("recommended_action")), styles["cell"]),
                ]
            )

        queue_table = Table(
            queue_rows,
            colWidths=[0.45 * inch, 0.8 * inch, 1.05 * inch, 0.85 * inch, 0.85 * inch, 1.15 * inch, 2.05 * inch],
        )
        queue_table.setStyle(TableStyle(queue_styles))
        elements.append(queue_table)

    # 6. Individual Motor Health, Sensor & Historical Analysis
    if motor_details:
        elements.append(Paragraph("Individual Motor Health & Historical Analysis", styles["section"]))
        for detail in motor_details:
            m_id = detail.get("motor_id", "Unknown Motor")
            prio_item = detail.get("priority_item") or {}
            m_analysis = detail.get("motor_analysis") or {}
            m_history = detail.get("motor_history") or {}
            s_metrics = detail.get("sensor_metrics") or {}
            m_stats = detail.get("motor_stats")
            baseline = detail.get("baseline_explanation") or generate_maintenance_explanation(m_analysis)

            m_quality = detail.get("motor_quality") or m_analysis.get("data_quality")
            trust_suffix = ""
            if isinstance(m_quality, dict):
                trust_label = "Trusted" if m_quality.get("is_analysis_trusted", True) else "UNTRUSTED"
                trust_suffix = (
                    f" | Quality: {m_quality.get('quality_score')}/100 "
                    f"({m_quality.get('quality_category')} / {trust_label})"
                )

            elements.append(
                Paragraph(
                    f"#{_safe_text(prio_item.get('priority_rank', '-'))} &mdash; "
                    f"{_safe_text(m_id)} | Priority: {_safe_text(prio_item.get('priority_category'))} | "
                    f"Status: {_safe_text(m_analysis.get('overall_status'))}{_safe_text(trust_suffix)}",
                    styles["subsection"],
                )
            )

            s_results = m_analysis.get("sensor_results") or {}
            s_trends = m_history.get("sensor_trends") or {}
            s_counts = m_history.get("anomaly_counts_by_sensor") or {}

            motor_rows = [
                [
                    Paragraph("<b>Channel</b>", styles["cell"]),
                    Paragraph("<b>Latest</b>", styles["cell"]),
                    Paragraph("<b>Prior Avg</b>", styles["cell"]),
                    Paragraph("<b>% Dev</b>", styles["cell"]),
                    Paragraph("<b>Summary Stats</b>", styles["cell"]),
                    Paragraph("<b>Status</b>", styles["cell"]),
                    Paragraph("<b>Trend / Anom</b>", styles["cell"]),
                ]
            ]
            for key, label, unit, avg_k, max_k, min_k in CHANNEL_DEFS:
                ch_m = s_metrics.get(key) if isinstance(s_metrics.get(key), dict) else {}
                pct_v = ch_m.get("pct_deviation")
                trend_dir = (s_trends.get(key) or {}).get("direction", "Insufficient Data")
                anom_cnt = s_counts.get(key, 0)
                motor_rows.append(
                    [
                        Paragraph(_safe_text(label), styles["cell"]),
                        Paragraph(_safe_text(_format_value(ch_m.get("latest"), unit)), styles["cell"]),
                        Paragraph(_safe_text(_format_value(ch_m.get("historical_avg"), unit)), styles["cell"]),
                        Paragraph(_safe_text(f"{pct_v} %" if not _is_missing(pct_v) else "N/A"), styles["cell"]),
                        Paragraph(_safe_text(_format_summary_stats(m_stats, avg_k, max_k, min_k, unit)), styles["cell"]),
                        Paragraph(_safe_text(s_results.get(key, "Insufficient Data")), styles["cell"]),
                        Paragraph(_safe_text(f"{trend_dir} ({anom_cnt})"), styles["cell"]),
                    ]
                )

            motor_table = Table(
                motor_rows,
                colWidths=[0.85 * inch, 0.75 * inch, 0.8 * inch, 0.65 * inch, 1.85 * inch, 1.1 * inch, 1.2 * inch],
            )
            motor_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            elements.append(motor_table)
            elements.append(Spacer(1, 4))

            for reason in prio_item.get("priority_reasons") or []:
                elements.append(Paragraph(f"&bull; {_safe_text(reason)}", styles["body"]))
            elements.append(
                Paragraph(
                    f"<b>Action:</b> {_safe_text(baseline.get('recommended_action'))}",
                    styles["body"],
                )
            )

    elements.append(Spacer(1, 10))
    elements.append(_build_disclaimer_box(styles["disclaimer"]))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def _safe_table_text(value, default="N/A", max_chars=220, chunk_len=20):
    """Wrap long unbroken tokens, truncate overly long text safely, and XML-escape."""
    if _is_missing(value):
        return xml_escape(str(default))
    raw_str = str(value).replace("\r", " ").replace("\n", " ").strip()
    if not raw_str:
        return xml_escape(str(default))

    # Break ultra-long space-free tokens (hashes, malformed strings) so tables never clip
    wrapped_tokens = []
    for token in raw_str.split(" "):
        if len(token) > chunk_len:
            wrapped_tokens.append(
                " ".join(token[i : i + chunk_len] for i in range(0, len(token), chunk_len))
            )
        else:
            wrapped_tokens.append(token)
    joined = " ".join(wrapped_tokens)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 3] + "..."
    return xml_escape(joined)


def build_audit_report_data(
    raw_df=None,
    metadata=None,
    fleet_quality=None,
    findings=None,
    suggestions=None,
    audit_trail=None,
    reviewed_fleet_quality=None,
    validation_result=None,
    generated_at=None,
    decision_log=None,
):
    """Assemble structured, immutable data for a Dirty Data Audit PDF report.

    Never mutates raw_df or reviewed_df, never applies corrections, and never
    triggers Gemini calls. Missing optional fields degrade cleanly to defaults.
    """
    timestamp_str = (
        generated_at
        if isinstance(generated_at, str) and generated_at.strip()
        else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    val_res = validation_result if isinstance(validation_result, dict) else {}
    resolved_meta = (
        dict(metadata)
        if isinstance(metadata, dict)
        else dict(val_res.get("metadata") or {})
    )
    resolved_raw_df = raw_df if isinstance(raw_df, pd.DataFrame) else val_res.get("raw_df")
    resolved_quality = (
        fleet_quality
        if isinstance(fleet_quality, dict)
        else val_res.get("fleet_quality")
    )
    if resolved_quality is None and isinstance(resolved_raw_df, pd.DataFrame) and not resolved_raw_df.empty:
        resolved_quality = assess_fleet_data_quality(resolved_raw_df)
    if not isinstance(resolved_quality, dict):
        resolved_quality = {
            "total_motors": 0,
            "trusted_motor_count": 0,
            "untrusted_motor_count": 0,
            "fleet_average_score": 0.0,
            "fleet_quality_category": "Insufficient Data",
            "motor_quality": {},
            "summary_rows": [],
            "settings_disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    is_valid_upload = bool(val_res.get("is_valid", True))
    validation_error = val_res.get("error")

    row_count = resolved_meta.get("row_count")
    if row_count is None and isinstance(resolved_raw_df, pd.DataFrame):
        row_count = len(resolved_raw_df)

    col_count = resolved_meta.get("column_count")
    if col_count is None and isinstance(resolved_raw_df, pd.DataFrame):
        col_count = len(resolved_raw_df.columns)

    clean_metadata = {
        "filename": resolved_meta.get("filename") or "Uploaded CSV (Unnamed)",
        "size_bytes": resolved_meta.get("size_bytes"),
        "row_count": row_count if row_count is not None else 0,
        "column_count": col_count if col_count is not None else 0,
        "columns": list(resolved_meta.get("columns") or (list(resolved_raw_df.columns) if isinstance(resolved_raw_df, pd.DataFrame) else [])),
        "file_sha256": resolved_meta.get("file_sha256") or "N/A",
    }

    if isinstance(findings, list):
        resolved_findings = list(findings)
    elif isinstance(resolved_raw_df, pd.DataFrame) and not resolved_raw_df.empty:
        resolved_findings = build_audit_findings_table(resolved_raw_df, resolved_quality)
    else:
        resolved_findings = []

    if isinstance(suggestions, list):
        resolved_suggestions = list(suggestions)
    elif isinstance(resolved_raw_df, pd.DataFrame) and not resolved_raw_df.empty:
        resolved_suggestions = generate_correction_suggestions(
            resolved_raw_df, resolved_quality, resolved_findings
        )
    else:
        resolved_suggestions = []

    resolved_trail = []
    for entry in (audit_trail if isinstance(audit_trail, list) else []):
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        item.setdefault("validation_status", "Not Recorded")
        item.setdefault("validation_warnings", [])
        item.setdefault(
            "confirmed_suspicious",
            item["validation_status"] == "Warning",
        )
        resolved_trail.append(item)

    resolved_decisions = [
        dict(item)
        for item in (decision_log if isinstance(decision_log, list) else [])
        if isinstance(item, dict)
    ]

    val_counts = {"Valid": 0, "Warning": 0, "Invalid": 0}
    confirmed_suspicious_cnt = 0
    for item in resolved_trail:
        v_stat = item.get("validation_status")
        if v_stat in val_counts:
            val_counts[v_stat] += 1
        if item.get("confirmed_suspicious") or v_stat == "Warning":
            confirmed_suspicious_cnt += 1
    for item in resolved_decisions:
        v_stat = item.get("validation_status")
        if v_stat in val_counts:
            val_counts[v_stat] += 1

    correction_validation_summary = {
        "valid_count": val_counts["Valid"],
        "warning_count": val_counts["Warning"],
        "invalid_count": val_counts["Invalid"],
        "confirmed_suspicious_count": confirmed_suspicious_cnt,
        "applied_count": len(resolved_trail),
        "rejected_count": sum(1 for d in resolved_decisions if d.get("user_decision") == "Rejected"),
        "deferred_count": sum(1 for d in resolved_decisions if d.get("user_decision") == "Deferred"),
    }

    # Map approved audit trail entries onto suggestions without modifying suggestions in-place
    approved_keys = {
        (entry.get("row_number"), entry.get("column"), entry.get("issue_type")): entry
        for entry in resolved_trail
    }
    decision_keys = {
        (entry.get("row_number"), entry.get("column"), entry.get("issue_type")): entry
        for entry in resolved_decisions
    }
    suggestion_rows = []
    for sug in resolved_suggestions:
        key = (sug.get("row_number"), sug.get("column"), sug.get("issue_type"))
        matched_entry = approved_keys.get(key)
        matched_dec = decision_keys.get(key)
        copy_sug = dict(sug)
        if matched_entry:
            copy_sug["approval_status"] = matched_entry.get("approval_status", "Approved by User")
            copy_sug["approved_value"] = matched_entry.get("approved_value")
            copy_sug["validation_status"] = matched_entry.get("validation_status", "Not Recorded")
        elif matched_dec:
            copy_sug["approval_status"] = matched_dec.get("user_decision", "Rejected")
            copy_sug["approved_value"] = None
            copy_sug["validation_status"] = matched_dec.get("validation_status", "Not Validated")
        else:
            copy_sug["approval_status"] = "Pending / Unmodified"
            copy_sug["approved_value"] = None
            copy_sug["validation_status"] = "Not Validated"
        suggestion_rows.append(copy_sug)

    issue_totals = {
        "missing_cells": 0,
        "invalid_cells": 0,
        "exact_duplicate_records": 0,
        "duplicate_timestamps": 0,
        "implausible_readings": 0,
        "sudden_spikes": 0,
        "suspected_flatlines": 0,
        "timestamp_gaps": 0,
        "freshness_stale": 0,
    }
    per_motor_quality = []
    for motor_id, m_rep in (resolved_quality.get("motor_quality") or {}).items():
        counts = m_rep.get("issue_counts") or {}
        for k in issue_totals:
            issue_totals[k] += int(counts.get(k, 0) or 0)
        per_motor_quality.append(
            {
                "motor_id": motor_id,
                "record_count": m_rep.get("record_count", 0),
                "quality_score": m_rep.get("quality_score", 0.0),
                "quality_category": m_rep.get("quality_category", "Insufficient Data"),
                "is_analysis_trusted": bool(m_rep.get("is_analysis_trusted", False)),
                "confidence_level": m_rep.get("confidence_level", "Untrusted"),
                "trust_summary": m_rep.get("trust_summary", ""),
                "issue_counts": dict(counts),
            }
        )

    before_avg = resolved_quality.get("fleet_average_score", 0.0)
    after_avg = (
        reviewed_fleet_quality.get("fleet_average_score")
        if isinstance(reviewed_fleet_quality, dict)
        else None
    )
    score_delta = (
        round(after_avg - before_avg, 2)
        if (before_avg is not None and after_avg is not None)
        else None
    )

    quality_comparison = {
        "before_average_score": before_avg,
        "before_category": resolved_quality.get("fleet_quality_category", "Insufficient Data"),
        "before_trusted_motors": resolved_quality.get("trusted_motor_count", 0),
        "before_untrusted_motors": resolved_quality.get("untrusted_motor_count", 0),
        "has_reviewed_comparison": isinstance(reviewed_fleet_quality, dict),
        "after_average_score": after_avg,
        "score_delta": score_delta,
        "after_category": (
            reviewed_fleet_quality.get("fleet_quality_category")
            if isinstance(reviewed_fleet_quality, dict)
            else None
        ),
        "after_trusted_motors": (
            reviewed_fleet_quality.get("trusted_motor_count")
            if isinstance(reviewed_fleet_quality, dict)
            else None
        ),
        "after_untrusted_motors": (
            reviewed_fleet_quality.get("untrusted_motor_count")
            if isinstance(reviewed_fleet_quality, dict)
            else None
        ),
    }

    return {
        "generated_at": timestamp_str,
        "dataset_metadata": clean_metadata,
        "validation": {
            "is_valid": is_valid_upload,
            "error": validation_error,
        },
        "fleet_quality": resolved_quality,
        "per_motor_quality": per_motor_quality,
        "issue_category_totals": issue_totals,
        "findings": resolved_findings,
        "suggestions": suggestion_rows,
        "audit_trail": resolved_trail,
        "decision_log": resolved_decisions,
        "correction_validation_summary": correction_validation_summary,
        "quality_comparison": quality_comparison,
        "disclaimer": QUALITY_SETTINGS_DISCLAIMER,
    }


def generate_audit_report_pdf(audit_report_data, generated_at=None):
    """Generate a professional Dirty Data Audit PDF report in memory (ReportLab)."""
    data = audit_report_data if isinstance(audit_report_data, dict) else build_audit_report_data()
    timestamp_str = (
        generated_at
        if isinstance(generated_at, str) and generated_at.strip()
        else str(data.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    meta = data.get("dataset_metadata") or {}
    validation = data.get("validation") or {}
    fleet_quality = data.get("fleet_quality") or {}
    issue_totals = data.get("issue_category_totals") or {}
    findings = data.get("findings") or []
    suggestions = data.get("suggestions") or []
    audit_trail = data.get("audit_trail") or []
    comparison = data.get("quality_comparison") or {}

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
        title="Dirty Data Audit & Recovery Report",
        pageCompression=0,
    )

    styles = _build_report_styles()
    elements = []

    # 1. Title & Dataset Metadata
    elements.append(
        Paragraph("Machine Health Intelligence &mdash; Dirty Data Audit Report", styles["title"])
    )
    elements.append(
        Paragraph(
            f"Generated: {_safe_text(timestamp_str)} | File: {_safe_table_text(meta.get('filename'), max_chars=80)}",
            styles["subtitle"],
        )
    )

    is_valid = bool(validation.get("is_valid", True))
    val_status_txt = "Valid CSV Structure" if is_valid else f"Validation Failed: {validation.get('error') or 'Unknown error'}"
    size_val = meta.get("size_bytes")
    size_txt = f"{size_val:,} bytes" if isinstance(size_val, (int, float)) and not _is_missing(size_val) else "N/A"

    meta_table = Table(
        [
            [
                Paragraph("<b>Uploaded File</b>", styles["cell"]),
                Paragraph(_safe_table_text(meta.get("filename"), max_chars=80), styles["cell"]),
                Paragraph("<b>Rows / Columns</b>", styles["cell"]),
                Paragraph(
                    f"{_safe_text(meta.get('row_count'), '0')} rows / {_safe_text(meta.get('column_count'), '0')} cols",
                    styles["cell"],
                ),
            ],
            [
                Paragraph("<b>File Size</b>", styles["cell"]),
                Paragraph(_safe_text(size_txt), styles["cell"]),
                Paragraph("<b>Validation Status</b>", styles["cell"]),
                Paragraph(_safe_table_text(val_status_txt, max_chars=120), styles["cell"]),
            ],
            [
                Paragraph("<b>SHA-256 Digest</b>", styles["cell"]),
                Paragraph(_safe_table_text(meta.get("file_sha256"), max_chars=96, chunk_len=24), styles["cell"]),
                Paragraph("<b>Raw Data Preserved</b>", styles["cell"]),
                Paragraph("Yes (audit is non-destructive)", styles["cell"]),
            ],
        ],
        colWidths=[1.15 * inch, 2.45 * inch, 1.3 * inch, 2.3 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(meta_table)

    # 2. Fleet Quality Overview & Untrusted Telemetry Warning
    elements.append(Paragraph("Fleet Data Quality Overview", styles["section"]))
    untrusted_cnt = int(fleet_quality.get("untrusted_motor_count", 0) or 0)
    if not is_valid or untrusted_cnt > 0:
        warn_msg = (
            f"Validation error blocked audit: {validation.get('error')}"
            if not is_valid
            else (
                f"{untrusted_cnt} motor(s) failed reliability checks (Poor or Insufficient Data). "
                "Data quality is kept separate from machine health; untrusted telemetry must NOT "
                "be treated as a reliable motor health diagnosis."
            )
        )
        warn_box = Table(
            [[Paragraph(f"<b>UNTRUSTED TELEMETRY WARNING:</b> {_safe_text(warn_msg)}", styles["body"])]],
            colWidths=[7.2 * inch],
        )
        warn_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF2F2")),
                    ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#EF4444")),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ]
            )
        )
        elements.append(warn_box)
        elements.append(Spacer(1, 6))

    overview_table = Table(
        [
            [
                Paragraph("<b>Total Motors</b>", styles["cell"]),
                Paragraph("<b>Fleet Avg Score</b>", styles["cell"]),
                Paragraph("<b>Fleet Quality</b>", styles["cell"]),
                Paragraph("<b>Trusted Motors</b>", styles["cell"]),
                Paragraph("<b>Untrusted Motors</b>", styles["cell"]),
                Paragraph("<b>Total Audit Findings</b>", styles["cell"]),
            ],
            [
                Paragraph(_safe_text(fleet_quality.get("total_motors"), "0"), styles["cell"]),
                Paragraph(f"{_safe_text(fleet_quality.get('fleet_average_score'), '0.0')}/100", styles["cell"]),
                Paragraph(_safe_table_text(fleet_quality.get("fleet_quality_category"), default="Insufficient Data"), styles["cell"]),
                Paragraph(_safe_text(fleet_quality.get("trusted_motor_count"), "0"), styles["cell"]),
                Paragraph(_safe_text(untrusted_cnt, "0"), styles["cell"]),
                Paragraph(_safe_text(len(findings), "0"), styles["cell"]),
            ],
        ],
        colWidths=[1.05 * inch, 1.2 * inch, 1.35 * inch, 1.15 * inch, 1.25 * inch, 1.2 * inch],
    )
    overview_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(overview_table)

    # 3. Issue Category Breakdown & Per-Motor Quality Scores
    elements.append(Paragraph("Issue Category Breakdown", styles["section"]))
    issue_labels = [
        ("Missing Cells", issue_totals.get("missing_cells", 0)),
        ("Invalid / Non-Numeric", issue_totals.get("invalid_cells", 0)),
        ("Exact Duplicate Records", issue_totals.get("exact_duplicate_records", 0)),
        ("Duplicate Timestamps", issue_totals.get("duplicate_timestamps", 0)),
        ("Implausible Readings", issue_totals.get("implausible_readings", 0)),
        ("Suspected Spikes", issue_totals.get("sudden_spikes", 0)),
        ("Suspected Flatlines", issue_totals.get("suspected_flatlines", 0)),
        ("Timestamp Gaps", issue_totals.get("timestamp_gaps", 0)),
        ("Stale Reference Alerts", issue_totals.get("freshness_stale", 0)),
    ]
    cat_rows = [
        [
            Paragraph("<b>Issue Category</b>", styles["cell"]),
            Paragraph("<b>Detected Count</b>", styles["cell"]),
            Paragraph("<b>Issue Category</b>", styles["cell"]),
            Paragraph("<b>Detected Count</b>", styles["cell"]),
        ]
    ]
    for idx in range(0, len(issue_labels), 2):
        left_k, left_v = issue_labels[idx]
        if idx + 1 < len(issue_labels):
            right_k, right_v = issue_labels[idx + 1]
        else:
            right_k, right_v = "", ""
        cat_rows.append(
            [
                Paragraph(_safe_text(left_k), styles["cell"]),
                Paragraph(_safe_text(left_v, "0"), styles["cell"]),
                Paragraph(_safe_text(right_k, ""), styles["cell"]),
                Paragraph(_safe_text(right_v, "") if right_k else "", styles["cell"]),
            ]
        )
    cat_table = Table(cat_rows, colWidths=[2.5 * inch, 1.1 * inch, 2.5 * inch, 1.1 * inch])
    cat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(cat_table)

    summary_rows = fleet_quality.get("summary_rows") or []
    if summary_rows:
        elements.append(Paragraph("Per-Motor Quality Scores & Trust Status", styles["subsection"]))
        pm_rows = [
            [
                Paragraph("<b>Motor ID</b>", styles["cell"]),
                Paragraph("<b>Records</b>", styles["cell"]),
                Paragraph("<b>Score</b>", styles["cell"]),
                Paragraph("<b>Category</b>", styles["cell"]),
                Paragraph("<b>Trust Status</b>", styles["cell"]),
                Paragraph("<b>Miss/Inv/Dup</b>", styles["cell"]),
                Paragraph("<b>Imp/Spk/Flat</b>", styles["cell"]),
            ]
        ]
        for r in summary_rows:
            pm_rows.append(
                [
                    Paragraph(_safe_table_text(r.get("Motor ID"), max_chars=40), styles["cell"]),
                    Paragraph(_safe_text(r.get("Records"), "0"), styles["cell"]),
                    Paragraph(_safe_text(r.get("Quality Score"), "0.0"), styles["cell"]),
                    Paragraph(_safe_table_text(r.get("Quality Category"), max_chars=30), styles["cell"]),
                    Paragraph(_safe_table_text(r.get("Analysis Trust"), max_chars=25), styles["cell"]),
                    Paragraph(
                        f"{_safe_text(r.get('Missing'), '0')}/{_safe_text(r.get('Invalid'), '0')}/{_safe_text(r.get('Duplicates'), '0')}",
                        styles["cell"],
                    ),
                    Paragraph(
                        f"{_safe_text(r.get('Implausible'), '0')}/{_safe_text(r.get('Spikes'), '0')}/{_safe_text(r.get('Flatline/Stale'), '0')}",
                        styles["cell"],
                    ),
                ]
            )
        pm_table = Table(
            pm_rows,
            colWidths=[1.15 * inch, 0.7 * inch, 0.7 * inch, 1.2 * inch, 1.0 * inch, 1.2 * inch, 1.25 * inch],
        )
        pm_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(pm_table)

    # 4. Before-and-After Quality Comparison
    elements.append(Paragraph("Before-and-After Quality Comparison", styles["section"]))
    if comparison.get("has_reviewed_comparison"):
        delta_val = comparison.get("score_delta")
        delta_txt = (
            f"{delta_val:+.2f}" if isinstance(delta_val, (int, float)) and not _is_missing(delta_val) else "N/A"
        )
        comp_table = Table(
            [
                [
                    Paragraph("<b>Stage</b>", styles["cell"]),
                    Paragraph("<b>Avg Quality Score</b>", styles["cell"]),
                    Paragraph("<b>Fleet Category</b>", styles["cell"]),
                    Paragraph("<b>Trusted / Untrusted</b>", styles["cell"]),
                    Paragraph("<b>Score Delta</b>", styles["cell"]),
                ],
                [
                    Paragraph("Initial Raw Upload", styles["cell"]),
                    Paragraph(f"{_safe_text(comparison.get('before_average_score'), '0.0')}/100", styles["cell"]),
                    Paragraph(_safe_table_text(comparison.get("before_category")), styles["cell"]),
                    Paragraph(
                        f"{_safe_text(comparison.get('before_trusted_motors'), '0')} / {_safe_text(comparison.get('before_untrusted_motors'), '0')}",
                        styles["cell"],
                    ),
                    Paragraph("Baseline", styles["cell"]),
                ],
                [
                    Paragraph("User-Reviewed Working Copy", styles["cell"]),
                    Paragraph(f"{_safe_text(comparison.get('after_average_score'), '0.0')}/100", styles["cell"]),
                    Paragraph(_safe_table_text(comparison.get("after_category")), styles["cell"]),
                    Paragraph(
                        f"{_safe_text(comparison.get('after_trusted_motors'), '0')} / {_safe_text(comparison.get('after_untrusted_motors'), '0')}",
                        styles["cell"],
                    ),
                    Paragraph(_safe_text(delta_txt), styles["cell"]),
                ],
            ],
            colWidths=[2.1 * inch, 1.3 * inch, 1.3 * inch, 1.4 * inch, 1.1 * inch],
        )
        comp_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#ECFDF5")]),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(comp_table)
        elements.append(
            Paragraph(
                "<i>Note: Quality score improvements reflect data-cleaning actions only and do not "
                "establish improved physical machine health.</i>",
                styles["body"],
            )
        )
    else:
        elements.append(
            Paragraph(
                f"Initial Fleet Average Quality Score: <b>{_safe_text(comparison.get('before_average_score'), '0.0')}/100</b> "
                f"({_safe_table_text(comparison.get('before_category'))}). No reviewed copy comparison available yet.",
                styles["body"],
            )
        )

    # 5. Detailed Audit Findings (with Original Row Numbers)
    elements.append(Paragraph("Detailed Audit Findings", styles["section"]))
    if not findings:
        elements.append(Paragraph("No data quality issues detected in the audited dataset.", styles["body"]))
    else:
        max_pdf_findings = 120
        displayed_findings = findings[:max_pdf_findings]
        if len(findings) > max_pdf_findings:
            elements.append(
                Paragraph(
                    f"<i>Showing first {max_pdf_findings} of {len(findings)} findings. "
                    "Export the Audit Findings CSV for the complete row-level log.</i>",
                    styles["body"],
                )
            )
        f_rows = [
            [
                Paragraph("<b>Row #</b>", styles["cell"]),
                Paragraph("<b>Motor ID</b>", styles["cell"]),
                Paragraph("<b>Timestamp</b>", styles["cell"]),
                Paragraph("<b>Column</b>", styles["cell"]),
                Paragraph("<b>Issue Type</b>", styles["cell"]),
                Paragraph("<b>Raw Value</b>", styles["cell"]),
                Paragraph("<b>Details</b>", styles["cell"]),
            ]
        ]
        for item in displayed_findings:
            f_rows.append(
                [
                    Paragraph(_safe_text(item.get("row_number"), "-"), styles["cell"]),
                    Paragraph(_safe_table_text(item.get("motor_id"), max_chars=36), styles["cell"]),
                    Paragraph(_safe_table_text(item.get("timestamp"), default="(None)", max_chars=30), styles["cell"]),
                    Paragraph(_safe_table_text(item.get("column"), max_chars=24), styles["cell"]),
                    Paragraph(_safe_table_text(item.get("issue_type"), max_chars=30), styles["cell"]),
                    Paragraph(_safe_table_text(item.get("raw_value"), default="(Empty)", max_chars=45, chunk_len=15), styles["cell"]),
                    Paragraph(_safe_table_text(item.get("details"), max_chars=140, chunk_len=20), styles["cell"]),
                ]
            )
        f_table = Table(
            f_rows,
            colWidths=[0.48 * inch, 0.85 * inch, 1.05 * inch, 0.72 * inch, 0.95 * inch, 1.0 * inch, 2.15 * inch],
            repeatRows=1,
        )
        f_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(f_table)

    # 6. Correction Review, Validation Outcomes & Approved Audit Trail
    elements.append(Paragraph("Correction Review & Approval History", styles["section"]))
    decision_log = data.get("decision_log") or []
    val_summary = data.get("correction_validation_summary") or {}
    approved_count = len(audit_trail)
    pending_count = max(0, len(suggestions) - approved_count - len(decision_log))
    elements.append(
        Paragraph(
            f"Proposed Items / Manual Reviews: <b>{len(suggestions)}</b> | "
            f"Applied Corrections: <b>{approved_count}</b> | "
            f"Rejected / Deferred: <b>{len(decision_log)}</b> | "
            f"Pending / Unmodified: <b>{pending_count}</b>",
            styles["body"],
        )
    )
    elements.append(
        Paragraph(
            f"<b>Validation Summary:</b> Valid={_safe_text(val_summary.get('valid_count', 0), '0')} | "
            f"Warning={_safe_text(val_summary.get('warning_count', 0), '0')} | "
            f"Invalid={_safe_text(val_summary.get('invalid_count', 0), '0')} | "
            f"Confirmed Suspicious Corrections={_safe_text(val_summary.get('confirmed_suspicious_count', 0), '0')}",
            styles["body"],
        )
    )

    if not audit_trail:
        elements.append(
            Paragraph(
                "No user-approved corrections have been applied. Original uploaded raw telemetry remains completely unmodified.",
                styles["body"],
            )
        )
    else:
        max_pdf_trail = 100
        displayed_trail = audit_trail[:max_pdf_trail]
        t_rows = [
            [
                Paragraph("<b>Audit ID / Row</b>", styles["cell"]),
                Paragraph("<b>Motor / Col</b>", styles["cell"]),
                Paragraph("<b>Orig &rarr; Approved</b>", styles["cell"]),
                Paragraph("<b>Validation Outcome</b>", styles["cell"]),
                Paragraph("<b>Score Impact</b>", styles["cell"]),
                Paragraph("<b>Contextual Findings & Note</b>", styles["cell"]),
            ]
        ]
        for entry in displayed_trail:
            v_stat = str(entry.get("validation_status") or "Not Recorded")
            is_susp_confirmed = bool(entry.get("confirmed_suspicious")) or v_stat == "Warning"
            val_label = (
                "Warning (Confirmed Suspicious Value)"
                if is_susp_confirmed
                else v_stat
            )

            s_before = entry.get("quality_score_before")
            s_after = entry.get("quality_score_after")
            s_delta = entry.get("quality_score_delta")
            if (
                isinstance(s_before, (int, float))
                and isinstance(s_after, (int, float))
                and not _is_missing(s_before)
                and not _is_missing(s_after)
            ):
                d_txt = (
                    f" ({s_delta:+.2f})"
                    if isinstance(s_delta, (int, float)) and not _is_missing(s_delta)
                    else ""
                )
                impact_txt = f"{s_before} -> {s_after}{d_txt}"
            else:
                impact_txt = "N/A"

            warn_list = [str(w) for w in (entry.get("validation_warnings") or []) if not _is_missing(w)]
            note_txt = str(entry.get("note") or "").strip()
            findings_parts = list(warn_list)
            if note_txt:
                findings_parts.append(f"Note: {note_txt}")
            findings_txt = " | ".join(findings_parts) if findings_parts else "No warnings"

            orig_v = _safe_table_text(entry.get("original_value"), default="(Empty)", max_chars=28, chunk_len=14)
            appr_v = _safe_table_text(entry.get("approved_value"), max_chars=28, chunk_len=14)

            t_rows.append(
                [
                    Paragraph(
                        f"{_safe_table_text(entry.get('audit_id'), max_chars=16)}<br/>Row #{_safe_text(entry.get('row_number'), '-')}",
                        styles["cell"],
                    ),
                    Paragraph(
                        f"{_safe_table_text(entry.get('motor_id'), max_chars=24)}<br/>{_safe_table_text(entry.get('column'), max_chars=20)}",
                        styles["cell"],
                    ),
                    Paragraph(f"{orig_v} &rarr; {appr_v}", styles["cell"]),
                    Paragraph(_safe_table_text(val_label, max_chars=50), styles["cell"]),
                    Paragraph(_safe_table_text(impact_txt, max_chars=40), styles["cell"]),
                    Paragraph(_safe_table_text(findings_txt, max_chars=160, chunk_len=20), styles["cell"]),
                ]
            )
        t_table = Table(
            t_rows,
            colWidths=[0.85 * inch, 0.9 * inch, 1.15 * inch, 1.15 * inch, 0.95 * inch, 2.2 * inch],
            repeatRows=1,
        )
        t_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(t_table)

    # 7. Separate Rejected / Deferred Decisions Section
    elements.append(Paragraph("Rejected / Deferred Decisions (Not Applied)", styles["section"]))
    if not decision_log:
        elements.append(
            Paragraph(
                "No rejected or deferred decisions were recorded.",
                styles["body"],
            )
        )
    else:
        elements.append(
            Paragraph(
                "The items below were explicitly rejected or deferred by the reviewer and "
                "never modified either raw_df or reviewed_df.",
                styles["body"],
            )
        )
        d_rows = [
            [
                Paragraph("<b>ID / Row</b>", styles["cell"]),
                Paragraph("<b>Motor / Col</b>", styles["cell"]),
                Paragraph("<b>Decision</b>", styles["cell"]),
                Paragraph("<b>Candidate</b>", styles["cell"]),
                Paragraph("<b>Validation</b>", styles["cell"]),
                Paragraph("<b>Warnings / Note</b>", styles["cell"]),
            ]
        ]
        for dec in decision_log[:100]:
            w_list = [str(w) for w in (dec.get("validation_warnings") or []) if not _is_missing(w)]
            d_note = str(dec.get("note") or "").strip()
            combined = list(w_list)
            if d_note:
                combined.append(f"Note: {d_note}")
            d_txt = " | ".join(combined) if combined else "No warnings"
            d_rows.append(
                [
                    Paragraph(
                        f"{_safe_table_text(dec.get('decision_id'), max_chars=16)}<br/>Row #{_safe_text(dec.get('row_number'), '-')}",
                        styles["cell"],
                    ),
                    Paragraph(
                        f"{_safe_table_text(dec.get('motor_id'), max_chars=24)}<br/>{_safe_table_text(dec.get('column'), max_chars=20)}",
                        styles["cell"],
                    ),
                    Paragraph(_safe_table_text(dec.get("user_decision"), max_chars=20), styles["cell"]),
                    Paragraph(_safe_table_text(dec.get("candidate_value"), default="(None)", max_chars=30), styles["cell"]),
                    Paragraph(_safe_table_text(dec.get("validation_status"), default="Not Validated", max_chars=28), styles["cell"]),
                    Paragraph(_safe_table_text(d_txt, max_chars=160, chunk_len=20), styles["cell"]),
                ]
            )
        d_table = Table(
            d_rows,
            colWidths=[0.85 * inch, 0.9 * inch, 0.85 * inch, 0.95 * inch, 1.0 * inch, 2.65 * inch],
            repeatRows=1,
        )
        d_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FEF2F2")]),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(d_table)

    elements.append(Spacer(1, 10))
    disclaimer_text = (
        f"<b>Disclaimer:</b> {_safe_text(data.get('disclaimer') or QUALITY_SETTINGS_DISCLAIMER)} "
        "This audit report reflects user-uploaded CSV inspection and approved changes only; "
        "improved data quality scores reflect data cleaning decisions and do NOT establish "
        "improved physical machine health or validated industrial failure diagnoses."
    )
    elements.append(_build_disclaimer_box(styles["disclaimer"], custom_text=disclaimer_text))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


# ---------------------------------------------------------------------------
# Phase 2D: Individual Pump & Factory Intelligence PDF Reports
# ---------------------------------------------------------------------------

_FACTORY_URGENCY_TIERS = (
    URGENCY_VERIFY_TELEMETRY,
    URGENCY_URGENT_REVIEW,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_ROUTINE_MONITORING,
)


def _format_report_num(value, decimals=2):
    """Format finite numeric values cleanly without fabricating missing numbers."""
    if value is None or isinstance(value, bool):
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return "N/A"
    if not math.isfinite(num):
        return "N/A"
    return f"{num:.{decimals}f}"


def _draw_report_page_chrome(header_label, report_date_str):
    """Return ReportLab onFirstPage/onLaterPages callback drawing header and footer."""
    safe_header = _clean_pdf_text(header_label or "Industrial AI Factory Intelligence Platform")[:90]
    safe_date = _clean_pdf_text(report_date_str or "")[:40]

    def _draw(canvas, doc):
        canvas.saveState()
        width, height = letter
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(40, height - 24, safe_header)
        canvas.drawRightString(width - 40, height - 24, safe_date)
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(40, height - 28, width - 40, height - 28)

        canvas.line(40, 28, width - 40, 28)
        canvas.drawString(
            40,
            17,
            "Industrial AI Factory Intelligence Platform · Simulated Telemetry Notice",
        )
        canvas.drawRightString(width - 40, 17, f"Page {doc.page}")
        canvas.restoreState()

    return _draw


def _style_standard_table(table, header_bg="#E2E8F0", stripe_bg="#F8FAFC"):
    """Apply consistent borders, padding, and alternating row backgrounds to a Table."""
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(stripe_bg)]),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _make_notice_box(text_html, body_style, bg_hex="#FEF2F2", border_hex="#DC2626"):
    """Render an emphasized callout box for untrusted telemetry or fail-closed notices."""
    tbl = Table(
        [[Paragraph(text_html, body_style)]],
        colWidths=[7.3 * inch],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg_hex)),
                ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor(border_hex)),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _append_telemetry_metadata_section(elements, telemetry_metadata, styles):
    """Append optional multi-source provenance & integrity section when supplied."""
    if not isinstance(telemetry_metadata, dict) or not telemetry_metadata:
        return

    elements.append(Paragraph("Section G — Telemetry Provenance & Multi-Source Integrity", styles["section"]))
    prov_list = telemetry_metadata.get("provenances") or []
    proto_list = telemetry_metadata.get("protocols") or []
    endpoints = telemetry_metadata.get("endpoints") or []
    sim_status = telemetry_metadata.get("simulation_status", "Unknown")

    rows = [
        [
            Paragraph("<b>Attribute</b>", styles["cell"]),
            Paragraph("<b>Verified Telemetry Metadata</b>", styles["cell"]),
        ],
        [
            Paragraph("Source Provenance", styles["cell"]),
            Paragraph(xml_escape(_safe_table_text(", ".join(str(x) for x in prov_list), default="Unknown")), styles["cell"]),
        ],
        [
            Paragraph("Protocol & Endpoint (Redacted)", styles["cell"]),
            Paragraph(
                xml_escape(
                    _safe_table_text(
                        f"Protocols: {', '.join(str(x) for x in proto_list) or 'N/A'} | "
                        f"Endpoints: {', '.join(str(x) for x in endpoints) or 'N/A'}",
                        max_chars=260,
                    )
                ),
                styles["cell"],
            ),
        ],
        [
            Paragraph("Simulation Status", styles["cell"]),
            Paragraph(xml_escape(_safe_text(sim_status)), styles["cell"]),
        ],
        [
            Paragraph("Unit Verification", styles["cell"]),
            Paragraph(xml_escape(_safe_text(telemetry_metadata.get("unit_verification"))), styles["cell"]),
        ],
        [
            Paragraph("Timestamp Alignment", styles["cell"]),
            Paragraph(xml_escape(_safe_text(telemetry_metadata.get("timestamp_alignment"))), styles["cell"]),
        ],
        [
            Paragraph("Data Completeness", styles["cell"]),
            Paragraph(xml_escape(_safe_text(telemetry_metadata.get("data_completeness"))), styles["cell"]),
        ],
        [
            Paragraph("Duplicates & Conflicts", styles["cell"]),
            Paragraph(
                xml_escape(
                    _safe_table_text(
                        f"Duplicates={telemetry_metadata.get('duplicate_count', 0)}, "
                        f"Conflicts={telemetry_metadata.get('conflict_count', 0)}, "
                        f"Ambiguous={telemetry_metadata.get('ambiguous_count', 0)}",
                        max_chars=220,
                    )
                ),
                styles["cell"],
            ),
        ],
        [
            Paragraph("Eligibility & Snapshot Approval", styles["cell"]),
            Paragraph(
                xml_escape(
                    _safe_table_text(
                        f"Eligibility={_safe_text(telemetry_metadata.get('analysis_eligibility'))} | "
                        f"Approval={_safe_text(telemetry_metadata.get('approval_status'))} | "
                        f"Snapshot={_safe_text(telemetry_metadata.get('snapshot_hash'))}",
                        max_chars=260,
                    )
                ),
                styles["cell"],
            ),
        ],
        [
            Paragraph("Maintenance-Decision Trust", styles["cell"]),
            Paragraph(xml_escape(_safe_text(telemetry_metadata.get("maintenance_decision_trust"))), styles["cell"]),
        ],
    ]
    tbl = Table(rows, colWidths=[2.1 * inch, 5.2 * inch], repeatRows=1)
    _style_standard_table(tbl)
    elements.append(tbl)


def build_pump_report_data(pump_analysis, dataset_label=None, generated_at=None, telemetry_metadata=None):
    """Normalize a single pump_analysis payload into a structured report dictionary."""
    from src.asset_registry import PUMP_SPEC

    pa = pump_analysis if isinstance(pump_analysis, dict) else {}
    raw_pid = pa.get("pump_id") or pa.get("asset_id")
    pump_id = str(raw_pid).strip() if isinstance(raw_pid, str) and raw_pid.strip() else "Unknown Pump"
    asset_type = str(pa.get("asset_type") or PUMP_SPEC.asset_type).strip() or "pump"

    dq = pa.get("data_quality") if isinstance(pa.get("data_quality"), dict) else {}
    ts_integrity = (
        pa.get("timestamp_integrity")
        if isinstance(pa.get("timestamp_integrity"), dict)
        else (dq.get("timestamp_integrity") if isinstance(dq.get("timestamp_integrity"), dict) else {})
    )
    recovery = dq.get("recovery") if isinstance(dq.get("recovery"), dict) else {}
    stats = pa.get("statistics") if isinstance(pa.get("statistics"), dict) else {}
    sensor_results = pa.get("sensor_results") if isinstance(pa.get("sensor_results"), dict) else {}
    trend_results = pa.get("trend_results") if isinstance(pa.get("trend_results"), dict) else {}
    persistence = pa.get("persistence_results") if isinstance(pa.get("persistence_results"), dict) else {}

    validated_dec, dec_error = _validate_and_normalize_decision_for_pdf(
        pa.get("maintenance_decision"),
        expected_motor_id=pump_id if pump_id != "Unknown Pump" else None,
    )
    is_trusted = bool(dq.get("is_analysis_trusted", False)) and validated_dec is not None and bool(
        validated_dec.get("is_analysis_trusted", False)
    )

    if validated_dec is None:
        decision_block = {
            "urgency": URGENCY_VERIFY_TELEMETRY,
            "priority": "Verify Telemetry",
            "confidence_level": "Low",
            "deterministic_summary": (
                "Telemetry or decision validation failed; Verify Telemetry First before acting on equipment condition."
            ),
            "recommended_action": (
                "Inspect sensor timestamps, missing/invalid values, and recovery metadata before maintenance action."
            ),
            "validation_error": dec_error or "Maintenance decision payload missing or invalid.",
            "validated": False,
        }
    else:
        decision_block = {
            **validated_dec,
            "validation_error": None,
            "validated": True,
        }

    report_dt = (
        _safe_text(generated_at)
        if generated_at
        else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    return {
        "pump_id": pump_id,
        "asset_id": pump_id,
        "asset_type": asset_type,
        "asset_display_type": PUMP_SPEC.display_name,
        "dataset_label": _resolve_dataset_label(dataset_label or "Built-in Simulated Pump Dataset"),
        "generated_at": report_dt,
        "overall_status": _safe_text(pa.get("overall_status"), default="Insufficient Data"),
        "sensor_results": sensor_results,
        "statistics": stats,
        "trend_results": trend_results,
        "persistence_results": persistence,
        "data_quality": dq,
        "timestamp_integrity": ts_integrity,
        "recovery": recovery,
        "is_analysis_trusted": is_trusted,
        "decision": decision_block,
        "telemetry_metadata": dict(telemetry_metadata) if isinstance(telemetry_metadata, dict) else None,
        "disclaimer": _safe_text(
            pa.get("disclaimer"),
            default=(
                f"{QUALITY_SETTINGS_DISCLAIMER} {DECISION_DISCLAIMER} "
                "Pump thresholds and telemetry in this report are simulated for engineering demonstration."
            ),
        ),
    }


def generate_pump_report_pdf(pump_analysis, dataset_label=None, generated_at=None, telemetry_metadata=None):
    """Generate an in-memory PDF report for a single Industrial Pump."""
    data = build_pump_report_data(
        pump_analysis,
        dataset_label=dataset_label,
        generated_at=generated_at,
        telemetry_metadata=telemetry_metadata,
    )
    styles = _build_report_styles()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
        title=f"Industrial Pump Health Report - {data['pump_id']}",
        pageCompression=0,
    )

    elements = []
    # Section A: Report Identification & Disclaimer
    elements.append(Paragraph("Industrial Pump Health & Telemetry Report", styles["title"]))
    elements.append(
        Paragraph(
            f"Asset: <b>{xml_escape(_safe_text(data['pump_id']))}</b> "
            f"({xml_escape(_safe_text(data['asset_display_type']))} / asset_type={xml_escape(_safe_text(data['asset_type']))}) "
            f"· Dataset: {xml_escape(_safe_text(data['dataset_label']))} "
            f"· Generated: {xml_escape(_safe_text(data['generated_at']))}",
            styles["subtitle"],
        )
    )
    elements.append(
        _build_disclaimer_box(
            styles["disclaimer"],
            custom_text=f"<b>Simulation & Decision Notice:</b> {xml_escape(data['disclaimer'])}",
        )
    )
    elements.append(Spacer(1, 8))

    # Section B: Executive Summary
    elements.append(Paragraph("Section B — Executive Summary", styles["section"]))
    dq = data["data_quality"]
    dec = data["decision"]
    trust_label = "Trusted" if data["is_analysis_trusted"] else "UNTRUSTED (Verify Telemetry First)"
    exec_rows = [
        [
            Paragraph("<b>Metric</b>", styles["cell"]),
            Paragraph("<b>Value</b>", styles["cell"]),
            Paragraph("<b>Details</b>", styles["cell"]),
        ],
        [
            Paragraph("Pump Identifier", styles["cell"]),
            Paragraph(xml_escape(_safe_text(data["pump_id"])), styles["cell"]),
            Paragraph(f"asset_type: {xml_escape(_safe_text(data['asset_type']))}", styles["cell"]),
        ],
        [
            Paragraph("Equipment Condition", styles["cell"]),
            Paragraph(xml_escape(_safe_text(data["overall_status"])), styles["cell"]),
            Paragraph("Derived from pump channel threshold & trend analysis.", styles["cell"]),
        ],
        [
            Paragraph("Telemetry Trust", styles["cell"]),
            Paragraph(xml_escape(trust_label), styles["cell"]),
            Paragraph(xml_escape(_safe_table_text(dq.get("trust_summary"), default="No trust summary provided.")), styles["cell"]),
        ],
        [
            Paragraph("Data Quality Score", styles["cell"]),
            Paragraph(
                f"{_format_report_num(dq.get('quality_score'), 1)} / 100 "
                f"({xml_escape(_safe_text(dq.get('quality_category'), default='Unknown'))})",
                styles["cell"],
            ),
            Paragraph("Includes timestamp integrity, plausibility, flatline, and recovery checks.", styles["cell"]),
        ],
        [
            Paragraph("Maintenance Urgency", styles["cell"]),
            Paragraph(xml_escape(_safe_text(dec.get("urgency"))), styles["cell"]),
            Paragraph(f"Priority: {xml_escape(_safe_text(dec.get('priority')))}", styles["cell"]),
        ],
    ]
    exec_tbl = Table(exec_rows, colWidths=[1.6 * inch, 2.1 * inch, 3.6 * inch], repeatRows=1)
    _style_standard_table(exec_tbl)
    elements.append(exec_tbl)

    if not data["is_analysis_trusted"] or not dec.get("validated", False):
        elements.append(Spacer(1, 6))
        warn_reason = dec.get("validation_error") or dq.get("trust_summary") or "Telemetry failed trust or recovery checks."
        elements.append(
            _make_notice_box(
                f"<b>UNTRUSTED TELEMETRY WARNING — Verify Telemetry First:</b> {xml_escape(_safe_text(warn_reason))}",
                styles["body"],
            )
        )

    # Section C: Sensor Statistics (5 Pump Channels)
    from src.asset_registry import PUMP_SPEC

    elements.append(Paragraph("Section C — Sensor Statistics (All 5 Pump Channels)", styles["section"]))
    stat_rows = [
        [
            Paragraph("<b>Sensor</b>", styles["cell"]),
            Paragraph("<b>Unit</b>", styles["cell"]),
            Paragraph("<b>Status</b>", styles["cell"]),
            Paragraph("<b>Latest</b>", styles["cell"]),
            Paragraph("<b>Mean</b>", styles["cell"]),
            Paragraph("<b>Median</b>", styles["cell"]),
            Paragraph("<b>Min / Max</b>", styles["cell"]),
            Paragraph("<b>Std</b>", styles["cell"]),
            Paragraph("<b>Avail.</b>", styles["cell"]),
        ]
    ]
    for ch in PUMP_SPEC.sensor_channels:
        s = data["statistics"].get(ch, {}) if isinstance(data["statistics"], dict) else {}
        unit = PUMP_SPEC.channel_units.get(ch, "")
        sensor_label = ch.replace("_", " ").title()
        status_val = _safe_text(data["sensor_results"].get(ch), default="N/A")
        latest_val = _format_report_num(s.get("latest_valid_reading"))
        mean_val = _format_report_num(s.get("mean"))
        median_val = _format_report_num(s.get("median"))
        min_val = _format_report_num(s.get("min"))
        max_val = _format_report_num(s.get("max"))
        std_val = _format_report_num(s.get("std"))
        avail_val = _format_report_num(s.get("availability_pct"), 1)
        valid_c = s.get("valid_count", 0)
        obs_c = s.get("observation_count", 0)
        stat_rows.append(
            [
                Paragraph(xml_escape(sensor_label), styles["cell"]),
                Paragraph(xml_escape(unit), styles["cell"]),
                Paragraph(xml_escape(status_val), styles["cell"]),
                Paragraph(latest_val, styles["cell"]),
                Paragraph(mean_val, styles["cell"]),
                Paragraph(median_val, styles["cell"]),
                Paragraph(f"{min_val} / {max_val}", styles["cell"]),
                Paragraph(std_val, styles["cell"]),
                Paragraph(f"{avail_val}% ({valid_c}/{obs_c})", styles["cell"]),
            ]
        )

    stat_tbl = Table(
        stat_rows,
        colWidths=[1.2 * inch, 0.55 * inch, 0.75 * inch, 0.65 * inch, 0.65 * inch, 0.65 * inch, 1.1 * inch, 0.55 * inch, 1.2 * inch],
        repeatRows=1,
    )
    _style_standard_table(stat_tbl)
    elements.append(stat_tbl)

    # Section D: Historical Trends & Persistence
    elements.append(Paragraph("Section D — Historical Trends & Persistence", styles["section"]))
    pers = data["persistence_results"]
    pers_status = _safe_text(pers.get("overall_persistence_status"), default="N/A")
    pers_sensors = pers.get("persistent_sensors") or []
    pers_str = ", ".join(str(x) for x in pers_sensors) if pers_sensors else "None"
    elements.append(
        Paragraph(
            f"<b>Overall Persistence:</b> {xml_escape(pers_status)} · "
            f"<b>Persistent Channels:</b> {xml_escape(pers_str)}",
            styles["body"],
        )
    )
    trend_rows = [
        [
            Paragraph("<b>Channel</b>", styles["cell"]),
            Paragraph("<b>Direction</b>", styles["cell"]),
            Paragraph("<b>Earlier Avg</b>", styles["cell"]),
            Paragraph("<b>Recent Avg</b>", styles["cell"]),
            Paragraph("<b>Change Ratio</b>", styles["cell"]),
            Paragraph("<b>Dynamics</b>", styles["cell"]),
        ]
    ]
    for ch in PUMP_SPEC.sensor_channels:
        tr = data["trend_results"].get(ch, {}) if isinstance(data["trend_results"], dict) else {}
        raw_dyn = tr.get("dynamics")
        if isinstance(raw_dyn, dict):
            spacing = raw_dyn.get("timestamp_spacing") if isinstance(raw_dyn.get("timestamp_spacing"), dict) else {}
            dyn_text = (
                f"{_safe_text(raw_dyn.get('direction'), default='N/A')} | "
                f"rate/obs={_format_report_num(raw_dyn.get('rate_per_observation'))} | "
                f"rate/hr={_format_report_num(raw_dyn.get('rate_per_hour'))}"
            )
            if spacing.get("note"):
                dyn_text = f"{dyn_text} ({spacing['note']})"
        else:
            dyn_text = _safe_text(raw_dyn, default="N/A")
        trend_rows.append(
            [
                Paragraph(xml_escape(ch.replace("_", " ").title()), styles["cell"]),
                Paragraph(xml_escape(_safe_text(tr.get("direction"), default="N/A")), styles["cell"]),
                Paragraph(_format_report_num(tr.get("earlier_avg")), styles["cell"]),
                Paragraph(_format_report_num(tr.get("recent_avg")), styles["cell"]),
                Paragraph(_format_report_num(tr.get("change_ratio"), 3), styles["cell"]),
                Paragraph(xml_escape(_safe_table_text(dyn_text)), styles["cell"]),
            ]
        )
    trend_tbl = Table(
        trend_rows,
        colWidths=[1.35 * inch, 1.15 * inch, 0.95 * inch, 0.95 * inch, 1.0 * inch, 1.9 * inch],
        repeatRows=1,
    )
    _style_standard_table(trend_tbl)
    elements.append(trend_tbl)

    # Section E: Data Quality, Timestamp Integrity & Recovery State
    elements.append(Paragraph("Section E — Data Quality, Timestamp Integrity & Recovery State", styles["section"]))
    ts_int = data["timestamp_integrity"]
    rec = data["recovery"]
    issue_counts = dq.get("issue_counts") if isinstance(dq.get("issue_counts"), dict) else {}
    issue_summary = ", ".join(f"{k}: {v}" for k, v in sorted(issue_counts.items()) if v) or "None recorded"
    rec_streak = (
        f"{rec.get('consecutive_clean_observations', 'N/A')} / {rec.get('required_clean_streak', 'N/A')}"
        if rec
        else "Missing"
    )
    dq_rows = [
        [
            Paragraph("<b>Quality Dimension</b>", styles["cell"]),
            Paragraph("<b>State</b>", styles["cell"]),
            Paragraph("<b>Detail</b>", styles["cell"]),
        ],
        [
            Paragraph("Timestamp Integrity", styles["cell"]),
            Paragraph(
                "Passed" if ts_int.get("integrity_passed") is True else "FAILED / UNVERIFIED",
                styles["cell"],
            ),
            Paragraph(
                xml_escape(_safe_table_text(ts_int.get("summary") or ts_int.get("failure_reason"), default="Timestamp check completed.")),
                styles["cell"],
            ),
        ],
        [
            Paragraph("Global Recovery State", styles["cell"]),
            Paragraph(
                f"Achieved={_safe_text(rec.get('recovery_achieved'))} (Streak: {xml_escape(rec_streak)})"
                if rec
                else "MISSING / INVALID",
                styles["cell"],
            ),
            Paragraph(
                f"latest_valid={_safe_text(rec.get('latest_observation_valid'))}, "
                f"freshness_valid={_safe_text(rec.get('current_freshness_valid'))}, "
                f"penalties_released={_safe_text(rec.get('historical_penalties_released'))}, "
                f"last_reset={xml_escape(_safe_text(rec.get('last_reset_reason')))}"
                if rec
                else "Canonical 11-field recovery metadata absent; fail-closed enforced.",
                styles["cell"],
            ),
        ],
        [
            Paragraph("Issue Counts", styles["cell"]),
            Paragraph(xml_escape(issue_summary), styles["cell"]),
            Paragraph(
                xml_escape(_safe_table_text("; ".join(str(x) for x in (dq.get("findings") or [])[:4]), default="No quality findings.")),
                styles["cell"],
            ),
        ],
    ]
    dq_tbl = Table(dq_rows, colWidths=[1.6 * inch, 2.2 * inch, 3.5 * inch], repeatRows=1)
    _style_standard_table(dq_tbl)
    elements.append(dq_tbl)

    # Section F: Deterministic Maintenance Decision
    elements.append(Paragraph("Section F — Maintenance Decision", styles["section"]))
    dec_rows = [
        [
            Paragraph("<b>Field</b>", styles["cell"]),
            Paragraph("<b>Authoritative Deterministic Output</b>", styles["cell"]),
        ],
        [
            Paragraph("Urgency Tier", styles["cell"]),
            Paragraph(xml_escape(_safe_text(dec.get("urgency"))), styles["cell"]),
        ],
        [
            Paragraph("Priority", styles["cell"]),
            Paragraph(xml_escape(_safe_text(dec.get("priority"))), styles["cell"]),
        ],
        [
            Paragraph("Validation Status", styles["cell"]),
            Paragraph(
                "Verified Deterministic Payload"
                if dec.get("validated")
                else f"Fail-Closed ({xml_escape(_safe_text(dec.get('validation_error')))})",
                styles["cell"],
            ),
        ],
        [
            Paragraph("Deterministic Summary", styles["cell"]),
            Paragraph(xml_escape(_safe_table_text(dec.get("deterministic_summary"), max_chars=500)), styles["cell"]),
        ],
        [
            Paragraph("Recommended Action", styles["cell"]),
            Paragraph(xml_escape(_safe_table_text(dec.get("recommended_action"), max_chars=500)), styles["cell"]),
        ],
    ]
    dec_tbl = Table(dec_rows, colWidths=[1.8 * inch, 5.5 * inch], repeatRows=1)
    _style_standard_table(dec_tbl)
    elements.append(dec_tbl)

    _append_telemetry_metadata_section(elements, data.get("telemetry_metadata"), styles)

    chrome_cb = _draw_report_page_chrome(
        f"Pump Report · {data['pump_id']}",
        data["generated_at"],
    )
    doc.build(elements, onFirstPage=chrome_cb, onLaterPages=chrome_cb)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def build_factory_report_data(
    motor_bundle,
    pump_bundle,
    motor_decision_builder=None,
    dataset_label=None,
    generated_at=None,
    telemetry_metadata=None,
):
    """Aggregate actual motor and pump analysis outputs into a Factory Intelligence report dict."""
    motor_analyses = (
        motor_bundle.get("motor_analyses", {})
        if isinstance(motor_bundle, dict) and not motor_bundle.get("error")
        else {}
    )
    pump_analyses = (
        pump_bundle.get("pump_analyses", {})
        if isinstance(pump_bundle, dict) and not pump_bundle.get("error")
        else {}
    )

    condition_counts = {
        "Normal": 0,
        "Warning": 0,
        "Critical": 0,
        "Insufficient Data": 0,
    }
    trusted_count = 0
    untrusted_count = 0
    urgency_counts = {tier: 0 for tier in _FACTORY_URGENCY_TIERS}
    asset_rows = []

    for mid in sorted(motor_analyses.keys()):
        ma = motor_analyses[mid] if isinstance(motor_analyses[mid], dict) else {}
        status = ma.get("overall_status", "Insufficient Data")
        condition_counts[status if status in condition_counts else "Insufficient Data"] += 1
        dq = ma.get("data_quality") if isinstance(ma.get("data_quality"), dict) else {}

        raw_dec = None
        if callable(motor_decision_builder):
            try:
                raw_dec = motor_decision_builder(mid, ma)
            except Exception:
                raw_dec = None
        elif isinstance(ma.get("maintenance_decision"), dict):
            raw_dec = ma.get("maintenance_decision")

        validated_dec, _ = _validate_and_normalize_decision_for_pdf(
            raw_dec,
            expected_motor_id=mid,
        )
        trusted = bool(
            ma.get("is_analysis_trusted", dq.get("is_analysis_trusted", False))
        ) and (validated_dec is not None and bool(validated_dec.get("is_analysis_trusted", False)))

        if trusted:
            trusted_count += 1
        else:
            untrusted_count += 1

        urgency = (
            validated_dec["urgency"]
            if validated_dec is not None and validated_dec.get("urgency") in urgency_counts
            else URGENCY_VERIFY_TELEMETRY
        )
        urgency_counts[urgency] += 1
        asset_rows.append(
            {
                "asset_type": "Electric Motor",
                "asset_id": str(mid),
                "condition": _safe_text(status, default="Insufficient Data"),
                "trust": "Trusted" if trusted else "UNTRUSTED",
                "urgency": urgency,
                "quality_score": _format_report_num(dq.get("quality_score"), 1),
            }
        )

    for pid in sorted(pump_analyses.keys()):
        pa = pump_analyses[pid] if isinstance(pump_analyses[pid], dict) else {}
        status = pa.get("overall_status", "Insufficient Data")
        condition_counts[status if status in condition_counts else "Insufficient Data"] += 1
        dq = pa.get("data_quality") if isinstance(pa.get("data_quality"), dict) else {}

        validated_dec, _ = _validate_and_normalize_decision_for_pdf(
            pa.get("maintenance_decision"),
            expected_motor_id=pid,
        )
        trusted = bool(dq.get("is_analysis_trusted", False)) and (
            validated_dec is not None and bool(validated_dec.get("is_analysis_trusted", False))
        )
        if trusted:
            trusted_count += 1
        else:
            untrusted_count += 1

        urgency = (
            validated_dec["urgency"]
            if validated_dec is not None and validated_dec.get("urgency") in urgency_counts
            else URGENCY_VERIFY_TELEMETRY
        )
        urgency_counts[urgency] += 1
        asset_rows.append(
            {
                "asset_type": "Industrial Pump",
                "asset_id": str(pid),
                "condition": _safe_text(status, default="Insufficient Data"),
                "trust": "Trusted" if trusted else "UNTRUSTED",
                "urgency": urgency,
                "quality_score": _format_report_num(dq.get("quality_score"), 1),
            }
        )

    from src.asset_registry import list_registered_asset_types

    motor_count = len(motor_analyses)
    pump_count = len(pump_analyses)
    total_assets = motor_count + pump_count
    registered_types = list_registered_asset_types()
    active_type_count = (1 if motor_count > 0 else 0) + (1 if pump_count > 0 else 0)

    if total_assets == 0:
        interpretation = (
            "No motor or pump telemetry is currently loaded. Upload valid telemetry or restore the "
            "built-in simulated datasets before making maintenance decisions."
        )
    elif untrusted_count > 0:
        interpretation = (
            f"{untrusted_count} of {total_assets} monitored assets have UNTRUSTED telemetry and are gated "
            f"to '{URGENCY_VERIFY_TELEMETRY}'. Untrusted assets must not be treated as healthy; "
            f"verify timestamps, missing/implausible readings, and recovery streaks before scheduling maintenance."
        )
    elif urgency_counts[URGENCY_URGENT_REVIEW] > 0 or urgency_counts[URGENCY_PRIORITY_INSPECTION] > 0:
        interpretation = (
            f"All {total_assets} monitored assets have trusted telemetry. "
            f"{urgency_counts[URGENCY_URGENT_REVIEW]} require {URGENCY_URGENT_REVIEW} and "
            f"{urgency_counts[URGENCY_PRIORITY_INSPECTION]} require {URGENCY_PRIORITY_INSPECTION}."
        )
    else:
        interpretation = (
            f"All {total_assets} monitored assets have trusted telemetry with no urgent escalations "
            f"({urgency_counts[URGENCY_ELEVATED_WATCHLIST]} on Elevated Watchlist, "
            f"{urgency_counts[URGENCY_ROUTINE_MONITORING]} on Routine Monitoring)."
        )

    report_dt = (
        _safe_text(generated_at)
        if generated_at
        else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    return {
        "registered_asset_types": registered_types,
        "active_asset_types_count": active_type_count,
        "motor_count": motor_count,
        "pump_count": pump_count,
        "total_assets": total_assets,
        "condition_counts": condition_counts,
        "trusted_count": trusted_count,
        "untrusted_count": untrusted_count,
        "urgency_counts": urgency_counts,
        "asset_rows": asset_rows,
        "interpretation": interpretation,
        "dataset_label": _resolve_dataset_label(dataset_label or "Unified Factory Telemetry (Motors & Pumps)"),
        "generated_at": report_dt,
        "telemetry_metadata": dict(telemetry_metadata) if isinstance(telemetry_metadata, dict) else None,
        "disclaimer": (
            f"{QUALITY_SETTINGS_DISCLAIMER} {DECISION_DISCLAIMER} "
            "Asset counts, condition statuses, and urgency tiers reflect simulated factory telemetry "
            "and must not be used as sole operational authority."
        ),
    }


def generate_factory_report_pdf(factory_report_data, generated_at=None):
    """Generate an in-memory Factory Intelligence PDF report across motors and pumps."""
    data = factory_report_data if isinstance(factory_report_data, dict) else {}
    report_dt = _safe_text(generated_at or data.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    dataset_label = _resolve_dataset_label(data.get("dataset_label") or "Unified Factory Telemetry")
    styles = _build_report_styles()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
        title="Industrial AI Factory Intelligence Report",
        pageCompression=0,
    )

    elements = []
    elements.append(Paragraph("Industrial AI Factory Intelligence Report", styles["title"]))
    elements.append(
        Paragraph(
            f"Scope: <b>Motors & Pumps</b> · Dataset: {xml_escape(dataset_label)} "
            f"· Generated: {xml_escape(report_dt)}",
            styles["subtitle"],
        )
    )

    # Section A: Factory Summary
    elements.append(Paragraph("Section A — Factory Summary", styles["section"]))
    reg_types = ", ".join(str(t) for t in (data.get("registered_asset_types") or [])) or "motor, pump"
    summary_rows = [
        [
            Paragraph("<b>Factory Metric</b>", styles["cell"]),
            Paragraph("<b>Count / Value</b>", styles["cell"]),
            Paragraph("<b>Notes</b>", styles["cell"]),
        ],
        [
            Paragraph("Registered Asset Types", styles["cell"]),
            Paragraph(xml_escape(reg_types), styles["cell"]),
            Paragraph(f"Active types with telemetry: {data.get('active_asset_types_count', 0)}", styles["cell"]),
        ],
        [
            Paragraph("Electric Motors", styles["cell"]),
            Paragraph(str(data.get("motor_count", 0)), styles["cell"]),
            Paragraph("Analyzed via existing motor health & decision engine.", styles["cell"]),
        ],
        [
            Paragraph("Industrial Pumps", styles["cell"]),
            Paragraph(str(data.get("pump_count", 0)), styles["cell"]),
            Paragraph("Analyzed via 5-channel pump health & decision engine.", styles["cell"]),
        ],
        [
            Paragraph("Total Monitored Assets", styles["cell"]),
            Paragraph(str(data.get("total_assets", 0)), styles["cell"]),
            Paragraph("Combined active motors and pumps.", styles["cell"]),
        ],
    ]
    summary_tbl = Table(summary_rows, colWidths=[1.8 * inch, 1.5 * inch, 4.0 * inch], repeatRows=1)
    _style_standard_table(summary_tbl)
    elements.append(summary_tbl)

    # Section B: Equipment Condition Counts
    elements.append(Paragraph("Section B — Equipment Condition Counts", styles["section"]))
    cond_counts = data.get("condition_counts") if isinstance(data.get("condition_counts"), dict) else {}
    cond_rows = [
        [Paragraph("<b>Equipment Condition</b>", styles["cell"]), Paragraph("<b>Asset Count</b>", styles["cell"])]
    ]
    for status_name in ("Normal", "Warning", "Critical", "Insufficient Data"):
        cond_rows.append(
            [Paragraph(xml_escape(status_name), styles["cell"]), Paragraph(str(cond_counts.get(status_name, 0)), styles["cell"])]
        )
    cond_tbl = Table(cond_rows, colWidths=[3.65 * inch, 3.65 * inch], repeatRows=1)
    _style_standard_table(cond_tbl)
    elements.append(cond_tbl)

    # Section C: Telemetry Trust Counts
    elements.append(Paragraph("Section C — Telemetry Trust Counts", styles["section"]))
    trust_rows = [
        [Paragraph("<b>Telemetry Trust State</b>", styles["cell"]), Paragraph("<b>Asset Count</b>", styles["cell"])],
        [Paragraph("Trusted", styles["cell"]), Paragraph(str(data.get("trusted_count", 0)), styles["cell"])],
        [Paragraph("UNTRUSTED (Verify Telemetry First)", styles["cell"]), Paragraph(str(data.get("untrusted_count", 0)), styles["cell"])],
    ]
    trust_tbl = Table(trust_rows, colWidths=[3.65 * inch, 3.65 * inch], repeatRows=1)
    _style_standard_table(trust_tbl)
    elements.append(trust_tbl)

    # Section D: 5-Tier Urgency Distribution
    elements.append(Paragraph("Section D — 5-Tier Maintenance Urgency Distribution", styles["section"]))
    urg_counts = data.get("urgency_counts") if isinstance(data.get("urgency_counts"), dict) else {}
    urg_rows = [
        [Paragraph("<b>Urgency Tier</b>", styles["cell"]), Paragraph("<b>Asset Count</b>", styles["cell"])]
    ]
    for tier in _FACTORY_URGENCY_TIERS:
        urg_rows.append(
            [Paragraph(xml_escape(tier), styles["cell"]), Paragraph(str(urg_counts.get(tier, 0)), styles["cell"])]
        )
    urg_tbl = Table(urg_rows, colWidths=[4.5 * inch, 2.8 * inch], repeatRows=1)
    _style_standard_table(urg_tbl)
    elements.append(urg_tbl)

    # Section E: Asset Register Summary Table
    elements.append(Paragraph("Section E — Asset Register Summary Table", styles["section"]))
    asset_rows = data.get("asset_rows") if isinstance(data.get("asset_rows"), list) else []
    if asset_rows:
        reg_rows = [
            [
                Paragraph("<b>Asset Type</b>", styles["cell"]),
                Paragraph("<b>Asset ID</b>", styles["cell"]),
                Paragraph("<b>Condition</b>", styles["cell"]),
                Paragraph("<b>Telemetry Trust</b>", styles["cell"]),
                Paragraph("<b>Maintenance Urgency</b>", styles["cell"]),
                Paragraph("<b>Quality</b>", styles["cell"]),
            ]
        ]
        for row in asset_rows:
            reg_rows.append(
                [
                    Paragraph(xml_escape(_safe_text(row.get("asset_type"))), styles["cell"]),
                    Paragraph(xml_escape(_safe_text(row.get("asset_id"))), styles["cell"]),
                    Paragraph(xml_escape(_safe_text(row.get("condition"))), styles["cell"]),
                    Paragraph(xml_escape(_safe_text(row.get("trust"))), styles["cell"]),
                    Paragraph(xml_escape(_safe_text(row.get("urgency"))), styles["cell"]),
                    Paragraph(xml_escape(_safe_text(row.get("quality_score"))), styles["cell"]),
                ]
            )
        reg_tbl = Table(
            reg_rows,
            colWidths=[1.15 * inch, 1.05 * inch, 1.05 * inch, 1.05 * inch, 2.25 * inch, 0.75 * inch],
            repeatRows=1,
        )
        _style_standard_table(reg_tbl)
        elements.append(reg_tbl)
    else:
        elements.append(
            _make_notice_box(
                "<b>No Asset Telemetry Loaded:</b> Asset register is currently empty.",
                styles["body"],
                bg_hex="#FFFBEB",
                border_hex="#D97706",
            )
        )

    # Section F: Engineering Interpretation & Disclaimer
    elements.append(Paragraph("Section F — Engineering Interpretation & Disclaimer", styles["section"]))
    elements.append(
        Paragraph(
            xml_escape(_safe_text(data.get("interpretation"))),
            styles["body"],
        )
    )
    elements.append(Spacer(1, 8))
    elements.append(
        _build_disclaimer_box(
            styles["disclaimer"],
            custom_text=f"<b>Disclaimer:</b> {xml_escape(_safe_text(data.get('disclaimer')))}",
        )
    )

    _append_telemetry_metadata_section(elements, data.get("telemetry_metadata"), styles)

    chrome_cb = _draw_report_page_chrome(
        "Industrial AI Factory Intelligence Report",
        report_dt,
    )
    doc.build(elements, onFirstPage=chrome_cb, onLaterPages=chrome_cb)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
