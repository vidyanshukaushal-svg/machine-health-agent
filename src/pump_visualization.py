"""Interactive Plotly visualizations for Industrial Pump telemetry.

Follows existing project visualization conventions without altering dashboard.py
or introducing new dependencies.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.asset_registry import PUMP_SPEC, _normalize_id_value, resolve_asset_id_column
from src.pump_analysis import load_pump_sensor_data
from src.timestamp_utils import normalize_timestamp_sequence

DYNAMIC_PUMP_PALETTE = [
    "#10B981",
    "#EF4444",
    "#F59E0B",
    "#3B82F6",
    "#8B5CF6",
    "#06B6D4",
    "#EC4899",
    "#84CC16",
]


def _build_pump_color_map(pump_ids: list[str]) -> dict[str, str]:
    """Assign distinct colors deterministically for any number of pumps."""
    return {
        pid: DYNAMIC_PUMP_PALETTE[idx % len(DYNAMIC_PUMP_PALETTE)]
        for idx, pid in enumerate(sorted(pump_ids))
    }


def _build_empty_pump_figure(title: str, y_label: str) -> go.Figure:
    """Return a clean empty-state Plotly figure when a pump channel has no valid points."""
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} — No Valid Readings",
        xaxis_title="Timestamp",
        yaxis_title=y_label,
    )
    fig.add_annotation(
        text="No valid timestamps or numeric readings available to plot for this pump channel.",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
    )
    return fig


def create_pump_charts_from_df(
    df: pd.DataFrame,
    title_suffix: str = "(Simulated)",
    analysis_results: dict[str, dict[str, Any]] | None = None,
) -> dict[str, go.Figure]:
    """Build five interactive Plotly time-series figures for pump telemetry."""
    suffix = str(title_suffix).strip() if title_suffix else ""
    channels = PUMP_SPEC.sensor_channels
    units = PUMP_SPEC.channel_units
    chart_specs = [
        (
            ch,
            f"Pump {ch.replace('_', ' ').title()} Over Time",
            f"{ch.replace('_', ' ').title()} ({units[ch]})",
        )
        for ch in channels
    ]

    if not isinstance(df, pd.DataFrame) or df.empty or "timestamp" not in df.columns:
        return {
            ch: _build_empty_pump_figure(f"{title} {suffix}".strip(), y_label)
            for ch, title, y_label in chart_specs
        }

    id_col = resolve_asset_id_column(df, "pump")
    if id_col not in df.columns:
        return {
            ch: _build_empty_pump_figure(f"{title} {suffix}".strip(), y_label)
            for ch, title, y_label in chart_specs
        }

    work = df.copy(deep=True)
    work[id_col] = pd.Series(
        [_normalize_id_value(v) for v in work[id_col].tolist()],
        index=work.index,
        dtype=object,
    )
    work = work[work[id_col].notna()].copy()

    ts_norm = normalize_timestamp_sequence(work["timestamp"].tolist())
    work["timestamp"] = pd.Series(ts_norm["timestamps"], index=work.index, dtype=object)
    for ch in channels:
        if ch in work.columns:
            coerced = pd.to_numeric(work[ch], errors="coerce")
            work[ch] = coerced.where(~coerced.isin([float("inf"), float("-inf")]), float("nan"))
        else:
            work[ch] = float("nan")

    pump_ids = sorted(work[id_col].unique().tolist()) if not work.empty else []
    color_map = _build_pump_color_map(pump_ids)

    figures: dict[str, go.Figure] = {}
    for ch, base_title, y_label in chart_specs:
        full_title = f"{base_title} {suffix}".strip()
        channel_df = work.dropna(subset=["timestamp", ch]).copy()
        if channel_df.empty:
            figures[ch] = _build_empty_pump_figure(full_title, y_label)
            continue

        channel_df = channel_df.sort_values(by=[id_col, "timestamp"]).reset_index(drop=True)
        fig = px.line(
            channel_df,
            x="timestamp",
            y=ch,
            color=id_col,
            color_discrete_map=color_map,
            markers=True,
            title=full_title,
            labels={
                "timestamp": "Timestamp",
                ch: y_label,
                id_col: "Pump ID",
            },
        )

        if isinstance(analysis_results, dict):
            flagged = [
                pid
                for pid, res in analysis_results.items()
                if isinstance(res, dict)
                and res.get("sensor_results", {}).get(ch) == "Anomaly Detected"
            ]
            if flagged:
                fig.add_annotation(
                    text=f"Anomaly Flagged: {', '.join(sorted(flagged))}",
                    xref="paper",
                    yref="paper",
                    x=0.01,
                    y=0.99,
                    showarrow=False,
                    bgcolor="rgba(239, 68, 68, 0.15)",
                )

        figures[ch] = fig

    return figures


def create_pump_charts(
    file_path: str | Path,
    analysis_results: dict[str, dict[str, Any]] | None = None,
) -> dict[str, go.Figure]:
    """Load pump CSV and build five interactive Plotly time-series figures."""
    df = load_pump_sensor_data(file_path, strict=True)
    return create_pump_charts_from_df(
        df, title_suffix="(Simulated)", analysis_results=analysis_results
    )
