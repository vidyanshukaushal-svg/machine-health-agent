"""Interactive Plotly visualizations for the Machine Health Intelligence Agent.

Provides both file-path loading (backward-compatible) and in-memory
DataFrame chart generation with safe coercion, empty-state handling, and
dynamic multi-motor color assignment.
"""

from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Allow running this module directly (python src/motor_visualization.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import NUMERIC_COLUMNS, load_sensor_data

DYNAMIC_MOTOR_PALETTE = [
    "#10B981",  # Emerald
    "#EF4444",  # Alert red
    "#F59E0B",  # Amber
    "#3B82F6",  # Blue
    "#8B5CF6",  # Violet
    "#06B6D4",  # Cyan
    "#EC4899",  # Pink
    "#84CC16",  # Lime
    "#F97316",  # Orange
    "#14B8A6",  # Teal
]


def _build_dynamic_motor_color_map(motor_ids):
    """Assign distinct colors deterministically for any number of motors."""
    return {
        mid: DYNAMIC_MOTOR_PALETTE[idx % len(DYNAMIC_MOTOR_PALETTE)]
        for idx, mid in enumerate(sorted(motor_ids))
    }


def _build_empty_channel_figure(title, y_label):
    """Return a clean empty-state Plotly figure when a channel has no plottable points."""
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} — No Valid Readings",
        xaxis_title="Timestamp",
        yaxis_title=y_label,
    )
    fig.add_annotation(
        text="No valid timestamps or numeric readings available to plot for this channel.",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
    )
    return fig


def create_motor_charts_from_df(df, title_suffix="(Uploaded Data)"):
    """Build three interactive Plotly line figures from an in-memory DataFrame safely."""
    suffix = str(title_suffix).strip() if title_suffix else ""
    chart_specs = [
        ("temperature", "Motor Temperature Over Time", "Temperature (°C)"),
        ("vibration", "Motor Vibration Over Time", "Vibration (mm/s)"),
        ("rpm", "Motor Speed Over Time", "Speed (RPM)"),
    ]

    if not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns or "timestamp" not in df.columns:
        return {
            col_name: _build_empty_channel_figure(
                f"{base_title} {suffix}".strip(), y_label
            )
            for col_name, base_title, y_label in chart_specs
        }

    work = df.copy(deep=True)
    work = work[work["motor_id"].notna()].copy()
    work["motor_id"] = work["motor_id"].astype(str).str.strip()
    work = work[work["motor_id"] != ""].copy()

    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        if col in work.columns:
            coerced = pd.to_numeric(work[col], errors="coerce")
            work[col] = coerced.where(~coerced.isin([float("inf"), float("-inf")]), float("nan"))
        else:
            work[col] = float("nan")

    motor_ids = sorted(work["motor_id"].unique().tolist()) if not work.empty else []
    color_map = _build_dynamic_motor_color_map(motor_ids)

    figures = {}
    for column_name, base_title, y_label in chart_specs:
        full_title = f"{base_title} {suffix}".strip()
        channel_df = work.dropna(subset=["timestamp", column_name]).copy()
        if channel_df.empty:
            figures[column_name] = _build_empty_channel_figure(full_title, y_label)
            continue

        channel_df = channel_df.sort_values(by=["motor_id", "timestamp"]).reset_index(drop=True)
        fig = px.line(
            channel_df,
            x="timestamp",
            y=column_name,
            color="motor_id",
            color_discrete_map=color_map,
            markers=True,
            title=full_title,
            labels={
                "timestamp": "Timestamp",
                column_name: y_label,
                "motor_id": "Motor ID",
            },
        )
        figures[column_name] = fig

    return figures


def create_motor_charts(file_path):
    """Load sensor data from CSV and return three interactive Plotly line figures."""
    df = load_sensor_data(file_path)
    return create_motor_charts_from_df(df, title_suffix="(Simulated)")


if __name__ == "__main__":
    csv_path = PROJECT_ROOT / "data" / "motor_sensor_data.csv"
    charts = create_motor_charts(csv_path)

    for chart_name, fig in charts.items():
        print("Displaying chart:", chart_name)
        fig.show()
