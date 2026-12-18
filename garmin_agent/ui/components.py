"""Reusable Streamlit UI components for the Garmin analytics agent."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_chat_message(role: str, content: str) -> None:
    with st.chat_message(role):
        st.markdown(content)


def render_weekly_load_chart(data: list[dict]) -> None:
    if not data:
        st.info("No weekly training load data available.")
        return

    df = pd.DataFrame(data)
    if "week_start" not in df.columns:
        return

    df = df.sort_values("week_start")

    fig = go.Figure()
    if "total_training_load" in df.columns:
        fig.add_trace(
            go.Bar(
                x=df["week_start"],
                y=df["total_training_load"],
                name="Training Load",
                marker_color="steelblue",
                yaxis="y1",
            )
        )
    if "total_distance_mi" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["week_start"],
                y=df["total_distance_mi"],
                name="Distance (mi)",
                line={"color": "orange", "width": 2},
                yaxis="y2",
            )
        )

    fig.update_layout(
        title="Weekly Training Load & Distance",
        xaxis_title="Week",
        yaxis={"title": "Training Load", "side": "left"},
        yaxis2={"title": "Distance (mi)", "side": "right", "overlaying": "y"},
        legend={"x": 0, "y": 1.1, "orientation": "h"},
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_vo2max_chart(data: list[dict]) -> None:
    if not data:
        st.info("No VO2 max data available.")
        return

    df = pd.DataFrame(data)
    if "date" not in df.columns or "vo2_max" not in df.columns:
        return

    df = df.sort_values("date")
    fig = px.line(df, x="date", y="vo2_max", title="VO2 Max Over Time", markers=True)
    fig.update_traces(line_color="green", marker_color="darkgreen")
    fig.update_layout(xaxis_title="Date", yaxis_title="VO2 Max (mL/kg/min)")
    st.plotly_chart(fig, use_container_width=True)


def render_cadence_pace_scatter(data: list[dict]) -> None:
    if not data:
        st.info("No cadence/pace data available.")
        return

    df = pd.DataFrame(data)
    required = {"avg_cadence", "avg_pace_min_mile"}
    if not required.issubset(df.columns):
        return

    df = df.dropna(subset=["avg_cadence", "avg_pace_min_mile"])

    color_col = "avg_hr" if "avg_hr" in df.columns else None
    fig = px.scatter(
        df,
        x="avg_cadence",
        y="avg_pace_min_mile",
        color=color_col,
        title="Running Efficiency: Cadence vs Pace",
        labels={
            "avg_cadence": "Cadence (spm)",
            "avg_pace_min_mile": "Avg Pace (min/mile)",
            "avg_hr": "Avg HR",
        },
        hover_data=["start_time", "distance_mi"] if "start_time" in df.columns else None,
        color_continuous_scale="RdYlGn_r",
    )
    fig.update_yaxes(autorange="reversed")  # lower pace = faster = better (top)
    st.plotly_chart(fig, use_container_width=True)


def render_dataframe(data: list[dict], title: Optional[str] = None) -> None:
    if not data:
        return
    if title:
        st.subheader(title)
    df = pd.DataFrame(data)
    st.dataframe(df, use_container_width=True)


def render_graph_stats(stats: dict) -> None:
    if not stats:
        return
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Activities", stats.get("activities", 0))
    col2.metric("Training Weeks", stats.get("weeks", 0))
    col3.metric("Personal Records", stats.get("prs", 0))
    col4.metric("VO2 Max Snapshots", stats.get("vo2_snaps", 0))


def render_pr_table(data: list[dict]) -> None:
    if not data:
        st.info("No personal records found.")
        return

    df = pd.DataFrame(data)
    if "best_time_s" in df.columns:
        def fmt_time(s):
            try:
                s = int(float(s))
                h, rem = divmod(s, 3600)
                m, sec = divmod(rem, 60)
                return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"
            except (ValueError, TypeError):
                return str(s)
        df["best_time"] = df["best_time_s"].apply(fmt_time)
        df = df.drop(columns=["best_time_s"])

    st.dataframe(df, use_container_width=True)
