"""Streamlit entry point for the Garmin Analytics Agent."""
from __future__ import annotations

import logging
import os
import sys

# Add project root to path so imports work when running via `streamlit run`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent import AgentState, build_agent_graph
from graph.connection import run_query
from graph.queries import QueryLibrary
from ui.components import (
    render_cadence_pace_scatter,
    render_dataframe,
    render_graph_stats,
    render_pr_table,
    render_vo2max_chart,
    render_weekly_load_chart,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Garmin Analytics Agent",
    page_icon="🏃",
    layout="wide",
)

# ── Session state initialization ──────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = build_agent_graph()
if "tool_calls_log" not in st.session_state:
    st.session_state.tool_calls_log = []


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Settings")

    st.subheader("Data Ingestion")
    ingest_source = st.radio("Source", ["Garmin Connect API", "CSV File"], index=0)

    if ingest_source == "Garmin Connect API":
        days_back = st.slider("Days to ingest", min_value=30, max_value=730, value=730, step=30)
        if st.button("🔄 Sync from Garmin", type="primary"):
            with st.spinner("Ingesting data from Garmin Connect..."):
                try:
                    from ingestion.garmin_client import GarminClient
                    from ingestion.normalizer import normalize_activity
                    from graph.loader import GraphLoader

                    client = GarminClient()
                    client.login()
                    raw_activities = client.get_activities(days=days_back)
                    activities = [
                        n for raw in raw_activities
                        if (n := normalize_activity(raw)) is not None
                    ]

                    loader = GraphLoader()
                    loader.clear_graph()
                    loader.initialize_schema()
                    count = loader.load_activities(activities)

                    try:
                        prs = client.get_personal_records()
                        loader.load_personal_records(prs)
                    except Exception:
                        pass

                    loader.build_rest_periods(activities)

                    st.success(f"Loaded {count} activities into graph.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    else:
        uploaded_file = st.file_uploader("Upload Activities.csv", type=["csv"])
        if uploaded_file and st.button("📂 Load CSV", type="primary"):
            with st.spinner("Loading CSV..."):
                try:
                    import tempfile
                    from ingestion.csv_loader import load_csv
                    from graph.loader import GraphLoader

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name

                    activities = load_csv(tmp_path)
                    loader = GraphLoader()
                    loader.clear_graph()
                    loader.initialize_schema()
                    count = loader.load_activities(activities)
                    loader.build_rest_periods(activities)

                    st.success(f"Loaded {count} activities from CSV.")
                    st.rerun()
                except Exception as e:
                    st.error(f"CSV load failed: {e}")

    st.divider()
    st.subheader("Graph Stats")
    try:
        stats = QueryLibrary.get_graph_stats()
        render_graph_stats(stats)
    except Exception:
        st.caption("Graph not connected or empty.")

    st.divider()
    st.subheader("Quick Charts")
    chart_choice = st.selectbox(
        "Show chart",
        ["None", "Weekly Training Load", "VO2 Max Trend", "Cadence vs Pace", "Personal Records"],
    )


# ── Main layout ────────────────────────────────────────────────────────────────

col_chat, col_data = st.columns([1, 1])

with col_chat:
    st.title("🏃 Garmin Analytics Agent")

    # Render conversation history
    for msg in st.session_state.messages:
        role = "user" if msg["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask about your training data..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your training data..."):
                try:
                    initial_state: AgentState = {
                        "messages": [{"role": "user", "content": prompt}],
                        "final_response": "",
                        "tool_calls_log": [],
                    }
                    result = st.session_state.agent.invoke(initial_state)
                    response = result.get("final_response", "I could not find relevant data.")
                    st.session_state.tool_calls_log = result.get("tool_calls_log", [])
                except Exception as e:
                    response = f"Error: {e}"
                    logger.error("Agent error: %s", e)

            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.tool_calls_log = []
        st.rerun()


with col_data:
    st.title("📊 Data Panel")

    if chart_choice == "Weekly Training Load":
        with st.spinner("Loading weekly data..."):
            try:
                data = QueryLibrary.get_weekly_training_load(weeks=52)
                render_weekly_load_chart(data)
            except Exception as e:
                st.error(f"Could not load chart: {e}")

    elif chart_choice == "VO2 Max Trend":
        with st.spinner("Loading VO2 max data..."):
            try:
                data = QueryLibrary.get_vo2max_trend()
                render_vo2max_chart(data)
            except Exception as e:
                st.error(f"Could not load chart: {e}")

    elif chart_choice == "Cadence vs Pace":
        with st.spinner("Loading cadence data..."):
            try:
                data = QueryLibrary.get_cadence_vs_pace()
                render_cadence_pace_scatter(data)
            except Exception as e:
                st.error(f"Could not load chart: {e}")

    elif chart_choice == "Personal Records":
        with st.spinner("Loading PRs..."):
            try:
                data = QueryLibrary.get_pr_history()
                render_pr_table(data)
            except Exception as e:
                st.error(f"Could not load PRs: {e}")

    # Show tool calls from the last agent invocation
    if st.session_state.tool_calls_log:
        st.subheader("Agent Tool Calls")
        for i, call in enumerate(st.session_state.tool_calls_log):
            tool = call.get("tool", "")
            inp = call.get("input", {})
            output = call.get("output", "")

            if tool == "run_cypher_query":
                label = inp.get("query", "")[:80]
            else:
                label = tool

            with st.expander(f"Call {i + 1}: {label}", expanded=(i == 0)):
                if tool == "run_cypher_query":
                    st.code(inp.get("query", ""), language="cypher")
                    try:
                        rows = json.loads(output)
                        if isinstance(rows, list) and rows:
                            render_dataframe(rows)
                        elif isinstance(rows, dict) and "error" in rows:
                            st.error(rows["error"])
                        else:
                            st.info("No results returned.")
                    except (json.JSONDecodeError, TypeError):
                        st.text(output)
                else:
                    st.text(output)
