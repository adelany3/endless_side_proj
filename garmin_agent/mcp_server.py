"""MCP server exposing the Garmin training graph to Claude Desktop."""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import date, datetime, timedelta

# Ensure imports resolve regardless of working directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# Load .env from the project root before any graph imports
from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from mcp.server.mcpserver import MCPServer

from graph.connection import run_query
from graph.schema import SCHEMA_DESCRIPTION

logger = logging.getLogger(__name__)

mcp = MCPServer(
    "Garmin Coach",
    instructions=(
        "You have access to the user's complete Garmin training history stored in a "
        "Neo4j graph database. Use run_cypher_query to fetch data and get_schema to "
        "understand the data model. Act as an expert endurance coach: query what you need, "
        "surface patterns and risks, and give actionable advice grounded in the actual numbers."
    ),
)


@mcp.tool()
def run_cypher_query(query: str) -> str:
    """Execute a Cypher query against the Garmin Neo4j training database.

    Returns results as a JSON array of rows. Use this to fetch activities, splits,
    training weeks, personal records, VO2 max snapshots, and rest periods.
    Run multiple queries to build a complete picture before responding.
    """
    try:
        results = run_query(query)
        return json.dumps(results, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def get_schema() -> str:
    """Return the full graph schema: node labels, properties, relationships, and example queries.

    Call this when you need to verify the data model before writing a query.
    """
    return SCHEMA_DESCRIPTION


@mcp.tool()
def incremental_sync(lookback_days: int = 7) -> str:
    """Pull the latest activities from Garmin Connect and upsert them into the graph.

    Finds the most recent activity already in the graph, then fetches everything
    since (lookback_days before that date) to catch any delayed uploads.
    Does not alter the schema or delete existing data.

    Args:
        lookback_days: Extra days of overlap before the latest stored activity
                       (default 7) to catch delayed Garmin uploads.
    """
    from ingestion.garmin_client import GarminClient
    from ingestion.normalizer import normalize_activity, normalize_splits
    from graph.loader import GraphLoader

    try:
        rows = run_query("MATCH (a:Activity) RETURN max(a.start_time) AS latest")
        latest_str = rows[0]["latest"] if rows else None
    except Exception as e:
        return json.dumps({"error": f"Could not query graph: {e}"})

    if latest_str:
        latest_date = datetime.fromisoformat(str(latest_str)[:10]).date()
        fetch_since = latest_date - timedelta(days=lookback_days)
        days_to_fetch = (date.today() - fetch_since).days + 1
    else:
        # Empty graph — fetch a reasonable default
        days_to_fetch = 30

    try:
        client = GarminClient()
        client.login()
        raw_activities = client.get_activities(days=days_to_fetch)
    except Exception as e:
        return json.dumps({"error": f"Garmin login/fetch failed: {e}"})

    activities = [
        norm for raw in raw_activities
        if (norm := normalize_activity(raw)) is not None
    ]

    loader = GraphLoader()
    activity_count = loader.load_activities(activities)
    rest_count = loader.build_rest_periods(activities)

    total_splits = 0
    split_errors = 0
    for i, activity in enumerate(activities):
        try:
            raw_splits = client.get_activity_splits(activity["id"])
            splits = normalize_splits(raw_splits, activity["id"])
            total_splits += loader.load_splits(activity["id"], splits)
        except Exception:
            split_errors += 1
        if i > 0 and i % 10 == 0:
            time.sleep(0.3)

    try:
        prs = client.get_personal_records()
        pr_count = loader.load_personal_records(prs)
    except Exception:
        pr_count = 0

    return json.dumps({
        "fetched_activities": len(activities),
        "upserted_activities": activity_count,
        "upserted_splits": total_splits,
        "rest_periods_updated": rest_count,
        "personal_records_updated": pr_count,
        "split_fetch_errors": split_errors,
        "fetch_window_days": days_to_fetch,
    })


if __name__ == "__main__":
    mcp.run("stdio")
