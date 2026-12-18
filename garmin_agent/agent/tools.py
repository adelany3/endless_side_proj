"""Tool definitions and dispatcher for the Garmin coaching agent."""
from __future__ import annotations

import json
import logging
from typing import Optional

from graph.connection import run_query
from graph.queries import QueryLibrary
from graph.schema import SCHEMA_DESCRIPTION

logger = logging.getLogger(__name__)


# ── Anthropic tool schemas ─────────────────────────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "name": "run_cypher_query",
        "description": (
            "Execute a Cypher query against the Memgraph training database and return "
            "results as a JSON array of rows. Use this to fetch any training data — "
            "activities, splits, training weeks, personal records, VO2 max snapshots, "
            "rest periods. Run multiple queries to build a complete picture before responding."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A valid Cypher query string.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_schema",
        "description": (
            "Return the full graph schema: node labels, properties, relationships, and "
            "example queries. Call this when you need to verify the data model before "
            "writing a query."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
]


# ── Tool implementations ───────────────────────────────────────────────────────

def run_cypher_query(query: str) -> list[dict]:
    """Execute a Cypher query and return results as a list of dicts."""
    results = run_query(query)
    logger.debug("Cypher query returned %d rows", len(results))
    return results


def get_schema_context() -> str:
    """Return the full graph schema as a string."""
    return SCHEMA_DESCRIPTION


def get_activity_summary(activity_id: str) -> list[dict]:
    return QueryLibrary.get_activity_summary(activity_id)


def compute_training_load_trend(weeks: int = 52) -> list[dict]:
    return QueryLibrary.get_weekly_training_load(weeks)


def find_similar_activities(activity_id: str, n: int = 5) -> list[dict]:
    base = run_query(
        "MATCH (a:Activity {id: $id}) RETURN a.avg_pace_min_mile AS pace, a.avg_hr AS hr, a.distance_mi AS dist",
        {"id": activity_id},
    )
    if not base:
        return []
    b = base[0]
    return run_query(
        """
        MATCH (a:Activity)
        WHERE a.id <> $id
          AND a.avg_pace_min_mile IS NOT NULL
          AND a.avg_hr IS NOT NULL
        WITH a,
             abs(a.avg_pace_min_mile - $pace) AS pace_diff,
             abs(a.avg_hr - $hr)              AS hr_diff,
             abs(a.distance_mi - $dist)       AS dist_diff
        ORDER BY (pace_diff * 2 + hr_diff * 0.1 + dist_diff * 0.5)
        LIMIT $n
        RETURN a.id AS id, a.start_time AS start_time,
               a.activity_type AS activity_type,
               a.distance_mi AS distance_mi,
               a.avg_pace_min_mile AS avg_pace_min_mile,
               a.avg_hr AS avg_hr
        """,
        {"id": activity_id, "pace": b.get("pace") or 0, "hr": b.get("hr") or 0,
         "dist": b.get("dist") or 0, "n": n},
    )


def get_pr_history(distance_label: Optional[str] = None) -> list[dict]:
    if distance_label:
        return run_query(
            """
            MATCH (pr:PersonalRecord {distance_label: $label})
            RETURN pr.distance_label AS distance_label,
                   pr.best_time_s AS best_time_s,
                   pr.achieved_on AS achieved_on,
                   pr.activity_id AS activity_id
            ORDER BY pr.achieved_on
            """,
            {"label": distance_label},
        )
    return QueryLibrary.get_pr_history()


def get_graph_stats() -> dict:
    try:
        return QueryLibrary.get_graph_stats()
    except Exception as e:
        logger.error("Failed to get graph stats: %s", e)
        return {}


# ── Dispatcher ────────────────────────────────────────────────────────────────

def dispatch_tool(name: str, inputs: dict) -> str:
    """Execute a named tool call and return the result as a JSON string."""
    if name == "run_cypher_query":
        try:
            results = run_cypher_query(inputs.get("query", ""))
            return json.dumps(results, default=str)
        except Exception as e:
            return json.dumps({"error": str(e)})
    if name == "get_schema":
        return get_schema_context()
    return json.dumps({"error": f"Unknown tool: {name}"})
