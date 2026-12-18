"""Pre-built Cypher query library for common Garmin analytics questions."""
from __future__ import annotations

from .connection import run_query


class QueryLibrary:

    @staticmethod
    def get_weekly_training_load(weeks: int = 52) -> list[dict]:
        """Return weekly training load and distance as a time series."""
        return run_query(
            """
            MATCH (w:TrainingWeek)
            RETURN w.week_start AS week_start,
                   w.total_distance_mi AS total_distance_mi,
                   w.total_training_load AS total_training_load,
                   w.num_activities AS num_activities,
                   w.avg_vo2_max AS avg_vo2_max
            ORDER BY w.week_start DESC
            LIMIT $weeks
            """,
            {"weeks": weeks},
        )

    @staticmethod
    def get_vo2max_trend() -> list[dict]:
        """Return VO2 max snapshots over time."""
        return run_query(
            """
            MATCH (v:VO2MaxSnapshot)
            RETURN v.date AS date, v.value AS vo2_max
            ORDER BY v.date
            """
        )

    @staticmethod
    def get_activities_before_pr(distance_label: str, lead_weeks: int = 4) -> list[dict]:
        """Return all activities in the N weeks before a given PR."""
        return run_query(
            """
            MATCH (pr:PersonalRecord {distance_label: $distance_label})
            MATCH (a:Activity)-[:BELONGS_TO_WEEK]->(w:TrainingWeek)
            WHERE w.week_start < pr.achieved_on
            WITH pr, a, w
            ORDER BY w.week_start DESC
            LIMIT $limit
            RETURN w.week_start AS week_start,
                   a.activity_type AS activity_type,
                   a.distance_mi AS distance_mi,
                   a.avg_pace_min_mile AS avg_pace_min_mile,
                   a.training_load AS training_load,
                   pr.achieved_on AS pr_date,
                   pr.best_time_s AS pr_time_s
            ORDER BY w.week_start
            """,
            {"distance_label": distance_label, "limit": lead_weeks * 7},
        )

    @staticmethod
    def get_activities_after_rest(min_rest_days: int = 2) -> list[dict]:
        """Return activities that followed a rest period."""
        return run_query(
            """
            MATCH (rest:RestPeriod)<-[:PRECEDED_BY]-(a:Activity)
            WHERE rest.duration_days >= $min_rest_days
            RETURN rest.duration_days AS rest_days,
                   rest.end_date AS rest_end,
                   a.start_time AS start_time,
                   a.activity_type AS activity_type,
                   a.avg_pace_min_mile AS avg_pace_min_mile,
                   a.avg_hr AS avg_hr,
                   a.distance_mi AS distance_mi
            ORDER BY rest.end_date DESC
            """,
            {"min_rest_days": min_rest_days},
        )

    @staticmethod
    def get_pr_history() -> list[dict]:
        """Return all personal records."""
        return run_query(
            """
            MATCH (pr:PersonalRecord)
            RETURN pr.distance_label AS distance_label,
                   pr.best_time_s AS best_time_s,
                   pr.achieved_on AS achieved_on,
                   pr.activity_id AS activity_id
            ORDER BY pr.distance_label, pr.achieved_on
            """
        )

    @staticmethod
    def get_cadence_vs_pace() -> list[dict]:
        """Return running cadence vs pace for efficiency analysis."""
        return run_query(
            """
            MATCH (a:Activity {activity_type: "running"})
            WHERE a.avg_cadence IS NOT NULL AND a.avg_pace_min_mile IS NOT NULL
            RETURN a.start_time AS start_time,
                   a.avg_cadence AS avg_cadence,
                   a.avg_pace_min_mile AS avg_pace_min_mile,
                   a.avg_hr AS avg_hr,
                   a.distance_mi AS distance_mi
            ORDER BY a.start_time
            """
        )

    @staticmethod
    def get_activity_summary(activity_id: str) -> list[dict]:
        """Return all properties for a specific activity."""
        return run_query(
            """
            MATCH (a:Activity {id: $id})
            OPTIONAL MATCH (a)-[:BELONGS_TO_WEEK]->(w:TrainingWeek)
            OPTIONAL MATCH (a)-[:ACHIEVED_PR]->(pr:PersonalRecord)
            OPTIONAL MATCH (a)-[:PRECEDED_BY]->(r:RestPeriod)
            RETURN a,
                   w.week_start AS week_start,
                   collect(pr.distance_label) AS prs_achieved,
                   r.duration_days AS preceded_by_rest_days
            """,
            {"id": activity_id},
        )

    @staticmethod
    def get_top_training_weeks(n: int = 3) -> list[dict]:
        """Return the top N weeks by training load and what followed."""
        return run_query(
            """
            MATCH (w:TrainingWeek)
            ORDER BY w.total_training_load DESC
            LIMIT $n
            OPTIONAL MATCH (w)-[:FOLLOWED_BY]->(next:TrainingWeek)
            RETURN w.week_start AS week_start,
                   w.total_training_load AS training_load,
                   w.total_distance_mi AS distance_mi,
                   w.num_activities AS num_activities,
                   next.week_start AS next_week,
                   next.total_training_load AS next_week_load,
                   next.total_distance_mi AS next_week_distance_mi
            ORDER BY w.total_training_load DESC
            """,
            {"n": n},
        )

    @staticmethod
    def get_pace_degradation_on_long_runs(min_distance_mi: float = 10.0) -> list[dict]:
        """Approximate pace trend on long runs by comparing first/last halves."""
        return run_query(
            """
            MATCH (a:Activity {activity_type: "running"})
            WHERE a.distance_mi >= $min_distance AND a.avg_pace_min_mile IS NOT NULL
            RETURN a.start_time AS start_time,
                   a.distance_mi AS distance_mi,
                   a.avg_pace_min_mile AS avg_pace_min_mile,
                   a.best_pace_min_mile AS best_pace_min_mile,
                   a.avg_hr AS avg_hr,
                   a.training_load AS training_load
            ORDER BY a.distance_mi DESC
            """,
            {"min_distance": min_distance_mi},
        )

    @staticmethod
    def get_swim_vs_vo2max() -> list[dict]:
        """Correlate swimming activities with subsequent VO2 max changes."""
        return run_query(
            """
            MATCH (a:Activity {activity_type: "swimming"})
            MATCH (v:VO2MaxSnapshot)
            WHERE v.date >= a.start_time[:10]
            WITH a, v
            ORDER BY v.date ASC
            WITH a, collect(v)[0] AS next_vo2
            RETURN a.start_time AS swim_date,
                   a.distance_mi AS swim_distance_mi,
                   a.duration_s AS swim_duration_s,
                   next_vo2.date AS next_vo2_date,
                   next_vo2.value AS next_vo2_value
            ORDER BY a.start_time
            """
        )

    @staticmethod
    def get_graph_stats() -> dict:
        """Return counts of each node type."""
        result = run_query(
            """
            MATCH (a:Activity) WITH count(a) AS activities
            MATCH (w:TrainingWeek) WITH activities, count(w) AS weeks
            MATCH (pr:PersonalRecord) WITH activities, weeks, count(pr) AS prs
            OPTIONAL MATCH (v:VO2MaxSnapshot) WITH activities, weeks, prs, count(v) AS vo2_snaps
            RETURN activities, weeks, prs, vo2_snaps
            """
        )
        return result[0] if result else {}
