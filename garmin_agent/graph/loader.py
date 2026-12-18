"""Load normalized activity data into Memgraph."""
from __future__ import annotations

import logging
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Optional

from .connection import run_query
from .schema import INDEX_QUERIES

logger = logging.getLogger(__name__)


def _week_start(date_str: str) -> Optional[str]:
    """Return ISO date string for the Monday of the week containing date_str."""
    try:
        d = datetime.fromisoformat(date_str[:10]).date()
        monday = d - timedelta(days=d.weekday())
        return monday.isoformat()
    except (ValueError, TypeError):
        return None


class GraphLoader:
    def __init__(self):
        self._activity_ids: set[str] = set()

    def initialize_schema(self) -> None:
        """Create indexes for efficient querying."""
        for query in INDEX_QUERIES:
            try:
                run_query(query)
            except Exception as e:
                logger.debug("Index creation skipped (may already exist): %s", e)

    def clear_graph(self) -> None:
        """Delete all nodes and relationships (used for re-ingestion)."""
        run_query("MATCH (n) DETACH DELETE n")
        logger.info("Cleared graph database")

    def load_activities(self, activities: list[dict]) -> int:
        """Upsert Activity nodes and build TrainingWeek aggregations."""
        loaded = 0
        week_map: dict[str, list[dict]] = defaultdict(list)

        for activity in activities:
            if not activity.get("id"):
                continue

            # Upsert Activity node
            run_query(
                """
                MERGE (a:Activity {id: $id})
                SET a.start_time = $start_time,
                    a.activity_type = $activity_type,
                    a.distance_mi = $distance_mi,
                    a.duration_s = $duration_s,
                    a.avg_pace_min_mile = $avg_pace_min_mile,
                    a.best_pace_min_mile = $best_pace_min_mile,
                    a.avg_hr = $avg_hr,
                    a.max_hr = $max_hr,
                    a.avg_cadence = $avg_cadence,
                    a.elevation_gain_ft = $elevation_gain_ft,
                    a.training_load = $training_load,
                    a.aerobic_effect = $aerobic_effect,
                    a.calories = $calories,
                    a.vo2_max = $vo2_max
                """,
                activity,
            )
            self._activity_ids.add(activity["id"])
            loaded += 1

            week = _week_start(activity.get("start_time", ""))
            if week:
                week_map[week].append(activity)

        logger.info("Loaded %d Activity nodes", loaded)
        self._build_training_weeks(week_map)
        self._link_activities_to_weeks(activities)
        return loaded

    def _build_training_weeks(self, week_map: dict[str, list[dict]]) -> None:
        """Create/update TrainingWeek aggregation nodes."""
        sorted_weeks = sorted(week_map.keys())

        for week_start in sorted_weeks:
            acts = week_map[week_start]
            total_distance = sum(a.get("distance_mi") or 0 for a in acts)
            total_duration = sum(a.get("duration_s") or 0 for a in acts)
            total_load = sum(a.get("training_load") or 0 for a in acts)
            vo2_values = [a["vo2_max"] for a in acts if a.get("vo2_max")]
            avg_vo2 = sum(vo2_values) / len(vo2_values) if vo2_values else None

            run_query(
                """
                MERGE (w:TrainingWeek {week_start: $week_start})
                SET w.total_distance_mi = $total_distance,
                    w.total_duration_s = $total_duration,
                    w.total_training_load = $total_load,
                    w.num_activities = $num_activities,
                    w.avg_vo2_max = $avg_vo2
                """,
                {
                    "week_start": week_start,
                    "total_distance": round(total_distance, 3),
                    "total_duration": total_duration,
                    "total_load": round(total_load, 2),
                    "num_activities": len(acts),
                    "avg_vo2": avg_vo2,
                },
            )

        # Create FOLLOWED_BY edges between consecutive weeks
        for i, week_start in enumerate(sorted_weeks[:-1]):
            next_week = sorted_weeks[i + 1]
            run_query(
                """
                MATCH (w1:TrainingWeek {week_start: $w1})
                MATCH (w2:TrainingWeek {week_start: $w2})
                MERGE (w1)-[:FOLLOWED_BY]->(w2)
                """,
                {"w1": week_start, "w2": next_week},
            )

        logger.info("Built %d TrainingWeek nodes", len(sorted_weeks))

    def _link_activities_to_weeks(self, activities: list[dict]) -> None:
        """Create BELONGS_TO_WEEK edges."""
        for activity in activities:
            week = _week_start(activity.get("start_time", ""))
            if not week or not activity.get("id"):
                continue
            run_query(
                """
                MATCH (a:Activity {id: $activity_id})
                MATCH (w:TrainingWeek {week_start: $week_start})
                MERGE (a)-[:BELONGS_TO_WEEK]->(w)
                """,
                {"activity_id": activity["id"], "week_start": week},
            )

    def load_splits(self, activity_id: str, splits: list[dict]) -> int:
        """Upsert Split nodes and link them to their Activity."""
        for split in splits:
            run_query(
                """
                MERGE (s:Split {id: $id})
                SET s.lap_index = $lap_index,
                    s.distance_mi = $distance_mi,
                    s.duration_s = $duration_s,
                    s.avg_pace_min_mile = $avg_pace_min_mile,
                    s.best_pace_min_mile = $best_pace_min_mile,
                    s.avg_hr = $avg_hr,
                    s.max_hr = $max_hr,
                    s.avg_cadence = $avg_cadence,
                    s.elevation_gain_ft = $elevation_gain_ft,
                    s.stride_length_cm = $stride_length_cm,
                    s.vertical_oscillation_cm = $vertical_oscillation_cm,
                    s.vertical_ratio = $vertical_ratio,
                    s.ground_contact_time_ms = $ground_contact_time_ms,
                    s.avg_power_w = $avg_power_w,
                    s.max_power_w = $max_power_w
                """,
                split,
            )
            run_query(
                """
                MATCH (a:Activity {id: $activity_id})
                MATCH (s:Split {id: $split_id})
                MERGE (a)-[:HAS_SPLIT]->(s)
                """,
                {"activity_id": activity_id, "split_id": split["id"]},
            )
        return len(splits)

    def load_personal_records(self, prs: list[dict]) -> int:
        """Load PersonalRecord nodes from Garmin PR data."""
        loaded = 0
        for pr in prs:
            distance = pr.get("distance") or pr.get("distanceLabel") or pr.get("typeId")
            best_time = pr.get("value") or pr.get("bestTime") or pr.get("personalRecord")
            achieved_on = pr.get("achievedDate") or pr.get("prStartTimeLocal", "")[:10]
            activity_id = str(pr.get("activityId", ""))

            if not distance or not best_time:
                continue

            run_query(
                """
                MERGE (pr:PersonalRecord {distance_label: $distance})
                SET pr.best_time_s = $best_time,
                    pr.achieved_on = $achieved_on,
                    pr.activity_id = $activity_id
                """,
                {
                    "distance": str(distance),
                    "best_time": float(best_time),
                    "achieved_on": str(achieved_on),
                    "activity_id": activity_id,
                },
            )

            # Link PR to activity if we have it
            if activity_id and activity_id in self._activity_ids:
                run_query(
                    """
                    MATCH (a:Activity {id: $activity_id})
                    MATCH (pr:PersonalRecord {distance_label: $distance})
                    MERGE (a)-[:ACHIEVED_PR]->(pr)
                    """,
                    {"activity_id": activity_id, "distance": str(distance)},
                )
            loaded += 1

        logger.info("Loaded %d PersonalRecord nodes", loaded)
        return loaded

    def load_vo2max_snapshots(self, snapshots: list[dict]) -> int:
        """Load VO2MaxSnapshot nodes and link to nearest activity."""
        loaded = 0
        for snap in snapshots:
            snap_date = snap.get("date", "")
            data = snap.get("data", {})
            if isinstance(data, list) and data:
                data = data[0]
            value = None
            if isinstance(data, dict):
                value = data.get("vo2MaxValue") or data.get("value") or data.get("generic", {}).get("vo2MaxValue")
            if not value or not snap_date:
                continue

            run_query(
                """
                MERGE (v:VO2MaxSnapshot {date: $date})
                SET v.value = $value
                """,
                {"date": snap_date, "value": float(value)},
            )
            loaded += 1

        logger.info("Loaded %d VO2MaxSnapshot nodes", loaded)
        return loaded

    def build_rest_periods(self, activities: list[dict]) -> int:
        """Detect rest periods between activities and create RestPeriod nodes."""
        if len(activities) < 2:
            return 0

        # Sort by start_time
        sorted_acts = sorted(
            [a for a in activities if a.get("start_time")],
            key=lambda a: a["start_time"],
        )

        rest_count = 0
        for i in range(1, len(sorted_acts)):
            prev_date = datetime.fromisoformat(sorted_acts[i - 1]["start_time"][:10]).date()
            curr_date = datetime.fromisoformat(sorted_acts[i]["start_time"][:10]).date()
            gap_days = (curr_date - prev_date).days

            if gap_days >= 2:
                rest_start = (prev_date + timedelta(days=1)).isoformat()
                rest_end = (curr_date - timedelta(days=1)).isoformat()

                run_query(
                    """
                    MERGE (r:RestPeriod {start_date: $start_date, end_date: $end_date})
                    SET r.duration_days = $duration_days
                    """,
                    {
                        "start_date": rest_start,
                        "end_date": rest_end,
                        "duration_days": gap_days - 1,
                    },
                )

                # Link the activity after the rest period
                run_query(
                    """
                    MATCH (a:Activity {id: $activity_id})
                    MATCH (r:RestPeriod {start_date: $start_date})
                    MERGE (a)-[:PRECEDED_BY]->(r)
                    """,
                    {
                        "activity_id": sorted_acts[i]["id"],
                        "start_date": rest_start,
                    },
                )
                rest_count += 1

        logger.info("Created %d RestPeriod nodes", rest_count)
        return rest_count
