"""Load sample activities into Memgraph for dev/test without a Garmin account."""
from __future__ import annotations

import os
import sys
from datetime import date, timedelta
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from graph.loader import GraphLoader

random.seed(42)

ACTIVITY_TYPES = ["running", "cycling", "swimming", "strength_training"]

def make_activity(idx: int, start_date: date) -> dict:
    activity_type = random.choices(
        ACTIVITY_TYPES, weights=[0.55, 0.25, 0.12, 0.08], k=1
    )[0]

    base_pace = random.uniform(7.5, 10.5)  # min/mile
    base_hr = random.randint(130, 165)
    base_dist = random.uniform(3.0, 12.0) if activity_type == "running" else random.uniform(5.0, 30.0)

    return {
        "id": f"seed_{idx:04d}",
        "start_time": start_date.isoformat() + "T07:00:00",
        "activity_type": activity_type,
        "distance_mi": round(base_dist, 2),
        "duration_s": round(base_dist * base_pace * 60),
        "avg_pace_min_mile": round(base_pace + random.gauss(0, 0.5), 2) if activity_type in ("running", "cycling") else None,
        "best_pace_min_mile": round(base_pace - random.uniform(0.3, 1.0), 2) if activity_type in ("running", "cycling") else None,
        "avg_hr": base_hr + random.randint(-5, 5),
        "max_hr": base_hr + random.randint(10, 25),
        "avg_cadence": random.randint(160, 185) if activity_type == "running" else None,
        "elevation_gain_ft": round(random.uniform(50, 800), 1),
        "training_load": round(random.uniform(30, 180), 1),
        "aerobic_effect": round(random.uniform(1.5, 4.5), 1),
        "calories": random.randint(300, 900),
        "vo2_max": round(random.uniform(45.0, 55.0) + idx * 0.005, 1),
    }


def main():
    today = date.today()
    activities = []
    day_offset = 0

    # Generate ~200 activities over 2 years with rest days scattered in
    for i in range(200):
        gap = random.choices([1, 1, 1, 2, 3, 7], weights=[40, 30, 15, 10, 4, 1], k=1)[0]
        day_offset += gap
        activity_date = today - timedelta(days=730 - day_offset)
        if activity_date > today:
            break
        activities.append(make_activity(i, activity_date))

    loader = GraphLoader()
    loader.clear_graph()
    loader.initialize_schema()
    count = loader.load_activities(activities)
    rest_count = loader.build_rest_periods(activities)

    # Add a few fake PRs
    prs = [
        {"distance": "5K", "best_time": 1380.0, "achieved_on": (today - timedelta(days=90)).isoformat(), "activity_id": "seed_0050"},
        {"distance": "10K", "best_time": 2880.0, "achieved_on": (today - timedelta(days=60)).isoformat(), "activity_id": "seed_0100"},
        {"distance": "Half Marathon", "best_time": 6300.0, "achieved_on": (today - timedelta(days=30)).isoformat(), "activity_id": "seed_0150"},
    ]
    # Map to loader format
    loader_prs = [
        {"distance": p["distance"], "value": p["best_time"], "achievedDate": p["achieved_on"], "activityId": p["activity_id"]}
        for p in prs
    ]
    loader.load_personal_records(loader_prs)

    print(f"Seeded {count} activities, {rest_count} rest periods, {len(prs)} PRs into Memgraph.")


if __name__ == "__main__":
    main()
