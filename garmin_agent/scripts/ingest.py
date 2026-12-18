"""CLI script to ingest Garmin data into Memgraph."""
from __future__ import annotations

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest Garmin data into Memgraph")
    parser.add_argument("--days", type=int, default=730, help="Days of history to ingest (default: 730)")
    parser.add_argument("--csv", type=str, default=None, help="Path to Garmin Activities.csv (skips API)")
    parser.add_argument("--clear", action="store_true", help="Clear the graph before ingesting")
    args = parser.parse_args()

    from graph.loader import GraphLoader

    loader = GraphLoader()

    if args.clear:
        logger.info("Clearing existing graph data...")
        loader.clear_graph()

    loader.initialize_schema()

    if args.csv:
        logger.info("Loading from CSV: %s", args.csv)
        from ingestion.csv_loader import load_csv
        activities = load_csv(args.csv)
    else:
        logger.info("Connecting to Garmin Connect (past %d days)...", args.days)
        from ingestion.garmin_client import GarminClient
        from ingestion.normalizer import normalize_activity

        client = GarminClient()
        client.login()
        raw_activities = client.get_activities(days=args.days)
        activities = [
            norm for raw in raw_activities
            if (norm := normalize_activity(raw)) is not None
        ]
        logger.info("Normalized %d activities", len(activities))

        logger.info("Fetching personal records...")
        try:
            prs = client.get_personal_records()
            pr_count = loader.load_personal_records(prs)
            logger.info("Loaded %d personal records", pr_count)
        except Exception as e:
            logger.warning("Could not load personal records: %s", e)

    activity_count = loader.load_activities(activities)
    rest_count = loader.build_rest_periods(activities)

    if not args.csv:
        from ingestion.normalizer import normalize_splits
        import time

        logger.info("Fetching splits for %d activities...", len(activities))
        total_splits = 0
        for i, activity in enumerate(activities):
            activity_id = activity["id"]
            try:
                raw_splits = client.get_activity_splits(activity_id)
                splits = normalize_splits(raw_splits, activity_id)
                total_splits += loader.load_splits(activity_id, splits)
            except Exception as e:
                logger.warning("Could not load splits for activity %s: %s", activity_id, e)
            if (i + 1) % 10 == 0:
                logger.info("  Processed splits for %d/%d activities", i + 1, len(activities))
            time.sleep(0.3)
        logger.info("Loaded %d Split nodes total", total_splits)

    logger.info("Done. Loaded %d activities, %d rest periods.", activity_count, rest_count)


if __name__ == "__main__":
    main()
