"""Garmin Connect API wrapper using the garminconnect library."""
import os
import logging
from datetime import date, timedelta
from typing import Optional

from dotenv import load_dotenv
from garminconnect import Garmin

load_dotenv()
logger = logging.getLogger(__name__)

SUPPORTED_ACTIVITY_TYPES = {"running", "cycling", "swimming", "strength_training"}


class GarminClient:
    def __init__(self, email: Optional[str] = None, password: Optional[str] = None):
        self.email = email or os.getenv("GARMIN_EMAIL")
        self.password = password or os.getenv("GARMIN_PASSWORD")
        self._client: Optional[Garmin] = None

    def login(self) -> None:
        if not self.email or not self.password:
            raise ValueError("GARMIN_EMAIL and GARMIN_PASSWORD must be set in .env")
        self._client = Garmin(self.email, self.password)
        self._client.login()
        logger.info("Logged in to Garmin Connect as %s", self.email)

    @property
    def client(self) -> Garmin:
        if self._client is None:
            raise RuntimeError("Not logged in. Call login() first.")
        return self._client

    def get_activities(self, days: int = 730) -> list[dict]:
        """Fetch all activities from the past `days` days."""
        end_date = date.today()
        start_date = end_date - timedelta(days=days)

        logger.info("Fetching activities from %s to %s", start_date, end_date)

        all_activities = []
        offset = 0
        batch_size = 100

        while True:
            batch = self.client.get_activities(offset, batch_size)
            if not batch:
                break

            for activity in batch:
                start_time_str = activity.get("startTimeLocal", "")
                if start_time_str:
                    try:
                        activity_date = date.fromisoformat(start_time_str[:10])
                        if activity_date < start_date:
                            return all_activities
                        if activity_date <= end_date:
                            all_activities.append(activity)
                    except ValueError:
                        pass

            if len(batch) < batch_size:
                break
            offset += batch_size

        logger.info("Fetched %d activities", len(all_activities))
        return all_activities

    def get_activity_details(self, activity_id: str) -> dict:
        return self.client.get_activity(activity_id)

    def get_activity_splits(self, activity_id: str) -> dict:
        return self.client.get_activity_splits(activity_id)

    def get_personal_records(self) -> list[dict]:
        return self.client.get_personal_record()

    def get_vo2max_snapshots(self, days: int = 730) -> list[dict]:
        results = []
        end_date = date.today()
        for i in range(0, days, 7):
            day = end_date - timedelta(days=i)
            try:
                data = self.client.get_vo2max_summary(day.isoformat())
                if data:
                    results.append({"date": day.isoformat(), "data": data})
            except Exception:
                pass
        return results
