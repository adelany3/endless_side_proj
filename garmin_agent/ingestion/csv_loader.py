"""CSV fallback loader for Garmin Connect activity exports."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

METERS_PER_MILE = 1609.344

# CSV column -> normalized field mapping
CSV_COLUMN_MAP = {
    "Activity Type": "activityType",
    "Date": "startTimeLocal",
    "Title": "title",
    "Distance": "distance_mi_raw",       # already in miles from Garmin CSV
    "Calories": "calories",
    "Time": "duration_str",
    "Avg HR": "averageHR",
    "Max HR": "maxHR",
    "Avg Pace": "avg_pace_str",
    "Best Pace": "best_pace_str",
    "Elev Gain": "elevationGain_ft_raw",  # feet from Garmin CSV
    "Avg Run Cadence": "avgRunCadence",
    "VO2 Max": "vO2MaxValue",
    "Training Effect": "aerobicTrainingEffect",
    "Training Stress Score®": "activityTrainingLoad",
}

ACTIVITY_TYPE_MAP = {
    "Running": "running",
    "Trail Running": "running",
    "Treadmill Running": "running",
    "Cycling": "cycling",
    "Road Cycling": "cycling",
    "Mountain Biking": "cycling",
    "Indoor Cycling": "cycling",
    "Lap Swimming": "swimming",
    "Open Water Swimming": "swimming",
    "Swimming": "swimming",
    "Strength Training": "strength_training",
    "Indoor Rowing": "strength_training",
}


def _pace_str_to_min_mile(pace_str: Optional[str]) -> Optional[float]:
    """Convert 'MM:SS' pace string to decimal minutes per mile."""
    if not pace_str or pd.isna(pace_str):
        return None
    try:
        parts = str(pace_str).split(":")
        if len(parts) == 2:
            return int(parts[0]) + int(parts[1]) / 60
    except (ValueError, AttributeError):
        pass
    return None


def _duration_str_to_seconds(duration_str: Optional[str]) -> Optional[float]:
    """Convert 'HH:MM:SS' or 'MM:SS' to total seconds."""
    if not duration_str or pd.isna(duration_str):
        return None
    try:
        parts = str(duration_str).split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    except (ValueError, AttributeError):
        pass
    return None


def load_csv(filepath: str | Path) -> list[dict]:
    """
    Load and normalize a Garmin Connect Activities CSV export.
    Returns a list of normalized activity dicts (same schema as garmin_client).
    """
    df = pd.read_csv(filepath)
    logger.info("Loaded %d rows from %s", len(df), filepath)

    activities = []
    for idx, row in df.iterrows():
        raw_type = str(row.get("Activity Type", "")).strip()
        normalized_type = ACTIVITY_TYPE_MAP.get(raw_type)
        if not normalized_type:
            continue

        distance_raw = row.get("Distance", 0)
        try:
            distance_mi = float(str(distance_raw).replace(",", "")) if distance_raw else 0.0
        except (ValueError, TypeError):
            distance_mi = 0.0

        elev_raw = row.get("Elev Gain", 0)
        try:
            elevation_ft = float(str(elev_raw).replace(",", "").replace("--", "0")) if elev_raw else 0.0
        except (ValueError, TypeError):
            elevation_ft = 0.0

        def safe_int(val) -> Optional[int]:
            try:
                v = int(float(str(val).replace(",", "")))
                return v if v > 0 else None
            except (ValueError, TypeError):
                return None

        def safe_float(val) -> Optional[float]:
            try:
                v = float(str(val).replace(",", ""))
                return v if v > 0 else None
            except (ValueError, TypeError):
                return None

        activity = {
            "id": str(row.get("Activity ID", f"csv_{idx}")),
            "start_time": str(row.get("Date", "")),
            "activity_type": normalized_type,
            "distance_mi": round(distance_mi, 3),
            "duration_s": _duration_str_to_seconds(row.get("Time")),
            "avg_pace_min_mile": _pace_str_to_min_mile(row.get("Avg Pace")),
            "best_pace_min_mile": _pace_str_to_min_mile(row.get("Best Pace")),
            "avg_hr": safe_int(row.get("Avg HR")),
            "max_hr": safe_int(row.get("Max HR")),
            "avg_cadence": safe_int(row.get("Avg Run Cadence")),
            "elevation_gain_ft": round(elevation_ft, 1),
            "training_load": safe_float(row.get("Training Stress Score®")),
            "aerobic_effect": safe_float(row.get("Training Effect")),
            "calories": safe_int(row.get("Calories")),
            "vo2_max": safe_float(row.get("VO2 Max")),
        }
        activities.append(activity)

    logger.info("Normalized %d supported activities from CSV", len(activities))
    return activities
