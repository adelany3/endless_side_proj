"""Normalize raw Garmin API or CSV activity dicts to a common schema."""
from __future__ import annotations

from typing import Optional

ACTIVITY_TYPE_MAP = {
    "running": "running",
    "trail_running": "running",
    "track_running": "running",
    "treadmill_running": "running",
    "cycling": "cycling",
    "road_biking": "cycling",
    "mountain_biking": "cycling",
    "indoor_cycling": "cycling",
    "lap_swimming": "swimming",
    "open_water_swimming": "swimming",
    "swimming": "swimming",
    "strength_training": "strength_training",
    "fitness_equipment": "strength_training",
    "indoor_rowing": "strength_training",
}

SUPPORTED_TYPES = set(ACTIVITY_TYPE_MAP.values())

METERS_PER_MILE = 1609.344


def _speed_to_pace_min_mile(speed_m_s: Optional[float]) -> Optional[float]:
    """Convert m/s to min/mile pace."""
    if not speed_m_s or speed_m_s <= 0:
        return None
    return (METERS_PER_MILE / speed_m_s) / 60


def _meters_to_miles(meters: Optional[float]) -> Optional[float]:
    if meters is None:
        return None
    return meters / METERS_PER_MILE


def normalize_splits(raw_splits_response: dict, activity_id: str) -> list[dict]:
    """Normalize raw Garmin splits response to a list of split dicts."""
    laps = raw_splits_response.get("lapDTOs", [])
    splits = []
    for i, lap in enumerate(laps):
        distance_m = float(lap.get("distance", 0) or 0)
        elevation_gain_m = float(lap.get("elevationGain", 0) or 0)
        splits.append({
            "id": f"{activity_id}_lap_{i}",
            "activity_id": activity_id,
            "lap_index": i,
            "distance_mi": round(distance_m / METERS_PER_MILE, 3),
            "duration_s": float(lap.get("duration", 0) or 0),
            "avg_pace_min_mile": _speed_to_pace_min_mile(lap.get("averageSpeed")),
            "best_pace_min_mile": _speed_to_pace_min_mile(lap.get("maxSpeed")),
            "avg_hr": int(lap.get("averageHR", 0) or 0) or None,
            "max_hr": int(lap.get("maxHR", 0) or 0) or None,
            "avg_cadence": int(lap.get("averageRunCadence", 0) or 0) or None,
            "elevation_gain_ft": round(elevation_gain_m * 3.28084, 1),
            "stride_length_cm": float(lap.get("strideLength", 0) or 0) or None,
            "vertical_oscillation_cm": float(lap.get("verticalOscillation", 0) or 0) or None,
            "vertical_ratio": float(lap.get("verticalRatio", 0) or 0) or None,
            "ground_contact_time_ms": float(lap.get("groundContactTime", 0) or 0) or None,
            "avg_power_w": int(lap.get("averagePower", 0) or 0) or None,
            "max_power_w": int(lap.get("maxPower", 0) or 0) or None,
        })
    return splits


def normalize_activity(raw: dict) -> Optional[dict]:
    """
    Normalize a raw Garmin API activity dict to the common schema.
    Returns None if the activity type is not supported.
    Distances in miles, pace in min/mile, elevation in feet.
    """
    raw_type = (
        raw.get("activityType", {}).get("typeKey", "")
        if isinstance(raw.get("activityType"), dict)
        else str(raw.get("activityType", "")).lower()
    )
    normalized_type = ACTIVITY_TYPE_MAP.get(raw_type.lower())
    if normalized_type not in SUPPORTED_TYPES:
        return None

    activity_id = str(raw.get("activityId", raw.get("id", "")))
    if not activity_id:
        return None

    avg_speed = raw.get("averageSpeed") or raw.get("avgSpeed")
    max_speed = raw.get("maxSpeed")

    distance_m = float(raw.get("distance", 0) or 0)
    elevation_gain_m = float(raw.get("elevationGain", 0) or 0)

    return {
        "id": activity_id,
        "start_time": raw.get("startTimeLocal", raw.get("startTime", "")),
        "activity_type": normalized_type,
        "distance_mi": round(distance_m / METERS_PER_MILE, 3),
        "duration_s": float(raw.get("duration", 0) or 0),
        "avg_pace_min_mile": _speed_to_pace_min_mile(avg_speed),
        "best_pace_min_mile": _speed_to_pace_min_mile(max_speed),
        "avg_hr": int(raw.get("averageHR", 0) or 0) or None,
        "max_hr": int(raw.get("maxHR", 0) or 0) or None,
        "avg_cadence": int(raw.get("avgRunCadence", raw.get("averageRunningCadenceInStepsPerMinute", 0)) or 0) or None,
        "elevation_gain_ft": round(elevation_gain_m * 3.28084, 1),
        "training_load": float(raw.get("activityTrainingLoad", 0) or 0) or None,
        "aerobic_effect": float(raw.get("aerobicTrainingEffect", 0) or 0) or None,
        "calories": int(raw.get("calories", 0) or 0) or None,
        "vo2_max": float(raw.get("vO2MaxValue", raw.get("vo2MaxValue", 0)) or 0) or None,
    }
