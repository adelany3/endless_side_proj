"""Tests for the ingestion module."""
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.normalizer import normalize_activity, _speed_to_pace_min_mile, METERS_PER_MILE


class TestNormalizer:
    def test_running_activity_normalized(self):
        raw = {
            "activityId": "12345",
            "startTimeLocal": "2024-06-01T08:00:00",
            "activityType": {"typeKey": "running"},
            "distance": 8046.72,  # 5 miles in meters
            "duration": 2700.0,
            "averageSpeed": 2.98,  # ~9 min/mile
            "maxSpeed": 3.8,
            "averageHR": 155,
            "maxHR": 175,
            "avgRunCadence": 172,
            "elevationGain": 91.44,  # 300 feet in meters
            "activityTrainingLoad": 85.0,
            "aerobicTrainingEffect": 3.2,
            "calories": 450,
            "vO2MaxValue": 51.0,
        }
        result = normalize_activity(raw)

        assert result is not None
        assert result["id"] == "12345"
        assert result["activity_type"] == "running"
        assert abs(result["distance_mi"] - 5.0) < 0.01
        assert result["avg_hr"] == 155
        assert result["avg_cadence"] == 172
        assert abs(result["elevation_gain_ft"] - 300.0) < 1.0
        assert result["avg_pace_min_mile"] is not None
        assert result["avg_pace_min_mile"] > 0

    def test_unsupported_activity_returns_none(self):
        raw = {
            "activityId": "99999",
            "activityType": {"typeKey": "yoga"},
            "distance": 0,
            "duration": 3600,
        }
        assert normalize_activity(raw) is None

    def test_cycling_normalized(self):
        raw = {
            "activityId": "22222",
            "startTimeLocal": "2024-07-15T09:00:00",
            "activityType": {"typeKey": "road_biking"},
            "distance": 40000,  # ~25 miles
            "duration": 5400,
            "averageSpeed": 7.5,
        }
        result = normalize_activity(raw)
        assert result is not None
        assert result["activity_type"] == "cycling"
        assert result["distance_mi"] > 20

    def test_swimming_normalized(self):
        raw = {
            "activityId": "33333",
            "startTimeLocal": "2024-08-01T06:30:00",
            "activityType": {"typeKey": "lap_swimming"},
            "distance": 1500,  # meters
            "duration": 1800,
        }
        result = normalize_activity(raw)
        assert result is not None
        assert result["activity_type"] == "swimming"

    def test_speed_to_pace_conversion(self):
        # 1 mile in 9 minutes = 9.0 min/mile
        # 1 mile = 1609.344m, in 9 min = 540s → speed = 1609.344/540 ≈ 2.980 m/s
        speed = METERS_PER_MILE / (9 * 60)
        pace = _speed_to_pace_min_mile(speed)
        assert abs(pace - 9.0) < 0.01

    def test_zero_speed_returns_none(self):
        assert _speed_to_pace_min_mile(0) is None
        assert _speed_to_pace_min_mile(None) is None

    def test_missing_fields_handled_gracefully(self):
        raw = {
            "activityId": "44444",
            "activityType": {"typeKey": "running"},
        }
        result = normalize_activity(raw)
        assert result is not None
        assert result["distance_mi"] == 0.0
        assert result["avg_hr"] is None


class TestCSVLoader:
    def test_load_csv_parses_rows(self, tmp_path):
        csv_content = """Activity Type,Date,Distance,Calories,Time,Avg HR,Max HR,Avg Pace,Best Pace,Elev Gain,Avg Run Cadence,VO2 Max,Activity ID
Running,2024-01-15 08:00:00,5.02,450,0:45:12,152,172,9:00,7:30,320,174,50.5,111111
Cycling,2024-01-17 09:00:00,25.1,620,1:15:00,145,168,,,250,,42.0,222222
Lap Swimming,2024-01-19 06:30:00,0.93,300,0:30:00,145,165,,,0,,45.0,333333
Yoga,2024-01-20 07:00:00,0.0,120,0:45:00,,,,,0,,,444444
"""
        csv_file = tmp_path / "Activities.csv"
        csv_file.write_text(csv_content)

        from ingestion.csv_loader import load_csv
        activities = load_csv(str(csv_file))

        # Yoga should be filtered out
        assert len(activities) == 3
        types = {a["activity_type"] for a in activities}
        assert "running" in types
        assert "cycling" in types
        assert "swimming" in types

        run = next(a for a in activities if a["activity_type"] == "running")
        assert abs(run["distance_mi"] - 5.02) < 0.01
        assert run["avg_hr"] == 152
        assert run["avg_cadence"] == 174
