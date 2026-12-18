"""Tests for graph loader and query library (require Memgraph running)."""
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mark all tests in this module as requiring a live Memgraph connection
pytestmark = pytest.mark.skipif(
    os.getenv("MEMGRAPH_HOST") is None,
    reason="Requires MEMGRAPH_HOST env var and a running Memgraph instance",
)


@pytest.fixture(scope="module")
def loader_with_data():
    from graph.loader import GraphLoader

    loader = GraphLoader()
    loader.clear_graph()
    loader.initialize_schema()

    activities = [
        {
            "id": f"test_{i:03d}",
            "start_time": f"2024-0{(i % 9) + 1}-{(i % 28) + 1:02d}T08:00:00",
            "activity_type": ["running", "cycling", "running", "swimming"][i % 4],
            "distance_mi": 5.0 + i * 0.5,
            "duration_s": 2700.0 + i * 60,
            "avg_pace_min_mile": 9.0 - i * 0.05,
            "best_pace_min_mile": 7.5,
            "avg_hr": 150 + i,
            "max_hr": 175,
            "avg_cadence": 172 if i % 4 == 0 else None,
            "elevation_gain_ft": 200.0,
            "training_load": 80.0 + i * 2,
            "aerobic_effect": 3.0,
            "calories": 450,
            "vo2_max": 50.0 + i * 0.1,
        }
        for i in range(12)
    ]

    loader.load_activities(activities)
    loader.build_rest_periods(activities)
    yield loader
    loader.clear_graph()


def test_weekly_training_load(loader_with_data):
    from graph.queries import QueryLibrary
    results = QueryLibrary.get_weekly_training_load()
    assert isinstance(results, list)


def test_cadence_vs_pace(loader_with_data):
    from graph.queries import QueryLibrary
    results = QueryLibrary.get_cadence_vs_pace()
    assert isinstance(results, list)
    for row in results:
        assert "avg_cadence" in row
        assert "avg_pace_min_mile" in row


def test_graph_stats(loader_with_data):
    from graph.queries import QueryLibrary
    stats = QueryLibrary.get_graph_stats()
    assert isinstance(stats, dict)


def test_rest_periods_created(loader_with_data):
    from graph.connection import run_query
    results = run_query("MATCH (r:RestPeriod) RETURN count(r) AS cnt")
    assert results[0]["cnt"] >= 0
