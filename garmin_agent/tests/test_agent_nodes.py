"""Tests for agent node logic (mocked LLM and graph)."""
import json
import sys
import os
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage


def make_state(**overrides):
    base = {
        "messages": [HumanMessage(content="How has my VO2 max trended?")],
        "query_plan": "",
        "cypher_queries": [],
        "graph_results": [],
        "analysis": "",
        "final_response": "",
        "retry_count": 0,
        "last_error": None,
    }
    base.update(overrides)
    return base


class TestShouldRetry:
    def test_continues_when_results_exist(self):
        from agent.nodes import should_retry
        state = make_state(
            graph_results=[{"query": "MATCH...", "results": [{"a": 1}], "error": None}],
            retry_count=0,
        )
        assert should_retry(state) == "continue"

    def test_retries_on_error_under_max(self):
        from agent.nodes import should_retry
        state = make_state(
            graph_results=[{"query": "MATCH...", "results": [], "error": "SyntaxError"}],
            retry_count=0,
        )
        assert should_retry(state) == "retry"

    def test_continues_after_max_retries(self):
        from agent.nodes import should_retry
        state = make_state(
            graph_results=[{"query": "MATCH...", "results": [], "error": "SyntaxError"}],
            retry_count=2,
        )
        assert should_retry(state) == "continue"

    def test_retries_on_empty_results(self):
        from agent.nodes import should_retry
        state = make_state(
            graph_results=[{"query": "MATCH...", "results": [], "error": None}],
            retry_count=0,
        )
        assert should_retry(state) == "retry"


class TestExtractJsonArray:
    def test_parses_clean_json_array(self):
        from agent.nodes import _extract_json_array
        text = '["MATCH (a:Activity) RETURN a", "MATCH (w:TrainingWeek) RETURN w"]'
        result = _extract_json_array(text)
        assert len(result) == 2
        assert "MATCH (a:Activity)" in result[0]

    def test_parses_json_in_markdown_block(self):
        from agent.nodes import _extract_json_array
        text = 'Here are the queries:\n```json\n["MATCH (a:Activity) RETURN count(a)"]\n```'
        result = _extract_json_array(text)
        assert len(result) == 1

    def test_returns_empty_on_invalid(self):
        from agent.nodes import _extract_json_array
        result = _extract_json_array("No JSON here at all")
        assert result == []


class TestIncrementRetry:
    def test_increments_counter(self):
        from agent.nodes import increment_retry
        state = make_state(retry_count=1)
        result = increment_retry(state)
        assert result["retry_count"] == 2

    def test_increments_from_zero(self):
        from agent.nodes import increment_retry
        state = make_state(retry_count=0)
        result = increment_retry(state)
        assert result["retry_count"] == 1
