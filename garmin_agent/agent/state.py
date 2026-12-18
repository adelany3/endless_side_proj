"""AgentState TypedDict for the ReAct coaching agent."""
from __future__ import annotations

import operator
from typing import Annotated, List, TypedDict


class AgentState(TypedDict):
    # Full conversation in Anthropic API format: {"role": ..., "content": ...}
    messages: Annotated[List[dict], operator.add]

    # Final text response returned to the UI/CLI
    final_response: str

    # Record of every tool call made during this invocation (for the debug panel)
    tool_calls_log: Annotated[List[dict], operator.add]
