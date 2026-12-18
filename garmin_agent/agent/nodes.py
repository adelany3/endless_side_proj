"""LangGraph node functions for the ReAct coaching agent."""
from __future__ import annotations

import logging
import os

from anthropic import Anthropic
from langgraph.graph import END

from .prompts import COACH_SYSTEM
from .state import AgentState
from .tools import TOOL_DEFINITIONS, dispatch_tool

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"


def _serialize_content(content) -> list[dict]:
    """Convert Anthropic SDK content blocks to plain dicts for state storage."""
    result = []
    for block in content:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            result.append({"type": "text", "text": block.text})
        elif block_type == "tool_use":
            result.append({
                "type": "tool_use",
                "id": block.id,
                "name": block.name,
                "input": block.input,
            })
        # thinking blocks are not preserved — not needed for multi-turn tool use
    return result


def agent_node(state: AgentState) -> dict:
    """Call Claude with tool use and return the assistant message."""
    client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    messages = state["messages"]

    logger.info("Agent call with %d messages in history", len(messages))

    response = client.messages.create(
        model=MODEL,
        max_tokens=8096,
        system=COACH_SYSTEM,
        tools=TOOL_DEFINITIONS,
        messages=messages,
    )

    serialized = _serialize_content(response.content)
    assistant_message = {"role": "assistant", "content": serialized}
    update: dict = {"messages": [assistant_message]}

    if response.stop_reason == "end_turn":
        final_text = "".join(
            b["text"] for b in serialized if b.get("type") == "text"
        )
        update["final_response"] = final_text
        logger.info("Agent finished (%d chars)", len(final_text))
    else:
        tool_names = [b["name"] for b in serialized if b.get("type") == "tool_use"]
        logger.info("Agent calling tools: %s", tool_names)

    return update


def tools_node(state: AgentState) -> dict:
    """Execute all tool calls in the last assistant message."""
    last_message = state["messages"][-1]
    tool_results = []
    tool_calls_log = []

    for block in last_message.get("content", []):
        if block.get("type") != "tool_use":
            continue

        name = block["name"]
        inputs = block["input"]
        logger.info("Executing tool %s with inputs: %s", name, inputs)

        output = dispatch_tool(name, inputs)

        tool_results.append({
            "type": "tool_result",
            "tool_use_id": block["id"],
            "content": output,
        })
        tool_calls_log.append({
            "tool": name,
            "input": inputs,
            "output": output,
        })

    return {
        "messages": [{"role": "user", "content": tool_results}],
        "tool_calls_log": tool_calls_log,
    }


MAX_TOOL_CALLS = 15


def should_continue(state: AgentState) -> str:
    """Route to tools if the last assistant message contains tool calls, else END."""
    if len(state.get("tool_calls_log", [])) >= MAX_TOOL_CALLS:
        logger.warning("Hit tool call limit (%d), forcing END", MAX_TOOL_CALLS)
        return END
    last = state["messages"][-1]
    if last["role"] == "assistant":
        content = last.get("content", [])
        if isinstance(content, list) and any(b.get("type") == "tool_use" for b in content):
            return "tools"
    return END
