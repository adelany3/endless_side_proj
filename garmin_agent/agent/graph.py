"""LangGraph StateGraph for the ReAct coaching agent."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import agent_node, should_continue, tools_node
from .state import AgentState


def build_agent_graph() -> StateGraph:
    """
    ReAct agent loop:
        START → agent → tools → agent → ... → END
                     ↑_________|  (loops while there are tool calls)
    """
    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()
