"""Ask the Garmin coaching agent a question from the terminal.

Usage:
    poetry run python scripts/ask.py "How am I trending this month?"
    poetry run python scripts/ask.py                # interactive mode
    poetry run python scripts/ask.py -d "..."       # show each agent step
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from agent import AgentState, build_agent_graph

MAX_OUTPUT_LINES = 40
_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def _initial_state(question: str) -> AgentState:
    return {
        "messages": [{"role": "user", "content": question}],
        "final_response": "",
        "tool_calls_log": [],
    }


def _print_step(node: str, update: dict) -> None:
    print("\n" + _c("1;36", f"── {node} ──"))
    if not update:
        print("(no state changes)")
        return

    # Show tool calls made by the agent
    messages = update.get("messages", [])
    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "tool_use":
                print(_c("1;33", f"  tool_call: {block['name']}"))
                inp = block.get("input", {})
                if "query" in inp:
                    print(f"    {inp['query']}")
                else:
                    print(f"    {json.dumps(inp)}")
            elif block.get("type") == "tool_result":
                raw = block.get("content", "")
                try:
                    parsed = json.loads(raw)
                    lines = json.dumps(parsed, indent=2, default=str).splitlines()
                except (json.JSONDecodeError, TypeError):
                    lines = str(raw).splitlines()
                print(_c("1;32", f"  tool_result:"))
                shown = lines[:MAX_OUTPUT_LINES]
                print("\n".join(f"    {l}" for l in shown))
                if len(lines) > MAX_OUTPUT_LINES:
                    print(f"    ... ({len(lines) - MAX_OUTPUT_LINES} more lines)")

    if update.get("final_response"):
        print(_c("1", "  final_response:"), update["final_response"][:200] + "...")


def ask(agent, question: str, debug: bool) -> int:
    try:
        if debug:
            final = None
            for chunk in agent.stream(_initial_state(question), stream_mode="updates"):
                for node, update in chunk.items():
                    _print_step(node, update or {})
                    if update and update.get("final_response"):
                        final = update["final_response"]
            response = final or "I could not find relevant data."
        else:
            result = agent.invoke(_initial_state(question))
            response = result.get("final_response") or "I could not find relevant data."
    except Exception:
        print("\n" + _c("1;31", "Agent error:"), file=sys.stderr)
        traceback.print_exc()
        return 1

    if debug:
        print("\n" + _c("1;32", "── answer ──"))
    print(response)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the Garmin coaching agent a question.")
    parser.add_argument("question", nargs="*", help="Question to ask (omit for interactive mode)")
    parser.add_argument("-d", "--debug", action="store_true",
                        help="Show each agent step: tool calls and results")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show INFO-level logs")
    args = parser.parse_args()

    level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.verbose:
        logging.getLogger("neo4j").setLevel(logging.ERROR)

    agent = build_agent_graph()

    if args.question:
        return ask(agent, " ".join(args.question), args.debug)

    print("Ask about your training data. Ctrl+D or 'exit' to quit.")
    while True:
        try:
            question = input("\n" + _c("1", "> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question:
            ask(agent, question, args.debug)


if __name__ == "__main__":
    sys.exit(main())
