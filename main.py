from __future__ import annotations

"""CLI entry point for the AI IT support triage agent."""

import os
import sys

from agent import ReActAgent
from evaluator import run_evaluation

BANNER = """
╔══════════════════════════════════════════════════════════════════════╗
║             AI IT Support Triage Agent (ReAct-style)               ║
║   Tools: Knowledge Base • Ticket Classification • Severity • Time  ║
╚══════════════════════════════════════════════════════════════════════╝

Commands:
  /reset  clear short-term memory
  /eval   run evaluation suite
  /quit   exit
"""

DEMO_QUERIES = [
    "My VPN is not working and I cannot access internal tools.",
    "I am locked out because MFA codes are not working.",
    "My laptop is very slow after the latest update.",
]


def print_provider_hint() -> None:
    provider = os.getenv("LLM_PROVIDER", "openai")
    print(f"Using provider: {provider}")
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY in your environment or .env file.")
    if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY in your environment or .env file.")


def run_demo(agent: ReActAgent) -> None:
    for query in DEMO_QUERIES:
        print(f"\nYou: {query}")
        print(f"Agent: {agent.run(query, verbose=False)}")


def interactive_mode(agent: ReActAgent) -> None:
    print(BANNER)
    print_provider_hint()
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/quit", "quit", "exit", "/exit"}:
            print("Goodbye!")
            break
        if user_input.lower() == "/reset":
            agent.reset()
            print("Short-term memory cleared.")
            continue
        if user_input.lower() == "/eval":
            run_evaluation(agent)
            continue
        if user_input.lower() == "/demo":
            run_demo(agent)
            continue

        answer = agent.run(user_input, verbose=True)
        print(f"Agent: {answer}")


if __name__ == "__main__":
    agent = ReActAgent()
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        run_evaluation(agent)
    elif len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo(agent)
    else:
        interactive_mode(agent)
