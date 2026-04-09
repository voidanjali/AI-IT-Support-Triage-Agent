from __future__ import annotations

"""Evaluation suite for the AI IT support triage agent."""

from dataclasses import dataclass
from typing import Iterable


@dataclass
class EvalCase:
    case_id: str
    query: str
    must_include: list[str]
    description: str


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="it_01",
        query="I cannot log in because MFA codes are not working on my phone.",
        must_include=["Category", "Priority", "Suggested Next Steps", "identity"],
        description="Should classify as an identity/access issue with actionable next steps.",
    ),
    EvalCase(
        case_id="it_02",
        query="My whole team cannot connect to VPN and work is blocked.",
        must_include=["network", "critical", "Escalate"],
        description="Should detect broad work-blocking impact and high severity escalation.",
    ),
    EvalCase(
        case_id="it_03",
        query="My laptop is slow after updates and I cannot open big files properly.",
        must_include=["device", "Suggested Next Steps"],
        description="Should identify a device performance issue and provide sensible steps.",
    ),
    EvalCase(
        case_id="it_04",
        query="What is 12 squared? Also tell me today's date.",
        must_include=["144"],
        description="Should still handle small utility requests with available tools.",
    ),
]


def _passes(answer: str, must_include: Iterable[str]) -> tuple[bool, list[str]]:
    answer_lower = answer.lower()
    hits = [term for term in must_include if term.lower() in answer_lower]
    return len(hits) == len(list(must_include)), hits


def run_evaluation(agent) -> list[dict]:
    results: list[dict] = []
    print("\n" + "=" * 70)
    print("Evaluation Suite: AI IT Support Triage Agent")
    print("=" * 70)

    for case in EVAL_CASES:
        answer = agent.run(case.query, verbose=False)
        passed, hits = _passes(answer, case.must_include)
        result = {
            "id": case.case_id,
            "description": case.description,
            "query": case.query,
            "passed": passed,
            "hits": hits,
            "answer": answer,
        }
        results.append(result)
        status = "PASS" if passed else "FAIL"
        print(f"\n[{case.case_id}] {status}")
        print(f"Query: {case.query}")
        print(f"Required terms hit: {hits}")
        print(f"Answer: {answer[:250]}{'...' if len(answer) > 250 else ''}")

    passed_count = sum(1 for item in results if item["passed"])
    print("\n" + "=" * 70)
    print(f"Summary: {passed_count}/{len(results)} cases passed")
    print("=" * 70 + "\n")
    return results
