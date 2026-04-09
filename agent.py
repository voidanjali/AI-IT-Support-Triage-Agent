from __future__ import annotations

"""Core AI IT support triage agent using a ReAct-style loop."""

import json
import re
from dotenv import load_dotenv

from guardrails import GuardrailPipeline
from memory import AgentMemory
from provider import LLMProvider
from tools import TOOL_MAP, get_tool_descriptions

load_dotenv()

MAX_STEPS = 6


class ReActAgent:
    def __init__(self) -> None:
        self.provider = LLMProvider()
        self.memory = AgentMemory()
        self.guards = GuardrailPipeline()

    def _build_system_prompt(self, memory_context: str = "") -> str:
        memory_block = f"\n{memory_context}\n" if memory_context else ""
        return f"""You are an AI IT support triage assistant for enterprise helpdesk workflows.
Your job is to understand a user issue, use tools when helpful, and provide a concise structured final answer.

{memory_block}
Available tools:
{get_tool_descriptions()}

Follow this exact format.
If a tool is needed:
Thought: <brief reasoning>
Action: <tool_name>
Action Input: <tool input>

When ready to answer:
Thought: I now have enough information.
Final Answer: <answer>

Final answers must be practical and structured with these sections when relevant:
- Issue Summary
- Category
- Priority/Severity
- Suggested Next Steps
- Escalate To

Rules:
- Use at most one tool per step.
- Do not invent tool outputs.
- Do not claim certainty when information is missing.
- Ask for missing details only when necessary.
- Prefer enterprise IT support framing over generic chatbot phrasing.
"""

    def _parse_llm_output(self, text: str) -> dict:
        result = {"thought": "", "action": None, "action_input": None, "final_answer": None}
        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|Final Answer:|$)", text, re.DOTALL)
        if thought_match:
            result["thought"] = thought_match.group(1).strip()

        final_match = re.search(r"Final Answer:\s*(.+)", text, re.DOTALL)
        if final_match:
            result["final_answer"] = final_match.group(1).strip()
            return result

        action_match = re.search(r"Action:\s*([a-zA-Z_][\w]*)", text)
        action_input_match = re.search(r"Action Input:\s*(.+?)(?=Thought:|Action:|Final Answer:|$)", text, re.DOTALL)
        if action_match:
            result["action"] = action_match.group(1).strip()
        if action_input_match:
            result["action_input"] = action_input_match.group(1).strip()
        return result

    def _run_tool(self, tool_name: str, tool_input: str) -> str:
        tool = TOOL_MAP.get(tool_name)
        if not tool:
            return f"Unknown tool '{tool_name}'. Available tools: {', '.join(TOOL_MAP.keys())}"
        return tool.execute(tool_input)

    def run(self, query: str, verbose: bool = True) -> str:
        input_check = self.guards.check_input(query)
        if not input_check.passed:
            return f"[Guardrail blocked] {input_check.reason}"

        memory_context = self.memory.build_memory_context()
        scratchpad = ""

        for step in range(1, MAX_STEPS + 1):
            prompt_content = query
            if scratchpad:
                prompt_content = (
                    f"User issue:\n{query}\n\n"
                    f"Scratchpad so far:\n{scratchpad}\n\n"
                    "Continue the ReAct loop."
                )

            llm_output = self.provider.generate(
                system_prompt=self._build_system_prompt(memory_context),
                user_prompt=prompt_content,
                max_tokens=700,
            )
            parsed = self._parse_llm_output(llm_output)

            if verbose:
                print(f"\n[Step {step}]\n{llm_output}\n")

            if parsed["final_answer"]:
                answer = parsed["final_answer"]
                output_check = self.guards.check_output(answer)
                if not output_check.passed:
                    answer = f"[Output filtered] {output_check.reason}"
                else:
                    answer = output_check.sanitized or answer
                self.memory.add_turn("user", query)
                self.memory.add_turn("assistant", answer)
                return answer

            if parsed["action"]:
                observation = self._run_tool(parsed["action"], parsed["action_input"] or "")
                scratchpad += (
                    f"Thought: {parsed['thought']}\n"
                    f"Action: {parsed['action']}\n"
                    f"Action Input: {parsed['action_input'] or ''}\n"
                    f"Observation: {observation}\n\n"
                )
                continue

            scratchpad += f"Thought: {parsed['thought'] or 'Model produced an unstructured step.'}\n"
            scratchpad += f"Observation: {llm_output}\n\n"

        fallback = (
            "Issue Summary: The agent could not complete a full multi-step trace within the step budget.\n"
            "Category: General support\n"
            "Priority/Severity: P3 / medium\n"
            "Suggested Next Steps: Re-run with a shorter issue description or include the exact error message.\n"
            "Escalate To: IT Helpdesk"
        )
        self.memory.add_turn("user", query)
        self.memory.add_turn("assistant", fallback)
        return fallback

    def reset(self) -> None:
        self.memory.reset_session()

    def recall(self, key: str) -> str | None:
        return self.memory.recall(key)

    def remember(self, key: str, value: str) -> None:
        self.memory.remember(key, value)

    def guardrail_stats(self) -> dict:
        return self.guards.stats()
