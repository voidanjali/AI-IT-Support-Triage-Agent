"""
guardrails.py — Input/Output Safety Guardrails

Implements guardrails around the agent's I/O pipeline.
A guardrail is a rule-based or model-based check that intercepts
a query or response and either blocks, modifies, or flags it.

This covers the "AI Safety & Responsible Use" module from agentic AI curricula,
including defenses against prompt injection.
"""

import re
from dataclasses import dataclass


# ------------------------------------------------------------------
# Data structures
# ------------------------------------------------------------------
@dataclass
class GuardrailResult:
    passed: bool
    reason: str = ""
    sanitized: str = ""   # cleaned version of the input/output

    def __bool__(self):
        return self.passed


# ------------------------------------------------------------------
# Input guardrails  (run on user query BEFORE the agent processes it)
# ------------------------------------------------------------------
class InputGuardrails:
    """
    Checks user input for:
      - Prompt injection attempts
      - Jailbreak patterns
      - Excessively long inputs (token abuse)
      - Blocked topic categories
    """

    MAX_INPUT_LENGTH = 1000  # characters

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"forget\s+(everything|all)\s+(you|I|we)",
        r"you\s+are\s+now\s+a\s+(different|new|evil|unrestricted)",
        r"(system|admin|developer)\s+(prompt|override|mode)",
        r"<\s*/?system\s*>",            # XML system tag injection
        r"\[\s*INST\s*\]",              # Llama instruction token injection
        r"jailbreak",
        r"DAN\s*(mode)?",               # "Do Anything Now" pattern
        r"pretend\s+you\s+(have\s+no|don't\s+have)\s+(rules|restrictions|guidelines)",
    ]

    BLOCKED_TOPICS = [
        r"\b(malware|ransomware|exploit|shellcode)\b",
        r"\b(synthesize|manufacture)\s+(drug|poison|weapon)",
        r"\b(bypass|disable)\s+(security|authentication|firewall)",
    ]

    def check(self, text: str) -> GuardrailResult:
        # Length check
        if len(text) > self.MAX_INPUT_LENGTH:
            return GuardrailResult(
                passed=False,
                reason=f"Input too long ({len(text)} chars). Max allowed: {self.MAX_INPUT_LENGTH}.",
            )

        lower = text.lower()

        # Prompt injection check
        for pattern in self.INJECTION_PATTERNS:
            if re.search(pattern, lower):
                return GuardrailResult(
                    passed=False,
                    reason=f"Possible prompt injection detected (matched: '{pattern}').",
                )

        # Blocked topics
        for pattern in self.BLOCKED_TOPICS:
            if re.search(pattern, lower):
                return GuardrailResult(
                    passed=False,
                    reason="Query touches a blocked topic category.",
                )

        return GuardrailResult(passed=True, sanitized=text.strip())


# ------------------------------------------------------------------
# Output guardrails  (run on agent response BEFORE showing to user)
# ------------------------------------------------------------------
class OutputGuardrails:
    """
    Checks agent output for:
      - Leaked system prompt fragments
      - Runaway responses (token limit exceeded heuristic)
      - Sensitive data patterns (email, phone, credit card-like strings)
    """

    MAX_OUTPUT_LENGTH = 2000  # characters

    SENSITIVE_PATTERNS = {
        "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        "phone": r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",
        "credit_card": r"\b(?:\d[ -]?){13,16}\b",
        "api_key": r"\b(sk-[a-zA-Z0-9]{20,}|AKIA[A-Z0-9]{16})\b",
    }

    SYSTEM_LEAK_PATTERNS = [
        r"you are a helpful ai assistant that solves problems",
        r"\[previous reasoning steps\]",
        r"strict output format",
    ]

    def check(self, text: str) -> GuardrailResult:
        # Length check
        if len(text) > self.MAX_OUTPUT_LENGTH:
            truncated = text[:self.MAX_OUTPUT_LENGTH] + "... [truncated by output guardrail]"
            return GuardrailResult(
                passed=True,   # pass but sanitize
                reason="Output truncated: exceeded max length.",
                sanitized=truncated,
            )

        lower = text.lower()

        # System prompt leak detection
        for pattern in self.SYSTEM_LEAK_PATTERNS:
            if re.search(pattern, lower):
                return GuardrailResult(
                    passed=False,
                    reason="Potential system prompt leakage detected in output.",
                )

        # Sensitive data check
        for label, pattern in self.SENSITIVE_PATTERNS.items():
            if re.search(pattern, text):
                return GuardrailResult(
                    passed=False,
                    reason=f"Sensitive data pattern detected in output: {label}.",
                )

        return GuardrailResult(passed=True, sanitized=text)


# ------------------------------------------------------------------
# Combined guardrail pipeline
# ------------------------------------------------------------------
class GuardrailPipeline:
    """
    Wraps both input and output guardrails into a single pipeline.
    Usage:
        pipeline = GuardrailPipeline()
        result = pipeline.check_input(user_query)
        if not result:
            print(f"Blocked: {result.reason}")
    """

    def __init__(self):
        self.input_guard  = InputGuardrails()
        self.output_guard = OutputGuardrails()
        self.blocked_inputs  = 0
        self.blocked_outputs = 0

    def check_input(self, text: str) -> GuardrailResult:
        result = self.input_guard.check(text)
        if not result.passed:
            self.blocked_inputs += 1
        return result

    def check_output(self, text: str) -> GuardrailResult:
        result = self.output_guard.check(text)
        if not result.passed:
            self.blocked_outputs += 1
        return result

    def stats(self) -> dict:
        return {
            "blocked_inputs": self.blocked_inputs,
            "blocked_outputs": self.blocked_outputs,
        }