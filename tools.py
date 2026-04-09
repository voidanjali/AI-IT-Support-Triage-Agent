from __future__ import annotations

"""Domain tools for the AI IT support triage agent."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import re
from typing import Any


@dataclass
class ToolResult:
    tool_name: str
    output: str


class BaseTool:
    name: str = "base"
    description: str = ""

    def execute(self, tool_input: str) -> str:
        raise NotImplementedError


class KnowledgeBaseTool(BaseTool):
    name = "knowledge_base"
    description = (
        "Looks up enterprise IT support knowledge for common issues like VPN, password reset, Wi-Fi, "
        "laptop performance, MFA, email sync, printer issues, and software installation. Input should be a short issue summary."
    )

    ARTICLES = {
        "vpn": {
            "category": "network access",
            "summary": "Check internet connectivity, verify VPN client is installed, confirm MFA approval, and reconnect after sign-out.",
            "steps": [
                "Confirm the device has working internet access.",
                "Open the VPN client and sign out completely.",
                "Sign in again using corporate credentials.",
                "Approve the MFA prompt on the registered device.",
                "If the connection still fails, collect the exact error message and escalate to network support.",
            ],
            "severity": "medium",
        },
        "password reset": {
            "category": "identity and access",
            "summary": "Use self-service password reset first. If the account is locked, request helpdesk unlock after identity verification.",
            "steps": [
                "Use the self-service password reset portal.",
                "Choose a strong new password that meets policy requirements.",
                "Wait 2 to 5 minutes for directory sync.",
                "If the account is locked, contact the helpdesk for unlock after verification.",
            ],
            "severity": "high",
        },
        "wifi": {
            "category": "network access",
            "summary": "Forget and reconnect to the approved office Wi-Fi network, then confirm certificate or captive portal prompts.",
            "steps": [
                "Forget the saved Wi-Fi network profile.",
                "Reconnect to the approved office SSID.",
                "Complete any certificate or captive portal prompt.",
                "Restart the wireless adapter if the issue continues.",
            ],
            "severity": "medium",
        },
        "laptop slow": {
            "category": "device performance",
            "summary": "Close heavy applications, restart the device, check disk space, and verify whether updates or antivirus scans are running.",
            "steps": [
                "Restart the laptop.",
                "Close unnecessary browser tabs and heavy apps.",
                "Check if disk free space is below 15%.",
                "Check whether system updates or endpoint scans are running.",
                "Escalate if the device remains slow after restart and cleanup.",
            ],
            "severity": "medium",
        },
        "email sync": {
            "category": "communication tools",
            "summary": "Re-authenticate the mail app, verify internet connection, and refresh mailbox policy sync.",
            "steps": [
                "Check internet connectivity.",
                "Remove and re-add the corporate account in the mail client.",
                "Sign in again and approve MFA if prompted.",
                "Refresh mailbox sync or restart the mail app.",
            ],
            "severity": "medium",
        },
        "mfa": {
            "category": "identity and access",
            "summary": "Verify that the registered authenticator device is available and that device time is correct.",
            "steps": [
                "Check that the authenticator app is installed on the registered device.",
                "Ensure device date and time are set automatically.",
                "Try generating a fresh code or approving the push notification.",
                "Use backup codes only if allowed by policy.",
            ],
            "severity": "high",
        },
        "printer": {
            "category": "hardware peripherals",
            "summary": "Check printer power, network status, queue backlog, and whether the correct driver is installed.",
            "steps": [
                "Check that the printer is powered on and connected to the network.",
                "Clear stuck print jobs from the queue.",
                "Set the correct printer as default.",
                "Reinstall or update the printer driver if needed.",
            ],
            "severity": "low",
        },
        "software install": {
            "category": "application support",
            "summary": "Use approved software catalog first. Admin approval may be required for restricted applications.",
            "steps": [
                "Open the approved software catalog or company portal.",
                "Search for the required application.",
                "Install from the approved package if available.",
                "If unavailable, submit a software request with business justification.",
            ],
            "severity": "low",
        },
    }

    def execute(self, tool_input: str) -> str:
        issue = tool_input.strip().lower()
        if not issue:
            return "No issue text provided to knowledge_base tool."

        best_key = None
        for key in self.ARTICLES:
            if key in issue or issue in key:
                best_key = key
                break

        if best_key is None:
            for key in self.ARTICLES:
                parts = key.split()
                if any(part in issue for part in parts):
                    best_key = key
                    break

        if best_key is None:
            return (
                "No exact knowledge-base match found. Ask the user for the error message, affected app, device type, and what changed before the issue started."
            )

        article = self.ARTICLES[best_key]
        return json.dumps({"issue": best_key, **article}, indent=2)


class TicketClassifierTool(BaseTool):
    name = "ticket_classifier"
    description = (
        "Classifies an IT issue into category, priority, and suggested assignment group. "
        "Input should be the user issue summary in plain English."
    )

    RULES = [
        (r"password|mfa|login|locked|account", "identity and access", "P2", "IAM Support"),
        (r"vpn|wifi|network|internet", "network access", "P2", "Network Support"),
        (r"slow|freeze|crash|blue screen|laptop", "device performance", "P3", "Endpoint Support"),
        (r"email|outlook|mail", "communication tools", "P3", "Messaging Support"),
        (r"printer|scan", "hardware peripherals", "P4", "Workplace IT"),
        (r"install|software|application", "application support", "P4", "App Support"),
    ]

    def execute(self, tool_input: str) -> str:
        text = tool_input.strip().lower()
        if not text:
            return "No issue text provided to ticket_classifier tool."

        for pattern, category, priority, assignment_group in self.RULES:
            if re.search(pattern, text):
                return json.dumps(
                    {
                        "category": category,
                        "priority": priority,
                        "assignment_group": assignment_group,
                        "confidence": "rule-based-high",
                    },
                    indent=2,
                )

        return json.dumps(
            {
                "category": "general support",
                "priority": "P3",
                "assignment_group": "IT Helpdesk",
                "confidence": "rule-based-medium",
            },
            indent=2,
        )


class SeverityEstimatorTool(BaseTool):
    name = "severity_estimator"
    description = (
        "Estimates business severity from an IT issue. Input should describe user impact, urgency, and scope."
    )

    def execute(self, tool_input: str) -> str:
        text = tool_input.lower()
        sev = "medium"
        reasons: list[str] = []
        if any(term in text for term in ["entire team", "everyone", "company-wide", "production down", "cannot work"]):
            sev = "critical"
            reasons.append("broad or business-critical impact detected")
        elif any(term in text for term in ["locked out", "cannot login", "vpn not working", "urgent"]):
            sev = "high"
            reasons.append("single-user but work-blocking issue detected")
        elif any(term in text for term in ["slow", "intermittent", "minor", "printer"]):
            sev = "low"
            reasons.append("non-blocking or peripheral issue detected")
        else:
            reasons.append("default medium severity due to limited context")

        return json.dumps({"severity": sev, "reasoning": reasons}, indent=2)


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Safely evaluates simple mathematical expressions. Supports math functions like sqrt, ceil, floor, log, sin, and cos."

    def execute(self, tool_input: str) -> str:
        try:
            allowed: dict[str, Any] = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
            allowed["__builtins__"] = {}
            result = eval(tool_input, allowed, {})  # noqa: S307
            return str(result)
        except Exception as exc:  # pragma: no cover - defensive branch
            return f"Calculator error: {exc}"


class DateTimeTool(BaseTool):
    name = "datetime"
    description = "Returns the current date or time in UTC. Input can be: date, time, or datetime."

    def execute(self, tool_input: str) -> str:
        now = datetime.now(timezone.utc)
        q = tool_input.strip().lower()
        if q == "date":
            return now.strftime("%Y-%m-%d")
        if q == "time":
            return now.strftime("%H:%M:%S UTC")
        return now.strftime("%Y-%m-%d %H:%M:%S UTC")


TOOLS = [
    KnowledgeBaseTool(),
    TicketClassifierTool(),
    SeverityEstimatorTool(),
    CalculatorTool(),
    DateTimeTool(),
]
TOOL_MAP = {tool.name: tool for tool in TOOLS}


def get_tool_descriptions() -> str:
    return "\n".join(f"- {tool.name}: {tool.description}" for tool in TOOLS)
