from __future__ import annotations

"""Small provider abstraction for OpenAI or Anthropic chat completion."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMConfig:
    provider: str
    model: str


class LLMProvider:
    def __init__(self) -> None:
        provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        if provider not in {"openai", "anthropic"}:
            provider = "openai"
        self.provider = provider
        self.model = self._default_model(provider)
        self._client = None

    def _default_model(self, provider: str) -> str:
        if provider == "anthropic":
            return os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
        return os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.provider == "anthropic":
            from anthropic import Anthropic
            self._client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        else:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        return self._client

    def validate(self) -> None:
        if self.provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        if self.provider == "openai" and not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 700) -> str:
        self.validate()
        client = self._get_client()
        if self.provider == "anthropic":
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text.strip()

        response = client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            max_output_tokens=max_tokens,
        )
        return response.output_text.strip()
