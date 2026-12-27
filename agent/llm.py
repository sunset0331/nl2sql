"""
The model behind the agent: anything with chat(messages, tools) -> Reply.

OpenAIChat talks to any OpenAI-compatible endpoint with native tool calling: Z.AI, or a
vLLM server (started with --enable-auto-tool-choice and a tool-call parser, e.g. hermes
for Qwen). Tests use a scripted model instead, so no model runs in CI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    raw_arguments: str

    def arguments(self) -> Optional[Dict]:
        """The parsed arguments, or None if they are not a JSON object."""
        try:
            value = json.loads(self.raw_arguments or "{}")
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None


@dataclass
class Reply:
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def as_message(self) -> Dict:
        """The reply as an assistant message for the conversation history."""
        message: Dict = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [{"id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": c.raw_arguments}}
                                     for c in self.tool_calls]
        return message


class ChatModel(Protocol):
    def chat(self, messages: List[Dict], tools: List[Dict]) -> Reply: ...


class OpenAIChat:
    """A chat model behind an OpenAI-compatible API (settings from config.py by default)."""

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 temperature: Optional[float] = None, max_tokens: int = 2048, timeout: float = 120.0):
        from openai import OpenAI

        import config

        self.model = model or config.MODEL_NAME
        self.temperature = config.TEMPERATURE if temperature is None else temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url or config.LLM_BASE_URL, api_key=api_key or config.LLM_API_KEY or "EMPTY",
                             timeout=timeout)

    def chat(self, messages: List[Dict], tools: List[Dict]) -> Reply:
        r = self.client.chat.completions.create(model=self.model, messages=messages, tools=tools, tool_choice="auto",
                                                temperature=self.temperature, max_tokens=self.max_tokens)
        msg = r.choices[0].message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])]
        usage = r.usage
        return Reply(msg.content or "", calls, getattr(usage, "prompt_tokens", 0) or 0,
                     getattr(usage, "completion_tokens", 0) or 0)
