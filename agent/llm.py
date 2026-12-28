"""
The model behind the agent: anything with chat(messages, tools) -> Reply.

OpenAIChat talks to any OpenAI-compatible endpoint with native tool calling: Z.AI, or a
vLLM server (started with --enable-auto-tool-choice and a tool-call parser, e.g. hermes
for Qwen). Tests use a scripted model instead, so no model runs in CI.

Small open models often write a tool call into the reply text instead of the tool-call
channel: Qwen2.5-Coder-7B under vLLM's hermes parser writes a ```json block holding
{"name": ..., "arguments": {...}}. text_tool_calls reads those, so the agent works either way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Collection, Dict, List, Optional, Protocol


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


def text_tool_calls(content: str, names: Collection[str]) -> List[ToolCall]:
    """Tool calls written in reply text: {"name": ..., "arguments": {...}} objects naming a known
    tool, alone or in a list, bare, in a code fence or in <tool_call> tags. Arguments may also be
    a JSON string, or sit under "parameters"; an OpenAI-style {"function": {...}} wrapper is read
    through. Other JSON, and any text around it, is ignored."""
    text, decoder = content or "", json.JSONDecoder()
    calls: List[ToolCall] = []
    i = 0
    while i < len(text):
        if text[i] not in "{[":
            i += 1
            continue
        try:
            value, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        found = [c for c in (_text_call(v, names, len(calls) + k + 1)
                             for k, v in enumerate(value if isinstance(value, list) else [value])) if c]
        calls.extend(found)
        i = end if found else i + 1
    return calls


def _text_call(value, names: Collection[str], n: int) -> Optional[ToolCall]:
    if isinstance(value, dict) and isinstance(value.get("function"), dict):
        value = value["function"]
    if not isinstance(value, dict) or value.get("name") not in names:
        return None
    args = value.get("arguments", value.get("parameters", {}))
    return ToolCall(f"text-{n}", value["name"], args if isinstance(args, str) else json.dumps(args))


class ChatModel(Protocol):
    def chat(self, messages: List[Dict], tools: List[Dict]) -> Reply: ...


class OpenAIChat:
    """A chat model behind an OpenAI-compatible API (settings from config.py by default).

    Busy hosted endpoints answer 429 on a share of calls (Z.AI's free glm-4.7-flash refused about
    half in a row of spaced calls), so the client retries with backoff, honouring Retry-After.
    """

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 temperature: Optional[float] = None, max_tokens: int = 2048, timeout: float = 120.0,
                 max_retries: int = 6):
        from openai import OpenAI

        import config

        self.model = model or config.MODEL_NAME
        self.temperature = config.TEMPERATURE if temperature is None else temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url or config.LLM_BASE_URL, api_key=api_key or config.LLM_API_KEY or "EMPTY",
                             timeout=timeout, max_retries=max_retries)

    def chat(self, messages: List[Dict], tools: List[Dict]) -> Reply:
        r = self.client.chat.completions.create(model=self.model, messages=messages, tools=tools, tool_choice="auto",
                                                temperature=self.temperature, max_tokens=self.max_tokens)
        msg = r.choices[0].message
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])]
        usage = r.usage
        return Reply(msg.content or "", calls, getattr(usage, "prompt_tokens", 0) or 0,
                     getattr(usage, "completion_tokens", 0) or 0)
