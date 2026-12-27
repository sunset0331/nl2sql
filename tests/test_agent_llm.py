"""The model adapter: tool-call arguments, history messages, and an OpenAI-style response."""

from types import SimpleNamespace as NS

from agent.llm import OpenAIChat, Reply, ToolCall


def test_tool_call_arguments():
    assert ToolCall("1", "run_sql", '{"sql": "SELECT 1"}').arguments() == {"sql": "SELECT 1"}
    assert ToolCall("1", "list_tables", "").arguments() == {}
    assert ToolCall("1", "run_sql", "{bad").arguments() is None
    assert ToolCall("1", "run_sql", '["SELECT 1"]').arguments() is None   # JSON, but not an object


def test_reply_as_history_message():
    r = Reply("checking", [ToolCall("c1", "describe_table", '{"table": "t"}')])
    assert r.as_message() == {"role": "assistant", "content": "checking", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "describe_table", "arguments": '{"table": "t"}'}}]}
    assert Reply("done").as_message() == {"role": "assistant", "content": "done"}


def test_openai_response_becomes_a_reply(monkeypatch):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        call = NS(id="c9", function=NS(name="run_sql", arguments='{"sql": "SELECT 1"}'))
        return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))],
                  usage=NS(prompt_tokens=120, completion_tokens=8))

    chat = OpenAIChat(model="m", base_url="http://localhost:1/v1", api_key="EMPTY", temperature=0.0)
    monkeypatch.setattr(chat.client.chat.completions, "create", create)
    r = chat.chat([{"role": "user", "content": "q"}], [{"type": "function"}])
    assert r == Reply("", [ToolCall("c9", "run_sql", '{"sql": "SELECT 1"}')], 120, 8)
    assert (sent["model"], sent["tool_choice"], sent["temperature"]) == ("m", "auto", 0.0)
