"""The model adapter: tool-call arguments, history messages, and an OpenAI-style response."""

from types import SimpleNamespace as NS

from agent.llm import OpenAIChat, Reply, ToolCall, text_tool_calls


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


def test_busy_endpoints_are_retried_with_backoff():
    assert OpenAIChat(base_url="http://localhost:1/v1", api_key="EMPTY").client.max_retries == 6
    assert OpenAIChat(base_url="http://localhost:1/v1", api_key="EMPTY", max_retries=0).client.max_retries == 0


NAMES = {"list_tables", "describe_table", "run_sql", "submit_sql"}


def test_tool_calls_written_in_the_reply_text_are_read():
    # the exact shape Qwen2.5-Coder-7B wrote on Spider: an indented ```json fence
    fenced = ('To check:\n   ```json\n   {\n     "name": "run_sql",\n     "arguments": {\n'
              '       "sql": "SELECT Name FROM stadium WHERE Capacity > 5000;"\n     }\n   }\n   ```')
    [c] = text_tool_calls(fenced, NAMES)
    assert (c.id, c.name, c.arguments()) == ("text-1", "run_sql", {"sql": "SELECT Name FROM stadium WHERE Capacity > 5000;"})

    tagged = '<tool_call>\n{"name": "describe_table", "arguments": {"table": "singer"}}\n</tool_call>'
    assert [(c.name, c.arguments()) for c in text_tool_calls(tagged, NAMES)] == [("describe_table", {"table": "singer"})]

    several = ('[{"name": "describe_table", "parameters": {"table": "a"}}, '
               '{"type": "function", "function": {"name": "submit_sql", "arguments": "{\\"sql\\": \\"SELECT 1\\"}"}}]')
    calls = text_tool_calls(several, NAMES)
    assert [(c.id, c.name, c.arguments()) for c in calls] == [("text-1", "describe_table", {"table": "a"}),
                                                              ("text-2", "submit_sql", {"sql": "SELECT 1"})]
    assert text_tool_calls('{"name": "list_tables"}', NAMES)[0].arguments() == {}


def test_other_text_is_not_a_tool_call():
    assert text_tool_calls('```json\n{"answer": 3}\n```', NAMES) == []
    assert text_tool_calls('{"name": "drop_everything", "arguments": {}}', NAMES) == []   # not one of the tools
    assert text_tool_calls("SELECT [name] FROM t WHERE x IN (1, 2) -- {not json", NAMES) == []
    assert text_tool_calls("", NAMES) == [] and text_tool_calls(None, NAMES) == []
