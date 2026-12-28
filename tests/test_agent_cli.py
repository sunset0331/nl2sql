"""python -m agent: one question, its steps and the answer."""

import json
import sqlite3

from agent.__main__ import main
from agent.llm import Reply, ToolCall


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools):
        return self.replies.pop(0)


def test_the_cli_prints_the_steps_and_the_answer(tmp_path, capsys):
    db = tmp_path / "s.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript("CREATE TABLE singer (name TEXT); INSERT INTO singer VALUES ('Ana'), ('Bo');")
    conn.commit()
    conn.close()
    replies = [Reply(tool_calls=[ToolCall("a", "describe_table", '{"table": "singer"}')]),
               Reply(tool_calls=[ToolCall("b", "submit_sql", '{"sql": "SELECT count(*) FROM singer"}')])]
    assert main(["How many singers?", "--db", str(db)], model=Scripted(replies)) == 0
    out = capsys.readouterr().out
    assert "1. describe_table(table='singer')" in out and "stopped: submitted after 2 model calls" in out
    assert out.rstrip().endswith("count(*)\n2\n(1 rows)")

    assert main(["How many singers?", "--db", str(db), "--json"], model=Scripted(replies[1:])) == 0
    assert json.loads(capsys.readouterr().out)["sql"] == "SELECT count(*) FROM singer"
