"""The web demo's endpoints, driven by a scripted model: no real model runs in the tests."""

import json
from pathlib import Path

import pytest
from flask import Flask

from agent.llm import Reply, ToolCall
from demo.web import STOPPED, RateLimiter, create_blueprint, load_databases

ROOT = Path(__file__).resolve().parents[1]
DATABASES = load_databases()
QUESTION = {"database": "chinook", "question": "Which 5 artists have the most tracks?"}
SQL = ("SELECT ar.Name, count(*) AS tracks FROM Track t JOIN Album al ON t.AlbumId = al.AlbumId "
       "JOIN Artist ar ON al.ArtistId = ar.ArtistId GROUP BY ar.ArtistId ORDER BY tracks DESC LIMIT 5")


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools):
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def call(name, i, **args):
    return Reply(tool_calls=[ToolCall(f"c{i}", name, json.dumps(args))], prompt_tokens=100, completion_tokens=10)


def client_for(replies=(), factory=None, limiter=None):
    app = Flask(__name__, template_folder=str(ROOT / "templates"))
    app.register_blueprint(create_blueprint(factory or (lambda: Scripted(replies)), databases=DATABASES,
                                            limiter=limiter or RateLimiter(100, 60)))
    return app.test_client()


def events(response):
    """A text/event-stream body as (event, data) pairs; keep-alive comments are skipped."""
    out = []
    for block in response.get_data(as_text=True).split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if lines:
            event = next(line[len("event: "):] for line in lines if line.startswith("event: "))
            data = next(line[len("data: "):] for line in lines if line.startswith("data: "))
            out.append((event, json.loads(data)))
    return out


def test_the_bundled_databases_are_listed():
    [chinook] = client_for().get("/agent/databases").get_json()
    assert chinook["name"] == "chinook" and len(chinook["tables"]) == 11 and len(chinook["examples"]) == 6
    assert {"name": "Artist", "columns": ["ArtistId", "Name"]} in chinook["tables"]
    assert "db" not in chinook


def test_a_question_streams_each_step_then_the_answer():
    client = client_for([call("describe_table", 1, table="Artist"), call("run_sql", 2, sql=SQL),
                         call("submit_sql", 3, sql=SQL)])
    r = client.post("/agent/ask", json=QUESTION)
    assert r.status_code == 200 and r.mimetype == "text/event-stream"
    got = events(r)
    assert [e for e, _ in got] == ["step", "step", "step", "answer"]
    assert [d["tool"] for _, d in got[:3]] == ["describe_table", "run_sql", "submit_sql"]
    assert got[1][1]["output"].startswith("Name | tracks\nIron Maiden | 213")
    answer = got[-1][1]
    assert (answer["ok"], answer["sql"], answer["model_calls"], answer["tokens"]) == (True, SQL, 3, 330)
    assert answer["result"]["columns"] == ["Name", "tracks"] and answer["result"]["rows"][0] == ["Iron Maiden", 213]


def test_a_run_without_an_answer_says_why():
    got = events(client_for([Reply(content="Not sure."), Reply(content="Still not sure.")])
                 .post("/agent/ask", json=QUESTION))
    assert got[-1] == ("answer", {"ok": False, "sql": "", "stop_reason": "no_answer", "model_calls": 2, "tokens": 0,
                                  "seconds": got[-1][1]["seconds"], "message": STOPPED["no_answer"]})


def test_a_failing_model_ends_with_a_message_not_a_crash():
    got = events(client_for([ConnectionError("endpoint down")]).post("/agent/ask", json=QUESTION))
    assert got[-1][0] == "answer" and got[-1][1]["message"] == STOPPED["model_error"]
    assert "endpoint down" not in json.dumps(got)   # details go to the server log, not the page


@pytest.mark.parametrize("body, says", [
    ({"database": "nope", "question": "Hi?"}, "unknown database"),
    ({"database": ["chinook"], "question": "Hi?"}, "unknown database"),
    ({"database": "chinook", "question": "   "}, "ask a question"),
    ({"database": "chinook", "question": 42}, "ask a question"),
    ({"database": "chinook", "question": "x" * 301}, "limited to 300 characters"),
])
def test_bad_requests_are_refused(body, says):
    r = client_for().post("/agent/ask", json=body)
    assert r.status_code == 400 and says in r.get_json()["error"]


def test_each_visitor_gets_a_limited_number_of_questions():
    now = [0.0]
    answer = Reply(content="```sql\nSELECT 1\n```")
    client = client_for(factory=lambda: Scripted([answer] * 5), limiter=RateLimiter(2, 60, clock=lambda: now[0]))

    def ask(ip):
        return client.post("/agent/ask", json=QUESTION, headers={"X-Forwarded-For": f"{ip}, 10.0.0.1"})

    assert [ask("1.1.1.1").status_code for _ in range(2)] == [200, 200]
    refused = ask("1.1.1.1")
    assert refused.status_code == 429 and refused.headers["Retry-After"] == "60"
    assert ask("2.2.2.2").status_code == 200     # another visitor
    now[0] = 61.0
    assert ask("1.1.1.1").status_code == 200     # the window has passed


def test_without_a_model_the_question_is_refused_clearly():
    def no_model():
        raise RuntimeError("no model is configured")

    r = client_for(factory=no_model).post("/agent/ask", json=QUESTION)
    assert r.status_code == 503 and "not configured" in r.get_json()["error"]


def test_the_page_renders():
    r = client_for().get("/agent")
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and 'maxlength="300"' in html and "/agent.js" in html
