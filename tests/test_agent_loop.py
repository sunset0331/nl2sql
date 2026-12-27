"""The agent loop, driven by a scripted model: no real model runs in the tests."""

import json
import sqlite3

import pytest

from agent.db import Database
from agent.llm import Reply, ToolCall
from agent.loop import REMINDER, SQLAgent


class Scripted:
    """Plays back replies in order and keeps every conversation it was sent."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def call(name, i, **args):
    return Reply(tool_calls=[ToolCall(f"c{i}", name, json.dumps(args))], prompt_tokens=100, completion_tokens=10)


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(p)
    conn.executescript("""
        CREATE TABLE country (code TEXT PRIMARY KEY, name TEXT);
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, country_code TEXT REFERENCES country(code));
        INSERT INTO country VALUES ('FR', 'France'), ('JP', 'Japan');
        INSERT INTO customer VALUES (1, 'Ana', 'FR'), (2, 'Bo', 'JP'), (3, 'Cy', 'FR');
    """)
    conn.commit()
    conn.close()
    return Database(str(p))


FINAL = "SELECT count(*) FROM customer JOIN country ON country_code = code WHERE country.name = 'France'"


def test_explore_fix_and_submit(db):
    model = Scripted([
        call("describe_table", 1, table="customer"),
        call("find_values", 2, table="country", column="name", text="france"),
        call("run_sql", 3, sql="SELECT count(*) FROM customer WHERE country = 'France'"),   # no such column
        call("run_sql", 4, sql=FINAL),
        call("submit_sql", 5, sql=FINAL),
    ])
    r = SQLAgent(model).answer("How many customers are from France?", db)
    assert (r.ok, r.sql, r.stop_reason, r.model_calls) == (True, FINAL, "submitted", 5)
    assert [s.tool for s in r.steps] == ["describe_table", "find_values", "run_sql", "run_sql", "submit_sql"]
    assert not r.steps[2].ok and "no such column" in r.steps[2].output and r.steps[3].output.startswith("count(*)\n2")
    assert (r.prompt_tokens, r.completion_tokens) == (500, 50)
    first = model.seen[0]
    assert first[0]["role"] == "system" and "customer(id PK, name, country_code)" in first[1]["content"]
    last = model.seen[-1]   # every tool result went back with its call's id
    assert [m["tool_call_id"] for m in last if m["role"] == "tool"] == ["c1", "c2", "c3", "c4"]


def test_a_failed_submission_is_returned_to_the_model(db):
    model = Scripted([call("submit_sql", 1, sql="SELECT nation FROM customer"),
                      call("submit_sql", 2, sql="SELECT name FROM customer")])
    r = SQLAgent(model).answer("Names?", db)
    assert r.sql == "SELECT name FROM customer" and r.stop_reason == "submitted"
    assert "Not submitted" in model.seen[1][-1]["content"]


def test_the_budget_ends_the_run_with_the_last_query_that_ran(db):
    model = Scripted([call("run_sql", 1, sql="SELECT name FROM customer"),
                      call("run_sql", 2, sql="SELECT bad FROM customer"),
                      call("describe_table", 3, table="country")])
    r = SQLAgent(model, max_steps=3).answer("Names?", db)
    assert (r.stop_reason, r.sql, r.ok, r.model_calls) == ("max_steps", "SELECT name FROM customer", True, 3)


def test_sql_in_plain_text_counts_as_a_submission(db):
    model = Scripted([Reply(content="Here it is:\n```sql\nSELECT count(*) FROM customer\n```")])
    r = SQLAgent(model).answer("How many customers?", db)
    assert (r.sql, r.stop_reason, r.steps[0].tool) == ("SELECT count(*) FROM customer", "submitted", "inferred_submit")


def test_one_reminder_then_the_run_ends(db):
    model = Scripted([Reply(content="I think there are three."), Reply(content="Three.")])
    r = SQLAgent(model).answer("How many customers?", db)
    assert (r.stop_reason, r.ok, r.sql) == ("no_answer", False, "")
    assert model.seen[1][-1] == {"role": "user", "content": REMINDER}


def test_bad_arguments_and_a_failing_endpoint_do_not_crash_the_run(db):
    model = Scripted([Reply(tool_calls=[ToolCall("c1", "run_sql", "{not json")]),
                      call("run_sql", 2, sql="SELECT id FROM customer"),
                      ConnectionError("endpoint down")])
    r = SQLAgent(model).answer("Ids?", db)
    assert "not a JSON object" in r.steps[0].output and not r.steps[0].ok
    assert (r.stop_reason, r.sql, r.ok) == ("model_error", "SELECT id FROM customer", True)
    assert "endpoint down" in r.error


def test_several_calls_in_one_reply_are_all_run(db):
    both = Reply(tool_calls=[ToolCall("a", "describe_table", '{"table": "country"}'),
                             ToolCall("b", "submit_sql", '{"sql": "SELECT code FROM country"}')], prompt_tokens=7)
    r = SQLAgent(Scripted([both])).answer("Codes?", db)
    assert [s.tool for s in r.steps] == ["describe_table", "submit_sql"] and r.sql == "SELECT code FROM country"
    assert [s.prompt_tokens for s in r.steps] == [7, 0] and r.prompt_tokens == 7
