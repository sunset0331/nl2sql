"""The agent's tools: what the model reads back from each call, errors included."""

import sqlite3

import pytest

from agent.db import Database, QueryResult
from agent.tools import TOOL_NAMES, TOOLS, Toolbox, format_result


@pytest.fixture
def box(tmp_path):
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
    return Toolbox(Database(str(p)))


def test_tool_definitions_are_well_formed():
    assert TOOL_NAMES == ["list_tables", "describe_table", "find_values", "run_sql", "submit_sql"]
    for t in TOOLS:
        params = t["function"]["parameters"]
        assert t["type"] == "function" and set(params["required"]) <= set(params["properties"])


def test_exploration_tools(box):
    assert "customer(id PK, name, country_code)" in box.call("list_tables", {}).text
    text = box.call("describe_table", {"table": "customer"}).text
    assert "table customer (3 rows)" in text and "country_code -> country.code" in text and "Ana" in text
    assert box.call("find_values", {"table": "country", "column": "name", "text": "fra"}).text == \
        "values containing 'fra': 'France'"
    assert "no values" in box.call("find_values", {"table": "country", "column": "name", "text": "Spain"}).text


def test_run_and_submit(box):
    out = box.call("run_sql", {"sql": "SELECT name FROM customer WHERE country_code = 'FR'"})
    assert out.ok and not out.final and out.text.splitlines() == ["name", "Ana", "Cy", "(2 rows)"]
    out = box.call("submit_sql", {"sql": "SELECT count(*) FROM customer"})
    assert out.final and out.sql == "SELECT count(*) FROM customer" and out.text.startswith("submitted:")
    out = box.call("submit_sql", {"sql": "SELECT nation FROM customer"})
    assert not out.ok and not out.final and "no such column" in out.text and "fix the query" in out.text


def test_errors_come_back_as_text(box):
    assert "tables: country, customer" in box.call("describe_table", {"table": "orders"}).text
    assert "missing argument" in box.call("run_sql", {}).text
    assert "unknown tool" in box.call("drop_everything", {}).text
    assert "only SELECT" in box.call("run_sql", {"sql": "DELETE FROM customer"}).text


def test_results_say_when_they_are_empty_or_cut_short():
    assert format_result(QueryResult(["n"], [])).startswith("0 rows (columns: n)")
    many = format_result(QueryResult(["n"], [(i,) for i in range(25)], truncated=True))
    assert many.splitlines()[-1] == "... 25+ rows in all, first 20 shown" and len(many.splitlines()) == 22
    assert format_result(QueryResult(["t"], [("x" * 100,)])).splitlines()[1].endswith("...")
