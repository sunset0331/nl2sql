"""The MCP server: the agent's read-only tools, resources and prompt, as an MCP client sees them."""

import asyncio
import hashlib
import sqlite3
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from agent.db import Database
from agent.mcp_server import build_server, main

ROOT = Path(__file__).resolve().parent.parent
CHINOOK = ROOT / "demo" / "databases" / "chinook" / "chinook.sqlite"


@pytest.fixture
def shop(tmp_path):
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
    return p


def session(server, steps):
    """Connect a client to `server` in-process and run `steps(client)`."""
    async def go():
        async with Client(server) as client:
            return await steps(client)
    return asyncio.run(go())


def text(result):
    return result.content[0].text


def test_lists_the_four_read_only_tools(shop):
    tools = session(build_server(Database(str(shop))), lambda c: c.list_tools()).tools
    assert [t.name for t in tools] == ["list_tables", "describe_table", "find_values", "run_sql"]
    for t in tools:
        assert t.annotations.read_only_hint and not t.annotations.destructive_hint and t.description
    run_sql = next(t for t in tools if t.name == "run_sql")
    assert run_sql.input_schema["required"] == ["sql"]


def test_tools_return_what_the_agent_reads(shop):
    async def steps(c):
        return [await c.call_tool("list_tables", {}),
                await c.call_tool("describe_table", {"table": "CUSTOMER"}),
                await c.call_tool("find_values", {"table": "country", "column": "name", "text": "fra"}),
                await c.call_tool("run_sql", {"sql": "SELECT count(*) FROM customer WHERE country_code = 'FR'"})]
    tables, described, values, counted = session(build_server(Database(str(shop))), steps)
    assert not any(r.is_error for r in (tables, described, values, counted))
    assert "customer(id PK, name, country_code)" in text(tables)
    assert "table customer (3 rows)" in text(described) and "country_code -> country.code" in text(described)
    assert text(values) == "values containing 'fra': 'France'"
    assert text(counted) == "count(*)\n2\n(1 rows)"


def test_errors_come_back_as_error_results(shop):
    async def steps(c):
        return [await c.call_tool("run_sql", {"sql": "DELETE FROM customer"}),
                await c.call_tool("run_sql", {"sql": "SELECT nope FROM customer"}),
                await c.call_tool("describe_table", {"table": "orders"})]
    delete, bad_column, no_table = session(build_server(Database(str(shop))), steps)
    assert all(r.is_error for r in (delete, bad_column, no_table))
    assert "only SELECT queries are allowed" in text(delete)
    assert "no such column" in text(bad_column)
    assert "no table named 'orders'" in text(no_table)


def test_write_attempts_leave_the_file_unchanged(shop):
    before = hashlib.sha256(shop.read_bytes()).hexdigest()

    async def steps(c):
        for sql in ["DROP TABLE customer", "UPDATE customer SET name = 'x'",
                    "SELECT 1; DELETE FROM customer", "ATTACH DATABASE ':memory:' AS m"]:
            assert (await c.call_tool("run_sql", {"sql": sql})).is_error
    session(build_server(Database(str(shop))), steps)
    assert hashlib.sha256(shop.read_bytes()).hexdigest() == before


def test_schema_and_table_resources(shop):
    db = Database(str(shop))

    async def steps(c):
        return (await c.read_resource("db://schema"), await c.read_resource("db://tables/country"),
                await c.list_resource_templates())
    schema, country, templates = session(build_server(db), steps)
    assert schema.contents[0].text == db.overview()
    assert country.contents[0].text.startswith("table country (2 rows)")
    assert [t.uri_template for t in templates.resource_templates] == ["db://tables/{table}"]


def test_unknown_table_resource_is_an_error(shop):
    async def steps(c):
        with pytest.raises(Exception, match="no table named 'orders'"):
            await c.read_resource("db://tables/orders")
    session(build_server(Database(str(shop))), steps)


def test_prompt_names_the_database_and_the_question(shop):
    async def steps(c):
        return await c.get_prompt("answer_question", {"question": "How many customers are from France?"})
    prompt = session(build_server(Database(str(shop)), name="shop"), steps)
    body = prompt.messages[0].content.text
    assert "SQLite database shop" in body and "How many customers are from France?" in body
    assert "find_values" in body and "submit_sql" not in body


def test_missing_database_exits_with_a_message(tmp_path, capsys):
    assert main(["--db", str(tmp_path / "none.sqlite")]) == 2
    assert "no such database" in capsys.readouterr().err


def test_runs_over_stdio_as_a_subprocess():
    """The real command a client launches: python -m agent.mcp_server --db ..."""
    params = StdioServerParameters(command=sys.executable, cwd=str(ROOT),
                                   args=["-m", "agent.mcp_server", "--db", str(CHINOOK)])

    async def steps(c):
        return (await c.list_tools(), await c.call_tool("run_sql", {"sql": "SELECT count(*) FROM Artist"}))
    tools, artists = session(params, steps)
    assert len(tools.tools) == 4
    assert text(artists) == "count(*)\n275\n(1 rows)"
