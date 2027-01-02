"""
The agent's read-only tools as an MCP server, so any MCP client (Claude Code,
Cursor, VS Code and others) can explore one SQLite database and query it.

Usage:
    python -m agent.mcp_server --db demo/databases/chinook/chinook.sqlite

  tools      list_tables, describe_table, find_values, run_sql: the agent's own tools,
             behind the same three guards (parser, SQLite authorizer, mode=ro). There is
             no submit_sql: the client's model gives the answer itself.
  resources  db://schema (every table, one line each) and db://tables/{table}
  prompt     answer_question: the agent's way of working, as a prompt for the client

The server talks over stdio and serves one database, named on the command line.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Annotated, List, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from agent.db import Database
from agent.tools import TOOLS, Toolbox, ToolOutput, format_table

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False,
                            idempotent_hint=True, open_world_hint=False)
DESCRIPTIONS = {t["function"]["name"]: t["function"]["description"] for t in TOOLS}

ANSWER_PROMPT = """Answer this question about the SQLite database {name}:

{question}

Work in steps with the tools:
1. Call list_tables, then describe_table on the tables you need.
2. When the question names a specific value (a name, place, category or status), use
   find_values to see exactly how it is stored before filtering on it.
3. Run your query with run_sql and check the result answers the question: the right
   columns and only those, a sensible number of rows, the requested order.
4. Reply with the final SQL query and its result.

The database is read-only; write SQLite syntax; return only the columns the question asks for."""

Table = Annotated[str, Field(description="table name (case-insensitive)")]


def _reply(out: ToolOutput) -> CallToolResult:
    """A tool's text as an MCP result; a failed call is flagged as an error the model can read."""
    return CallToolResult(content=[TextContent(type="text", text=out.text)], is_error=not out.ok)


def build_server(db: Database, name: Optional[str] = None) -> MCPServer:
    """An MCP server over `db`. name labels the database for the client (default: the file name)."""
    name = name or Path(db.path).stem
    box = Toolbox(db)
    server = MCPServer(
        name="nl2sql",
        version="0.1.0",
        instructions=(f"Read-only access to the SQLite database {name!r}. Start with list_tables; "
                      "use find_values before filtering on a named value; run_sql runs one SELECT."),
    )

    @server.tool(description=DESCRIPTIONS["list_tables"], annotations=READ_ONLY, structured_output=False)
    def list_tables() -> CallToolResult:
        return _reply(box.call("list_tables", {}))

    @server.tool(description=DESCRIPTIONS["describe_table"], annotations=READ_ONLY, structured_output=False)
    def describe_table(table: Table) -> CallToolResult:
        return _reply(box.call("describe_table", {"table": table}))

    @server.tool(description=DESCRIPTIONS["find_values"], annotations=READ_ONLY, structured_output=False)
    def find_values(table: Table,
                    column: Annotated[str, Field(description="column name (case-insensitive)")],
                    text: Annotated[str, Field(description="text the value contains")]) -> CallToolResult:
        return _reply(box.call("find_values", {"table": table, "column": column, "text": text}))

    @server.tool(description=DESCRIPTIONS["run_sql"], annotations=READ_ONLY, structured_output=False)
    def run_sql(sql: Annotated[str, Field(description="one SQLite SELECT query")]) -> CallToolResult:
        return _reply(box.call("run_sql", {"sql": sql}))

    @server.resource("db://schema", name="schema", mime_type="text/plain",
                     description="Every table with its columns and foreign keys, one line each.")
    def schema() -> str:
        return db.overview() or "the database has no tables"

    @server.resource("db://tables/{table}", name="table", mime_type="text/plain",
                     description="One table's columns, types, keys, row count and sample rows.")
    def table(table: str) -> str:
        try:
            return format_table(db.describe(table))
        except KeyError as e:
            raise ResourceError(e.args[0]) from None

    @server.prompt(description="Answer a question about the database with the tools, step by step.")
    def answer_question(question: str) -> str:
        return ANSWER_PROMPT.format(name=name, question=question)

    return server


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--db", required=True, help="path to a SQLite file")
    parser.add_argument("--name", help="what to call the database (default: the file name)")
    parser.add_argument("--timeout", type=float, default=10.0, help="seconds a query may run")
    parser.add_argument("--max-rows", type=int, default=200, help="rows a query may return")
    args = parser.parse_args(argv)
    try:
        db = Database(args.db, timeout=args.timeout, max_rows=args.max_rows)
    except FileNotFoundError:
        print(f"no such database: {args.db}", file=sys.stderr)
        return 2
    build_server(db, args.name).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
