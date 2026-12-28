"""
The agent's tools, as OpenAI-style function definitions, and their execution.

  list_tables      every table with its columns and foreign keys
  describe_table   one table: column types, keys, row count and a few sample rows
  find_values      how a value is actually stored, e.g. 'France' vs 'FR'
  run_sql          run a read-only query and see (part of) its result
  submit_sql       the final answer: it is run first, and accepted only if it runs

Every call returns a ToolOutput whose text is what the model reads next. Errors are
returned as text too, so a bad call costs a step instead of ending the run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from agent.db import Database, QueryResult

SHOWN_ROWS = 20        # rows of a result the model sees
CELL_CHARS = 60        # characters of one value the model sees


def _function(name: str, description: str, properties: Dict, required: List[str]) -> Dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties,
                                                            "required": required}}}


TOOLS = [
    _function("list_tables", "List every table with its columns and foreign keys.", {}, []),
    _function("describe_table", "Show one table's columns, types, keys, row count and sample rows.",
              {"table": {"type": "string"}}, ["table"]),
    _function("find_values", "Find distinct values in a column that contain some text (case-insensitive). "
              "Use it to see how names, places or categories are stored before filtering on them.",
              {"table": {"type": "string"}, "column": {"type": "string"}, "text": {"type": "string"}},
              ["table", "column", "text"]),
    _function("run_sql", "Run one read-only SQLite query and see its result (first rows only).",
              {"sql": {"type": "string"}}, ["sql"]),
    _function("submit_sql", "Submit the final SQLite query that answers the question. It is run first; "
              "if it fails you get the error and can fix it.", {"sql": {"type": "string"}}, ["sql"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


@dataclass
class ToolOutput:
    text: str
    ok: bool = True
    sql: Optional[str] = None              # set by run_sql and submit_sql
    result: Optional[QueryResult] = None
    final: bool = False                    # a submit_sql that ran


def _cell(value) -> str:
    text = "NULL" if value is None else str(value)
    return text if len(text) <= CELL_CHARS else text[: CELL_CHARS - 3] + "..."


def format_result(res: QueryResult) -> str:
    if not res.ok:
        return f"ERROR: {res.error}"
    if not res.rows:
        return f"0 rows (columns: {', '.join(res.columns)}). If rows were expected, check the filters and values."
    lines = [" | ".join(res.columns)] + [" | ".join(_cell(v) for v in row) for row in res.rows[:SHOWN_ROWS]]
    more = len(res.rows) - SHOWN_ROWS
    total = f"{len(res.rows)}{'+' if res.truncated else ''} rows"
    if more > 0 or res.truncated:
        lines.append(f"... {total} in all, first {min(SHOWN_ROWS, len(res.rows))} shown")
    else:
        lines.append(f"({total})")
    return "\n".join(lines)


def format_table(d: Dict) -> str:
    cols = "\n".join(f"  {n} {t}{' PRIMARY KEY' if pk else ''}" for n, t, pk in d["columns"])
    fks = "\n".join(f"  {c} -> {rt}.{rc}" for c, rt, rc in d["foreign_keys"]) or "  none"
    sample = format_result(QueryResult(d["sample_columns"], d["sample_rows"]))
    return f"table {d['table']} ({d['rows']} rows)\ncolumns:\n{cols}\nforeign keys:\n{fks}\nsample rows:\n{sample}"


class Toolbox:
    def __init__(self, db: Database):
        self.db = db

    def call(self, name: str, args: Dict) -> ToolOutput:
        try:
            if name == "list_tables":
                return ToolOutput(self.db.overview() or "the database has no tables")
            if name == "describe_table":
                return ToolOutput(format_table(self.db.describe(args["table"])))
            if name == "find_values":
                values = self.db.find_values(args["table"], args["column"], args["text"])
                shown = ", ".join(repr(v) for v in values)
                return ToolOutput(f"values containing {args['text']!r}: {shown}" if values
                                  else f"no values containing {args['text']!r}")
            if name in ("run_sql", "submit_sql"):
                sql = str(args["sql"])
                res = self.db.run(sql)
                text = format_result(res)
                if name == "submit_sql":
                    text = ("submitted:\n" + text) if res.ok else (text + "\nNot submitted; fix the query and submit again.")
                return ToolOutput(text, ok=res.ok, sql=sql, result=res, final=(name == "submit_sql" and res.ok))
            return ToolOutput(f"ERROR: unknown tool {name!r}; tools: {', '.join(TOOL_NAMES)}", ok=False)
        except KeyError as e:   # a missing argument, or an unknown table or column
            message = e.args[0] if e.args and " " in str(e.args[0]) else f"missing argument {e}"
            return ToolOutput(f"ERROR: {message}", ok=False)
