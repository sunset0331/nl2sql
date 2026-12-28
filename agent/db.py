"""
Read-only access to a SQLite database for the agent, behind three independent guards.

  1. parse      sqlglot must read exactly one statement, and it must be a query: SELECT,
                WITH ... SELECT, or a UNION / INTERSECT / EXCEPT of them. This gives the
                model an error it can act on; it is not the security boundary.
  2. authorize  SQLite's authorizer lets a query read tables, call functions and recurse,
                and denies everything else (any write, ATTACH, PRAGMA) inside the engine,
                whatever the parser concluded.
  3. read-only  the file is opened with mode=ro, so nothing can write even if the first
                two guards were wrong.

Every query also has a deadline (a progress handler aborts it) and a row cap. Schema
introspection (tables, describe, find_values) runs only this module's own SQL, with
identifiers checked against the database's real table and column names.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sqlglot
from sqlglot import exp

# Authorizer actions a query may perform; everything else is denied
ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                   getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
WRITE_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command,
               exp.Pragma, exp.Attach, exp.Detach, exp.TruncateTable, exp.Merge)


@dataclass
class QueryResult:
    columns: List[str] = field(default_factory=list)
    rows: List[Tuple] = field(default_factory=list)
    truncated: bool = False      # more rows existed than max_rows
    error: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.error


def _authorize(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


class Database:
    def __init__(self, path: str, timeout: float = 10.0, max_rows: int = 200, immutable: bool = False):
        """immutable: the file never changes (e.g. a bundled demo database), so SQLite reads it
        without locks or journal files; this works on read-only storage such as a serverless host."""
        if not Path(path).exists():
            raise FileNotFoundError(path)
        self.path, self.timeout, self.max_rows, self.immutable = str(path), timeout, max_rows, immutable
        self._columns: Dict[str, List[str]] = {}

    # connections -----------------------------------------------------------------------
    def _connect(self, guarded: bool) -> sqlite3.Connection:
        uri = Path(self.path).resolve().as_uri() + "?mode=ro" + ("&immutable=1" if self.immutable else "")
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.text_factory = lambda b: b.decode(errors="replace")
        if guarded:
            conn.set_authorizer(_authorize)
        return conn

    def _execute(self, conn: sqlite3.Connection, sql: str, params=(), limit: Optional[int] = None) -> QueryResult:
        start = time.monotonic()
        deadline = start + self.timeout
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cur = conn.execute(sql, params)
            columns = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(limit + 1) if limit is not None else cur.fetchall()
            truncated = limit is not None and len(rows) > limit
            return QueryResult(columns, rows[:limit] if truncated else rows, truncated,
                               seconds=round(time.monotonic() - start, 3))
        except sqlite3.DatabaseError as e:
            message = str(e)
            if "interrupted" in message and time.monotonic() > deadline:
                message = f"query stopped after {self.timeout:g} s; simplify it or add a LIMIT"
            elif "not authorized" in message:
                message = "not authorized: only read-only queries are allowed"
            return QueryResult(error=message, seconds=round(time.monotonic() - start, 3))
        finally:
            conn.close()

    # queries from the model ----------------------------------------------------------------
    def check(self, sql: str) -> Optional[str]:
        """Why `sql` is not a single read-only query, or None if it is."""
        if not sql or not sql.strip():
            return "empty query"
        try:
            statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
        except sqlglot.errors.SqlglotError as e:   # ParseError, and TokenError on e.g. an unclosed quote
            return f"could not parse the SQL: {str(e).splitlines()[0][:200]}"
        if len(statements) != 1:
            return f"send exactly one statement (got {len(statements)})"
        tree = statements[0]
        if not isinstance(tree, (exp.Select, exp.SetOperation)):
            return f"only SELECT queries are allowed (got {tree.key.upper()})"
        bad = next(iter(tree.find_all(*WRITE_NODES)), None)
        if bad is not None:
            return f"only read-only queries are allowed (found {bad.key.upper()})"
        return None

    def run(self, sql: str) -> QueryResult:
        problem = self.check(sql)
        if problem:
            return QueryResult(error=problem)
        return self._execute(self._connect(guarded=True), sql, limit=self.max_rows)

    # schema introspection (this module's own SQL only) ---------------------------------------
    def tables(self) -> List[str]:
        res = self._execute(self._connect(guarded=False),
                            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
        return [r[0] for r in res.rows]

    def table_name(self, name: str) -> Optional[str]:
        """The real name of a table, matched case-insensitively, or None."""
        return next((t for t in self.tables() if t.lower() == str(name).lower()), None)

    def columns(self, table: str) -> List[Tuple[str, str, bool]]:
        """(name, declared type, part of the primary key) for each column."""
        res = self._execute(self._connect(guarded=False), f"PRAGMA table_info({_quote(table)})")
        return [(r[1], r[2] or "", bool(r[5])) for r in res.rows]

    def foreign_keys(self, table: str) -> List[Tuple[str, str, str]]:
        """(column, referenced table, referenced column) for each foreign key."""
        res = self._execute(self._connect(guarded=False), f"PRAGMA foreign_key_list({_quote(table)})")
        return [(r[3], r[2], r[4]) for r in res.rows]

    def describe(self, table: str, samples: int = 3) -> Dict:
        real = self.table_name(table)
        if real is None:
            raise KeyError(f"no table named {table!r}; tables: {', '.join(self.tables())}")
        count = self._execute(self._connect(guarded=False), f"SELECT count(*) FROM {_quote(real)}")
        sample = self._execute(self._connect(guarded=False), f"SELECT * FROM {_quote(real)} LIMIT {int(samples)}")
        return {"table": real, "columns": self.columns(real), "foreign_keys": self.foreign_keys(real),
                "rows": count.rows[0][0] if count.ok else None, "sample_columns": sample.columns,
                "sample_rows": sample.rows}

    def find_values(self, table: str, column: str, text: str, limit: int = 10) -> List:
        """Distinct values of table.column containing `text`, ignoring case."""
        real = self.table_name(table)
        if real is None:
            raise KeyError(f"no table named {table!r}; tables: {', '.join(self.tables())}")
        names = [c[0] for c in self.columns(real)]
        col = next((c for c in names if c.lower() == str(column).lower()), None)
        if col is None:
            raise KeyError(f"no column {column!r} in {real}; columns: {', '.join(names)}")
        pattern = "%" + str(text).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        res = self._execute(self._connect(guarded=False),
                            f"SELECT DISTINCT {_quote(col)} FROM {_quote(real)} "
                            f"WHERE CAST({_quote(col)} AS TEXT) LIKE ? ESCAPE '\\' LIMIT ?", (pattern, int(limit)))
        return [r[0] for r in res.rows]

    def overview(self) -> str:
        """Every table with its columns and foreign keys, one line each: the agent's first view."""
        lines = []
        for t in self.tables():
            cols = ", ".join(f"{n}{' PK' if pk else ''}" for n, _, pk in self.columns(t))
            fks = "; ".join(f"{c} -> {rt}.{rc}" for c, rt, rc in self.foreign_keys(t))
            lines.append(f"{t}({cols})" + (f"  [FK: {fks}]" if fks else ""))
        return "\n".join(lines)
