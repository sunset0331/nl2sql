"""
Execution accuracy for Spider, scored by the official comparison, with guard rails.

score(db_path, predicted, gold) -> Score(status, detail); score.correct is True only for
"correct". Every question gets a status, so failures stay in the denominator:

  correct       same result as the gold query, by the official comparison
  wrong_result  runs, but the result differs
  exec_error    SQLite rejects it: bad syntax, an unknown table or column, more than one
                statement, or any write (the connection is read-only)
  timeout       still running after `timeout` seconds
  empty         no SQL was produced
  gold_error    the gold query itself fails on this database (a data problem, never
                expected on a verified copy of Spider; the official code asserts on it)

Why a first pass before the official code: exec_eval opens the database read-write, and
its asyncio timeout cannot stop a sqlite3 call that is already running. So the predicted
query first runs on a read-only connection whose progress handler aborts it at a
deadline; only queries that finish there go on to the official eval_exec_match.
"""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from benchmarks.vendor.test_suite_sql_eval import exec_eval

STATUSES = ("correct", "wrong_result", "exec_error", "timeout", "empty", "gold_error")


@dataclass(frozen=True)
class Score:
    status: str
    detail: str = ""

    @property
    def correct(self) -> bool:
        return self.status == "correct"


def run_readonly(db_path: str, sql: str, timeout: float = 30.0) -> Tuple[str, object]:
    """Run one query read-only with a deadline: ("ok", rows), ("error", message) or ("timeout", None)."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode(errors="ignore")   # as the official code does
    deadline = time.monotonic() + timeout
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        return "ok", conn.execute(sql).fetchall()
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e) and time.monotonic() > deadline:
            return "timeout", None
        return "error", str(e)
    except (sqlite3.Error, ValueError) as e:   # ValueError: e.g. a NUL character in the text
        return "error", str(e)
    finally:
        conn.close()


def score(db_path: str, predicted: str, gold: str, timeout: float = 30.0) -> Score:
    if not predicted or not predicted.strip():
        return Score("empty")
    runnable = exec_eval.postprocess(exec_eval.replace_cur_year(predicted))   # the official rewrites
    flag, detail = run_readonly(db_path, runnable, timeout)
    if flag == "timeout":
        return Score("timeout", f"over {timeout:g} s")
    if flag == "error":
        return Score("exec_error", str(detail)[:300])
    try:
        same = exec_eval.eval_exec_match(db=db_path, p_str=predicted, g_str=gold, plug_value=False,
                                         keep_distinct=False, progress_bar_for_each_datapoint=False)
    except AssertionError as e:   # the official code asserts that the gold query runs
        return Score("gold_error", str(e)[:300])
    return Score("correct" if same == 1 else "wrong_result")


def wilson(correct: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Wilson score interval for a proportion (95 % by default); (0, 0) when n is 0."""
    if n == 0:
        return 0.0, 0.0
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)
