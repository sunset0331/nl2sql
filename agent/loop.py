"""
The agent loop: the model calls tools until it submits a query that runs.

answer(question, db) sends the question with a one-line-per-table overview of the
database, then repeats, up to max_steps model calls:
  - each tool call is executed and its output goes back to the model;
  - a submit_sql that runs ends the run (stop_reason "submitted");
  - a reply with no tool call but a ```sql block is treated as a submission; a reply with
    neither gets one reminder to use the tools, and a second such reply ends the run.
If the run ends without a submission, the last query that ran is the answer.
Every step is recorded (tool, arguments, output, seconds, tokens), so a run can be
replayed and its failures read.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from agent.db import Database
from agent.llm import ChatModel, Reply, ToolCall
from agent.tools import TOOLS, Toolbox, ToolOutput

SYSTEM_PROMPT = """You answer questions about a SQLite database by writing one SQL query.

Work in steps, using the tools:
1. Read the table overview. Use describe_table on the tables you need.
2. When the question names a specific value (a name, place, category or status), use
   find_values to see exactly how it is stored before filtering on it.
3. Run your query with run_sql and check the result answers the question: the right
   columns and only those, a sensible number of rows, the requested order.
4. Call submit_sql with the final query.

Rules: the database is read-only; write SQLite syntax; return only the columns the
question asks for."""

REMINDER = "Use the tools to explore and test your query, and finish by calling submit_sql."
SQL_BLOCK = re.compile(r"```(?:sql)?\s*(.+?)```", re.IGNORECASE | re.DOTALL)


@dataclass
class Step:
    index: int
    tool: str                    # a tool name, "reminder", or "inferred_submit"
    arguments: Dict
    output: str
    ok: bool
    seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class AgentResult:
    question: str
    sql: str = ""
    ok: bool = False             # the answer ran
    stop_reason: str = ""        # submitted, max_steps, no_answer (no tool call twice) or model_error
    steps: List[Step] = field(default_factory=list)
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    error: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


class SQLAgent:
    def __init__(self, model: ChatModel, max_steps: int = 10):
        self.model, self.max_steps = model, max_steps

    def answer(self, question: str, db: Database) -> AgentResult:
        start = time.monotonic()
        box = Toolbox(db)
        result = AgentResult(question)
        messages: List[Dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nTables:\n{db.overview()}"},
        ]
        last_ran: Optional[str] = None
        reminded = False

        for _ in range(self.max_steps):
            t0 = time.monotonic()
            try:
                reply = self.model.chat(messages, TOOLS)
            except Exception as e:   # the endpoint failed: keep whatever ran so far
                result.stop_reason, result.error = "model_error", f"{type(e).__name__}: {e}"[:300]
                break
            result.model_calls += 1
            result.prompt_tokens += reply.prompt_tokens
            result.completion_tokens += reply.completion_tokens
            messages.append(reply.as_message())
            calls = reply.tool_calls or self._inferred(reply)

            if not calls:
                if reminded:
                    result.stop_reason = "no_answer"
                    break
                reminded = True
                messages.append({"role": "user", "content": REMINDER})
                self._record(result, "reminder", {}, ToolOutput(REMINDER), t0, reply)
                continue

            for call in calls:
                out = self._run(box, call)
                if call.id != "inferred":
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": out.text})
                self._record(result, "inferred_submit" if call.id == "inferred" else call.name,
                             call.arguments() or {"raw": call.raw_arguments}, out, t0, reply)
                reply = Reply()   # tokens count once per model call, on its first step
                if out.sql and out.ok:
                    last_ran = out.sql
                if out.final:
                    result.sql, result.ok, result.stop_reason = out.sql, True, "submitted"
                    result.seconds = round(time.monotonic() - start, 2)
                    return result
            if calls and calls[0].id == "inferred":   # a failed inferred submission: tell the model why
                messages.append({"role": "user", "content": f"That query was not accepted:\n{out.text}\n{REMINDER}"})

        if not result.stop_reason:
            result.stop_reason = "max_steps"
        if last_ran:
            result.sql, result.ok = last_ran, True
        result.seconds = round(time.monotonic() - start, 2)
        return result

    @staticmethod
    def _inferred(reply: Reply) -> List[ToolCall]:
        """A ```sql block in a reply without tool calls, as a submission."""
        found = SQL_BLOCK.findall(reply.content or "")
        if not found:
            return []
        return [ToolCall("inferred", "submit_sql", json.dumps({"sql": found[-1].strip()}))]

    @staticmethod
    def _run(box: Toolbox, call: ToolCall) -> ToolOutput:
        args = call.arguments()
        if args is None:
            return ToolOutput(f"ERROR: the arguments to {call.name} were not a JSON object: {call.raw_arguments[:200]}",
                              ok=False)
        return box.call(call.name, args)

    @staticmethod
    def _record(result: AgentResult, tool: str, args: Dict, out: ToolOutput, t0: float, reply: Reply) -> None:
        result.steps.append(Step(len(result.steps) + 1, tool, args, out.text[:2000], out.ok,
                                 round(time.monotonic() - t0, 3), reply.prompt_tokens, reply.completion_tokens))
