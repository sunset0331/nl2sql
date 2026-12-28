"""Ask the agent one question about a SQLite database and watch its steps.

Usage (the model endpoint comes from LLM_BASE_URL, LLM_API_KEY and MODEL_NAME):
    python -m agent --db path/to/file.sqlite "How many customers are from France?"
    python -m agent --db path/to/file.sqlite --json "..."     # the full trace as JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from agent.db import Database
from agent.loop import AgentResult, SQLAgent
from agent.tools import format_result


def render(r: AgentResult, db: Database, width: int = 6) -> str:
    lines = []
    for s in r.steps:
        args = ", ".join(f"{k}={v!r}" for k, v in s.arguments.items())
        out = s.output.splitlines()
        shown = out[:width] + ([f"... ({len(out) - width} more lines)"] if len(out) > width else [])
        lines.append(f"{s.index}. {s.tool}({args})  [{s.seconds:.1f} s]")
        lines += [f"   {line}" for line in shown]
    lines.append(f"\nstopped: {r.stop_reason} after {r.model_calls} model calls, "
                 f"{r.prompt_tokens + r.completion_tokens} tokens, {r.seconds:.1f} s")
    if r.ok:
        lines += [f"\nSQL:\n{r.sql}\n", format_result(db.run(r.sql))]
    else:
        lines.append(f"no answer{': ' + r.error if r.error else ''}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None, model=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("question")
    parser.add_argument("--db", required=True)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--json", action="store_true", help="print the full trace as JSON")
    args = parser.parse_args(argv)
    if model is None:
        from agent.llm import OpenAIChat

        model = OpenAIChat()
    db = Database(args.db)
    r = SQLAgent(model, max_steps=args.max_steps).answer(args.question, db)
    print(json.dumps(r.to_dict(), indent=2, default=str) if args.json else render(r, db))
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
