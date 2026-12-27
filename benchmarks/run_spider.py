"""Run a text-to-SQL system on every Spider dev question and score it by execution.

Usage (from the repo root; the model endpoint comes from LLM_BASE_URL, LLM_API_KEY and
MODEL_NAME, see config.py):
    python -m benchmarks.run_spider --spider-dir <spider_data> --out <folder> \
        [--system pipeline|agent] [--workers 16]

Systems: "pipeline" is the original chain (CoT, SQL, verify-and-correct) given the schema
text; "agent" is agent/, which gets only the database file and explores it with tools.

Writes, in <out>:
  per_question.csv   one row per question in dev.json order: the gold and predicted SQL,
                     a status, the corrections made and the seconds taken
  summary.json       accuracy over all questions with a 95 % interval, counts by status,
                     the model and the run's settings
  traces.jsonl       agent runs only: every step of every question, for failure analysis

Every question counts. Besides the scorer's statuses (benchmarks/scoring.py), a question
can end as generation_error (the pipeline raised or returned no SQL) or security_blocked
(the pipeline's input filter refused a Spider question). Rows are also appended to
per_question.partial.csv as they finish, so an interrupted run keeps its work.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

from benchmarks.core.data_loader import SpiderDataLoader
from benchmarks.scoring import STATUSES, score, wilson

ALL_STATUSES = STATUSES + ("generation_error", "security_blocked")
FIELDS = ["index", "db_id", "question", "gold_sql", "predicted_sql", "status", "correct", "detail",
          "corrections", "model_calls", "tokens", "seconds"]


@dataclass
class Generation:
    sql: str = ""
    status: str = "ok"          # ok, generation_error or security_blocked
    detail: str = ""
    corrections: int = 0        # pipeline: corrections made; agent: queries that failed before the answer
    model_calls: int = 0        # agent only
    tokens: int = 0             # agent only (prompt + completion)
    trace: Optional[Dict] = None


Generator = Callable[[str, str, str], Generation]   # (question, schema text, database path)


def pipeline_generator() -> Generator:
    """The NL2SQL pipeline as it runs in the app, without the plain-English answer."""
    from pipeline.core import get_pipeline

    pipe = get_pipeline()

    def generate(question: str, schema: str, db_path: str = "") -> Generation:
        r = pipe.generate(question, schema, include_answer=False)
        if r.security_blocked:
            return Generation(status="security_blocked", detail=r.error)
        if not r.success or not r.sql.strip():
            return Generation(status="generation_error", detail=r.error or "no SQL returned")
        return Generation(sql=r.sql, corrections=r.corrections_made)

    return generate


def agent_generator(max_steps: int = 10, model=None) -> Generator:
    """The tool-using agent: it gets the database file, not the schema text."""
    from agent.db import Database
    from agent.llm import OpenAIChat
    from agent.loop import SQLAgent

    agent = SQLAgent(model or OpenAIChat(), max_steps=max_steps)

    def generate(question: str, schema: str, db_path: str) -> Generation:
        r = agent.answer(question, Database(db_path))
        failed = sum(1 for st in r.steps if st.tool in ("run_sql", "submit_sql", "inferred_submit") and not st.ok)
        common = dict(corrections=failed, model_calls=r.model_calls, tokens=r.prompt_tokens + r.completion_tokens,
                      trace=r.to_dict())
        if not r.ok:
            return Generation(status="generation_error", detail=f"{r.stop_reason}: {r.error}".strip(": "), **common)
        return Generation(sql=r.sql, detail=r.stop_reason, **common)

    return generate


def evaluate_one(index: int, example: Dict, schema: str, db_path: str, generate: Generator,
                 timeout: float) -> Dict:
    start = time.monotonic()
    try:
        gen = generate(example["question"], schema, db_path)
    except Exception as e:   # one failed call is one wrong answer, not a crashed run
        gen = Generation(status="generation_error", detail=f"{type(e).__name__}: {e}")
    seconds = time.monotonic() - start
    if gen.status == "ok":
        s = score(db_path, gen.sql, example["query"], timeout)
        status, detail = s.status, s.detail
        if gen.detail and not detail:
            detail = gen.detail
    else:
        status, detail = gen.status, gen.detail
    record = {"index": index, "db_id": example["db_id"], "question": example["question"],
              "gold_sql": example["query"], "predicted_sql": gen.sql, "status": status,
              "correct": status == "correct", "detail": (detail or "")[:300],
              "corrections": gen.corrections, "model_calls": gen.model_calls, "tokens": gen.tokens,
              "seconds": round(seconds, 2)}
    if gen.trace is not None:
        record["_trace"] = {"index": index, "status": status, **gen.trace}
    return record


def run(examples: List[Dict], schema_for: Callable[[str], str], db_path_for: Callable[[str], str],
        generate: Generator, workers: int = 8, timeout: float = 30.0,
        partial: Optional[Path] = None, progress_every: int = 50) -> List[Dict]:
    """Evaluate every example; returns one record per example, in input order."""
    lock = threading.Lock()
    records: List[Dict] = []
    traces = partial.parent / "traces.jsonl" if partial else None
    if partial:
        partial.parent.mkdir(parents=True, exist_ok=True)
        with open(partial, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
        traces.unlink(missing_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate_one, i, ex, schema_for(ex["db_id"]), db_path_for(ex["db_id"]),
                               generate, timeout) for i, ex in enumerate(examples)]
        for done in as_completed(futures):
            rec = done.result()
            trace = rec.pop("_trace", None)
            with lock:
                records.append(rec)
                if partial:
                    with open(partial, "a", newline="") as f:
                        csv.DictWriter(f, fieldnames=FIELDS).writerow(rec)
                    if trace is not None:
                        with open(traces, "a") as f:
                            f.write(json.dumps(trace, default=str) + "\n")
                if progress_every and len(records) % progress_every == 0:
                    right = sum(r["correct"] for r in records)
                    print(f"{len(records)}/{len(examples)} done, {right} correct so far", flush=True)
    return sorted(records, key=lambda r: r["index"])


def summarise(records: List[Dict], meta: Dict) -> Dict:
    n, right = len(records), sum(r["correct"] for r in records)
    low, high = wilson(right, n)
    seconds = [r["seconds"] for r in records]
    return {
        **meta,
        "questions": n, "correct": right,
        "execution_accuracy": round(right / n, 4) if n else None,
        "execution_accuracy_95ci": [round(low, 4), round(high, 4)],
        "by_status": {s: sum(r["status"] == s for r in records) for s in ALL_STATUSES},
        "corrections": {str(k): sum(r["corrections"] == k for r in records)
                        for k in sorted({r["corrections"] for r in records})},
        "model_calls_mean": round(statistics.mean(r["model_calls"] for r in records), 2) if n else None,
        "tokens_mean": round(statistics.mean(r["tokens"] for r in records)) if n else None,
        "seconds_median": round(statistics.median(seconds), 2) if seconds else None,
        "seconds_p90": round(statistics.quantiles(seconds, n=10)[-1], 2) if len(seconds) >= 2 else None,
    }


def write(records: List[Dict], summary: Dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(records)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spider-dir", required=True, type=Path, help="folder with dev.json, tables.json, database/")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8, help="questions in flight at once")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds a predicted query may run")
    parser.add_argument("--limit", type=int, default=None, help="first N questions only (smoke tests)")
    parser.add_argument("--system", choices=("pipeline", "agent"), default="pipeline")
    parser.add_argument("--max-steps", type=int, default=10, help="agent: model calls per question")
    parser.add_argument("--label", default=None, help="name of the run, for the summary (default: --system)")
    args = parser.parse_args()

    loader = SpiderDataLoader(str(args.spider_dir))
    if not loader.load():
        raise SystemExit(f"Spider data not found in {args.spider_dir}")
    examples = loader.dev_data[: args.limit] if args.limit else loader.dev_data
    db_path_for = lambda db_id: str(args.spider_dir / "database" / db_id / f"{db_id}.sqlite")  # noqa: E731

    from config import LLM_BASE_URL, MAX_CORRECTION_ATTEMPTS, MAX_NEW_TOKENS, MODEL_NAME, TEMPERATURE

    started = datetime.now(timezone.utc)
    generator = agent_generator(args.max_steps) if args.system == "agent" else pipeline_generator()
    records = run(examples, loader.get_schema, db_path_for, generator, args.workers, args.timeout,
                  partial=args.out / "per_question.partial.csv")
    meta = {"system": args.system, "label": args.label or args.system, "model": MODEL_NAME, "endpoint_host": urlparse(LLM_BASE_URL).hostname,
            "temperature": TEMPERATURE, "max_new_tokens": MAX_NEW_TOKENS,
            "max_correction_attempts": MAX_CORRECTION_ATTEMPTS if args.system == "pipeline" else None,
            "max_steps": args.max_steps if args.system == "agent" else None, "dataset": "Spider 1.0 dev",
            "dev_questions_in_file": len(loader.dev_data), "limit": args.limit,
            "comparison": "official test-suite-sql-eval exec match (commit e97acc5), original databases",
            "query_timeout_seconds": args.timeout, "workers": args.workers,
            "code_commit": os.environ.get("CODE_COMMIT", "unknown"),
            "started_utc": started.isoformat(timespec="seconds"),
            "minutes": round((datetime.now(timezone.utc) - started).total_seconds() / 60, 1)}
    summary = summarise(records, meta)
    write(records, summary, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
