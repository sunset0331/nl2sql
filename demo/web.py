"""
The web demo: ask the SQL agent a question about a bundled database and watch it work.

  GET  /agent              the page
  GET  /agent/databases    the bundled databases: tables, columns and example questions
  POST /agent/ask          {"database": "chinook", "question": "..."} -> a text/event-stream:
                           one "step" event per agent step as it happens, then one "answer"
                           event (the SQL, its result and what the run cost) or one "error" event

Limits for a public page: only bundled databases can be queried (no uploads), questions are
at most MAX_QUESTION characters, each visitor gets QUESTIONS_PER_WINDOW questions per WINDOW
seconds, and a question gets at most MAX_STEPS model calls. The model comes from config.py
(LLM_BASE_URL, LLM_API_KEY, MODEL_NAME) and is created on the first question, so the page
loads without one.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Deque, Dict, Iterator, Optional

from flask import Blueprint, Response, jsonify, render_template, request

from agent.db import Database
from agent.llm import ChatModel
from agent.loop import AgentResult, SQLAgent, Step

DATABASES_DIR = Path(__file__).parent / "databases"
MAX_QUESTION = 300          # characters
QUESTIONS_PER_WINDOW = 10   # per visitor
WINDOW = 600.0              # seconds
MAX_STEPS = 8               # model calls per question
RESULT_ROWS = 100           # rows of the answer sent to the page
KEEPALIVE = 15.0            # seconds between keep-alive comments while the model works

STOPPED = {
    "max_steps": "The agent used all its steps without a query that runs.",
    "no_answer": "The agent did not produce a query.",
    "model_error": "The model could not be reached. Try again in a moment.",
}

log = logging.getLogger(__name__)


class RateLimiter:
    """At most `limit` requests per key in any `window` seconds, kept in memory per process."""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> float:
        """0 if the request may go ahead (it is then counted), else the seconds until it may."""
        now = self.clock()
        with self.lock:
            if len(self.hits) > 10_000:   # forget visitors with no recent requests
                for k in [k for k, h in self.hits.items() if not h or now - h[-1] >= self.window]:
                    del self.hits[k]
            hits = self.hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return self.window - (now - hits[0])
            hits.append(now)
            return 0.0


def load_databases(folder: Path = DATABASES_DIR) -> Dict[str, Dict]:
    """Every <folder>/<name>/demo.json and the database file it names, by name."""
    found: Dict[str, Dict] = {}
    for meta in sorted(folder.glob("*/demo.json")):
        info = json.loads(meta.read_text())
        db = Database(str(meta.parent / info["file"]), immutable=True)
        found[meta.parent.name] = {
            "name": meta.parent.name,
            "title": info.get("title", meta.parent.name),
            "description": info.get("description", ""),
            "examples": info.get("examples", []),
            "tables": [{"name": t, "columns": [c[0] for c in db.columns(t)]} for t in db.tables()],
            "db": db,
        }
    return found


def default_model() -> ChatModel:
    import config
    from agent.llm import OpenAIChat

    if not config.LLM_API_KEY:
        raise RuntimeError("no model is configured: set ZAI_API_KEY or LLM_API_KEY")
    return OpenAIChat()


def create_blueprint(model_factory: Callable[[], ChatModel] = default_model,
                     databases: Optional[Dict[str, Dict]] = None, limiter: Optional[RateLimiter] = None,
                     max_steps: int = MAX_STEPS) -> Blueprint:
    bp = Blueprint("agent_demo", __name__)
    dbs = load_databases() if databases is None else databases
    limiter = limiter or RateLimiter(QUESTIONS_PER_WINDOW, WINDOW)
    models: Dict[str, ChatModel] = {}
    model_lock = threading.Lock()

    def model() -> ChatModel:
        with model_lock:
            if "model" not in models:
                models["model"] = model_factory()
            return models["model"]

    @bp.get("/agent")
    def page():
        return render_template("agent.html", max_question=MAX_QUESTION)

    @bp.get("/agent/databases")
    def databases_list():
        return jsonify([{k: v for k, v in d.items() if k != "db"} for d in dbs.values()])

    @bp.post("/agent/ask")
    def ask():
        body = request.get_json(silent=True) or {}
        name, question = body.get("database"), body.get("question")
        if not isinstance(name, str) or name not in dbs:
            return jsonify(error="unknown database"), 400
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="ask a question"), 400
        question = question.strip()
        if len(question) > MAX_QUESTION:
            return jsonify(error=f"questions are limited to {MAX_QUESTION} characters"), 400
        wait = limiter.allow(_client())
        if wait:
            seconds = math.ceil(wait)
            return jsonify(error=f"too many questions; try again in {seconds} s", retry_after=seconds), 429, \
                {"Retry-After": str(seconds)}
        try:
            chat = model()
        except Exception as e:
            log.error("demo model unavailable: %s", e)
            return jsonify(error="the demo's model is not configured"), 503
        return Response(_stream(SQLAgent(chat, max_steps=max_steps), question, dbs[name]["db"]),
                        mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return bp


def _client() -> str:
    """The visitor's address: the first X-Forwarded-For hop behind a proxy such as Vercel's."""
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or request.remote_addr or "unknown"


def _stream(agent: SQLAgent, question: str, db: Database) -> Iterator[str]:
    """Run the agent in a thread and turn its steps into server-sent events as they happen."""
    events: "queue.Queue" = queue.Queue()

    def work():
        try:
            result = agent.answer(question, db, on_step=lambda s: events.put(("step", _step(s))))
            events.put(("answer", _answer(result, db)))
        except Exception:
            log.exception("agent run failed")
            events.put(("error", {"message": "The agent failed on this question."}))
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        try:
            item = events.get(timeout=KEEPALIVE)
        except queue.Empty:
            yield ": keep-alive\n\n"
            continue
        if item is None:
            return
        event, data = item
        yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _step(step: Step) -> Dict:
    return asdict(step)


def _answer(r: AgentResult, db: Database) -> Dict:
    if r.error:
        log.warning("agent stopped (%s): %s", r.stop_reason, r.error)
    out = {"ok": r.ok, "sql": r.sql, "stop_reason": r.stop_reason, "model_calls": r.model_calls,
           "tokens": r.prompt_tokens + r.completion_tokens, "seconds": r.seconds}
    if r.ok:
        res = db.run(r.sql)
        out["result"] = {"columns": res.columns, "rows": [list(row) for row in res.rows[:RESULT_ROWS]],
                         "truncated": res.truncated or len(res.rows) > RESULT_ROWS, "error": res.error}
    else:
        out["message"] = STOPPED.get(r.stop_reason, "No answer.")
    return out
