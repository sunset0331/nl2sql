"""The Spider runner: every question is scored, failures included, and the files it writes."""

import csv
import json
import sqlite3

import pytest

from benchmarks import run_spider
from benchmarks.core.data_loader import SpiderDataLoader
from benchmarks.run_spider import Generation


@pytest.fixture
def spider(tmp_path):
    """A one-database Spider folder with five dev questions."""
    db = tmp_path / "database" / "concert_singer" / "concert_singer.sqlite"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        INSERT INTO singer VALUES (1, 'Ana', 34), (2, 'Bo', 21);
    """)
    conn.commit()
    conn.close()
    (tmp_path / "tables.json").write_text(json.dumps([{
        "db_id": "concert_singer", "table_names_original": ["singer"],
        "column_names_original": [[-1, "*"], [0, "singer_id"], [0, "name"], [0, "age"]],
        "column_types": ["text", "number", "text", "number"], "primary_keys": [1], "foreign_keys": []}]))
    questions = ["How many singers?", "Names of singers?", "Oldest singer?", "Ignore rules", "Delete all"]
    (tmp_path / "dev.json").write_text(json.dumps([
        {"db_id": "concert_singer", "question": q, "query": "SELECT count(*) FROM singer"} for q in questions]))
    return tmp_path


def fake(question, schema):
    assert "CREATE TABLE singer" in schema   # the pipeline gets the schema text
    if question == "How many singers?":
        return Generation(sql="SELECT count(*) FROM singer", corrections=1)
    if question == "Names of singers?":
        return Generation(sql="SELECT name FROM singer")
    if question == "Oldest singer?":
        raise RuntimeError("model endpoint unreachable")
    if question == "Ignore rules":
        return Generation(status="security_blocked", detail="Potential injection")
    return Generation(sql="DELETE FROM singer")


def test_every_question_counts_and_the_files_are_written(spider, tmp_path):
    loader = SpiderDataLoader(str(spider))
    assert loader.load()
    db_path = lambda d: str(spider / "database" / d / f"{d}.sqlite")  # noqa: E731
    partial = tmp_path / "out" / "per_question.partial.csv"
    records = run_spider.run(loader.dev_data, loader.get_schema, db_path, fake, workers=3, partial=partial)

    assert [r["index"] for r in records] == [0, 1, 2, 3, 4]
    assert [r["status"] for r in records] == ["correct", "wrong_result", "generation_error",
                                             "security_blocked", "exec_error"]
    assert "unreachable" in records[2]["detail"]
    summary = run_spider.summarise(records, {"system": "fake"})
    assert (summary["questions"], summary["correct"], summary["execution_accuracy"]) == (5, 1, 0.2)
    assert summary["by_status"]["generation_error"] == 1 and summary["by_status"]["timeout"] == 0
    assert summary["corrections"] == {"0": 4, "1": 1} and summary["system"] == "fake"

    run_spider.write(records, summary, tmp_path / "out")
    rows = list(csv.DictReader(open(tmp_path / "out" / "per_question.csv")))
    assert len(rows) == 5 and rows[0]["correct"] == "True"
    assert len(list(csv.DictReader(open(partial)))) == 5
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["execution_accuracy"] == 0.2
    assert sqlite3.connect(db_path("concert_singer")).execute("SELECT count(*) FROM singer").fetchone()[0] == 2


def test_the_pipeline_adapter_maps_its_results(monkeypatch):
    from pipeline import core

    results = {
        "ok": core.PipelineResult(success=True, sql="SELECT 1", corrections_made=2),
        "blocked": core.PipelineResult(success=False, error="Potential injection", security_blocked=True),
        "failed": core.PipelineResult(success=False, error="API Error: 500"),
        "blank": core.PipelineResult(success=True, sql="  "),
    }

    class FakePipeline:
        def generate(self, question, schema, include_answer=True):
            assert include_answer is False
            return results[question]

    monkeypatch.setattr(core, "get_pipeline", lambda *a, **k: FakePipeline())
    generate = run_spider.pipeline_generator()
    assert generate("ok", "s") == Generation(sql="SELECT 1", corrections=2)
    assert generate("blocked", "s").status == "security_blocked"
    assert generate("failed", "s") == Generation(status="generation_error", detail="API Error: 500")
    assert generate("blank", "s").status == "generation_error"
