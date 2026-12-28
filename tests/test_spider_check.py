"""Checks on a Spider copy: identical to the reference, and every gold query runs."""

import sqlite3

from benchmarks.spider_check import compare, gold_queries_run


def test_compare_finds_the_first_difference_and_ignores_spacing():
    ref = [{"db_id": "a", "question": "How many?", "query": "SELECT count(*) FROM t"},
           {"db_id": "a", "question": "Names?", "query": "SELECT name FROM t"}]
    same = [{"db_id": "a", "question": "How  many?", "query": "SELECT count(*)\nFROM t"}, dict(ref[1])]
    assert compare(same, ref)["all_identical"]
    edited = [dict(ref[0]), {"db_id": "a", "question": "Names?", "query": "SELECT name FROM t LIMIT 1"}]
    out = compare(edited, ref)
    assert not out["all_identical"] and out["identical_in_order"] == 1 and out["first_difference"]["index"] == 1
    assert not compare(ref[:1], ref)["all_identical"]   # a missing question


def test_gold_queries_run_lists_failures(tmp_path):
    db = tmp_path / "x.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (name TEXT)")
    conn.commit()
    conn.close()
    dev = [{"db_id": "x", "query": "SELECT name FROM t"}, {"db_id": "x", "query": "SELECT age FROM t"}]
    out = gold_queries_run(dev, lambda _: str(db))
    assert (out["gold_queries"], out["failed"]) == (2, 1) and out["failures"][0]["index"] == 1
