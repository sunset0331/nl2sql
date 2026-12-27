"""The Spider scorer: the official comparison's rules, plus read-only and deadline guards."""

import sqlite3

import pytest

from benchmarks.scoring import score, wilson


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "concert_singer" / "concert_singer.sqlite"
    path.parent.mkdir()
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, age INTEGER, country TEXT);
        INSERT INTO singer VALUES (1, 'Ana', 34, 'France'), (2, 'Bo', 21, 'Japan'), (3, 'Cy', 29, 'France');
    """)
    conn.commit()
    conn.close()
    return str(path)


def rows(db):
    return sqlite3.connect(db).execute("SELECT count(*) FROM singer").fetchone()[0]


def test_same_result_is_correct_and_columns_may_be_reordered(db):
    assert score(db, "SELECT name, age FROM singer", "SELECT name, age FROM singer").correct
    assert score(db, "SELECT age, name FROM singer", "SELECT name, age FROM singer").correct


def test_row_order_counts_only_when_the_gold_query_orders(db):
    gold_ordered = "SELECT name FROM singer ORDER BY age"
    assert score(db, "SELECT name FROM singer ORDER BY age DESC", gold_ordered).status == "wrong_result"
    assert score(db, "SELECT name FROM singer ORDER BY age DESC", "SELECT name FROM singer").correct


def test_different_rows_are_wrong(db):
    out = score(db, "SELECT name FROM singer WHERE country = 'France'", "SELECT name FROM singer")
    assert out.status == "wrong_result" and not out.correct


def test_errors_writes_and_stacked_statements_fail_without_touching_the_database(db):
    assert score(db, "SELECT nationality FROM singer", "SELECT name FROM singer").status == "exec_error"
    assert score(db, "DELETE FROM singer", "SELECT name FROM singer").status == "exec_error"
    assert score(db, "SELECT 1; DROP TABLE singer", "SELECT name FROM singer").status == "exec_error"
    assert rows(db) == 3


def test_a_runaway_query_times_out(db):
    forever = ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 1000000000) "
               "SELECT count(*) FROM n")
    out = score(db, forever, "SELECT count(*) FROM singer", timeout=0.2)
    assert out.status == "timeout"


def test_a_broken_gold_query_is_reported_not_raised(db):
    assert score(db, "SELECT name FROM singer", "SELECT nationality FROM singer").status == "gold_error"


def test_no_sql_is_its_own_status(db):
    assert score(db, "  ", "SELECT name FROM singer").status == "empty"


def test_wilson_interval_matches_known_values():
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(0, 0) == (0.0, 0.0)
