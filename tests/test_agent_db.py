"""The agent's database layer: queries run, everything else is refused by more than one guard."""

import sqlite3

import pytest

from agent.db import Database, _authorize


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(p)
    conn.executescript("""
        CREATE TABLE country (code TEXT PRIMARY KEY, name TEXT);
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, country_code TEXT REFERENCES country(code));
        INSERT INTO country VALUES ('FR', 'France'), ('JP', 'Japan');
        INSERT INTO customer VALUES (1, 'Ana', 'FR'), (2, 'Bo', 'JP'), (3, 'Cy', 'FR');
    """)
    conn.commit()
    conn.close()
    return str(p)


@pytest.fixture
def db(path):
    return Database(path, timeout=0.5, max_rows=2)


def count(path):
    return sqlite3.connect(path).execute("SELECT count(*) FROM customer").fetchone()[0]


def test_queries_run_with_a_row_cap(db):
    res = db.run("SELECT name FROM customer ORDER BY id")
    assert res.ok and res.columns == ["name"] and res.rows == [("Ana",), ("Bo",)] and res.truncated
    res = db.run("WITH fr AS (SELECT * FROM customer WHERE country_code = 'FR') SELECT count(*) FROM fr")
    assert res.rows == [(2,)] and not res.truncated
    assert db.run("SELECT name FROM country UNION SELECT name FROM customer").ok


@pytest.mark.parametrize("sql, says", [
    ("DELETE FROM customer", "only SELECT"),
    ("UPDATE customer SET name = 'x'", "only SELECT"),
    ("DROP TABLE customer", "only SELECT"),
    ("PRAGMA table_info(customer)", "only SELECT"),
    ("ATTACH 'other.db' AS o", "only SELECT"),
    ("SELECT 1; DELETE FROM customer", "exactly one statement"),
    ("SELEC name FROM customer", "parse"),
    ("SELECT id FROM customer WHERE name LIKE '%Ana", "parse"),   # unclosed quote: a tokenizer error
    ("", "empty"),
])
def test_the_parser_refuses_anything_but_one_query(db, path, sql, says):
    res = db.run(sql)
    assert not res.ok and says in res.error
    assert count(path) == 3


def test_the_engine_refuses_writes_even_without_the_parser(db, path):
    # skip guard 1 and send writes straight to a guarded connection: the authorizer and mode=ro stop them
    for sql in ("DELETE FROM customer", "PRAGMA query_only = 0", "ATTACH 'x.db' AS x"):
        res = db._execute(db._connect(guarded=True), sql)
        assert not res.ok and "not authorized" in res.error
    res = db._execute(db._connect(guarded=False), "DELETE FROM customer")   # no authorizer: mode=ro still holds
    assert not res.ok and "readonly" in res.error.replace(" ", "").lower()
    assert count(path) == 3
    assert _authorize(sqlite3.SQLITE_INSERT, "customer", None, "main", None) == sqlite3.SQLITE_DENY


def test_a_slow_query_is_stopped(db):
    res = db.run("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 1000000000) "
                 "SELECT count(*) FROM n")
    assert not res.ok and "stopped after" in res.error


def test_schema_introspection(db):
    assert db.tables() == ["country", "customer"]
    d = db.describe("CUSTOMER")
    assert d["table"] == "customer" and d["rows"] == 3
    assert d["columns"] == [("id", "INTEGER", True), ("name", "TEXT", False), ("country_code", "TEXT", False)]
    assert d["foreign_keys"] == [("country_code", "country", "code")] and len(d["sample_rows"]) == 3
    assert "customer(id PK, name, country_code)  [FK: country_code -> country.code]" in db.overview()
    with pytest.raises(KeyError, match="tables: country, customer"):
        db.describe("orders")


def test_find_values_ignores_case_and_escapes_wildcards(db):
    assert db.find_values("country", "name", "fran") == ["France"]
    assert db.find_values("country", "NAME", "%") == []          # a literal %, not a wildcard
    with pytest.raises(KeyError, match="columns: code, name"):
        db.find_values("country", "population", "x")


def test_an_immutable_database_reads_from_a_read_only_folder(path, tmp_path):
    import os
    import shutil

    folder = tmp_path / "ro"
    folder.mkdir()
    shutil.copy(path, folder / "shop.sqlite")
    os.chmod(folder / "shop.sqlite", 0o444)
    os.chmod(folder, 0o555)   # like a serverless bundle: no lock or journal files can be created
    try:
        db = Database(str(folder / "shop.sqlite"), immutable=True)
        assert db.run("SELECT count(*) FROM customer").rows == [(3,)]
        assert not db.run("DELETE FROM customer").ok
        assert db.tables()
    finally:
        os.chmod(folder, 0o755)
