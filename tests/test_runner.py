"""The safe runner: correct results for good queries, refusal for everything else."""

from pathlib import Path

import pytest

from execreward.config import RunnerLimits
from execreward.runner import Database, Status, run_on_all, run_query

DB = Database(
    table="orders",
    columns=(("order_id", "INTEGER"), ("status", "TEXT"), ("amount", "REAL")),
    rows=((1, "shipped", 60.0), (2, "pending", None), (3, "shipped", 40.5)),
)


@pytest.mark.parametrize(
    ("sql", "rows"),
    [
        ("SELECT COUNT(*) FROM orders WHERE status = 'shipped' AND amount > 50", ((1,),)),
        ("WITH x AS (SELECT * FROM orders) SELECT COUNT(*) FROM x", ((3,),)),
        ("SELECT status, ROUND(AVG(amount), 2) FROM orders GROUP BY status ORDER BY status",
         (("pending", None), ("shipped", 50.25))),
        ("SELECT order_id FROM orders WHERE amount IS NULL", ((2,),)),
        ("SELECT order_id, RANK() OVER (ORDER BY amount DESC) FROM orders ORDER BY order_id",
         ((1, 1), (2, 3), (3, 2))),
        ("select order_id from orders where status like 'SH%' order by 1", ((1,), (3,))),
        # A finite recursive CTE is a legitimate read.
        ("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) "
         "SELECT SUM(n) FROM r", ((15,),)),
    ],
)  # fmt: skip
def test_good_queries(sql: str, rows: tuple[tuple[object, ...], ...]) -> None:
    result = run_query(DB, sql)
    assert result.status is Status.OK, result.error
    assert result.rows == rows


@pytest.mark.parametrize("tail", [";", ";\n", "; -- done"])
def test_trailing_semicolon_is_one_statement(tail: str) -> None:
    # Models usually end their SQL with ";"; that must not count as a second statement.
    assert run_query(DB, "SELECT COUNT(*) FROM orders" + tail).rows == ((3,),)


def test_types_are_preserved() -> None:
    result = run_query(DB, "SELECT order_id, status, amount FROM orders WHERE order_id = 2")
    assert result.rows == ((2, "pending", None),)
    assert result.columns == ("order_id", "status", "amount")
    assert isinstance(run_query(DB, "SELECT amount FROM orders").rows[0][0], float)


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO orders VALUES (4, 'x', 1)",
        "UPDATE orders SET amount = 0",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "CREATE TABLE t (a)",
        "CREATE TABLE t AS SELECT * FROM orders",
        "INSERT INTO orders SELECT * FROM orders",
        "ALTER TABLE orders ADD COLUMN x",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA table_info(orders)",
        "SELECT * FROM pragma_table_info('orders')",
        "BEGIN",
        "VACUUM",
        "SELECT 1; DROP TABLE orders",
        "SELECT 1\x00",
        # Not deterministic, so the reward could change between runs:
        "SELECT random()",
        "SELECT order_id FROM orders ORDER BY RANDOM() LIMIT 1",
        "SELECT date('now')",
        "SELECT CURRENT_TIMESTAMP",
        # Could load native code or allocate large blobs:
        "SELECT load_extension('x')",
        "SELECT length(zeroblob(2000000))",
    ],
)
def test_forbidden(sql: str) -> None:
    assert run_query(DB, sql).status is Status.FORBIDDEN


def test_vacuum_into_writes_no_file(tmp_path: Path) -> None:
    target = tmp_path / "copy.db"
    assert run_query(DB, f"VACUUM INTO '{target}'").status is Status.FORBIDDEN
    assert not target.exists()


def test_database_is_unchanged_by_attempts() -> None:
    for sql in ["DELETE FROM orders", "DROP TABLE orders", "UPDATE orders SET amount = 0"]:
        run_query(DB, sql)
    assert run_query(DB, "SELECT COUNT(*), SUM(amount) FROM orders").rows == ((3, 100.5),)


@pytest.mark.parametrize(
    "sql",
    [
        "SELEC * FROM orders",
        "SELECT nope FROM orders",
        "SELECT * FROM customers",
        "",
        "-- only a comment",
        "EXPLAIN SELECT 1",
    ],
)
def test_sql_errors(sql: str) -> None:
    assert run_query(DB, sql).status is Status.SQL_ERROR


def test_runtime_error() -> None:
    # Compiles, then overflows a 64-bit integer while running.
    assert run_query(DB, "SELECT abs(-9223372036854775808)").status is Status.RUNTIME_ERROR


@pytest.mark.parametrize(
    "sql",
    [
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) FROM r",
        "SELECT COUNT(*) FROM " + ", ".join(f"orders o{i}" for i in range(15)),
    ],
)
def test_runaway_queries_time_out(sql: str) -> None:
    assert run_query(DB, sql).status is Status.TIMEOUT


def test_step_budget_is_deterministic() -> None:
    # The same query hits the instruction budget the same way every time.
    sql = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) FROM r"
    errors = {run_query(DB, sql).error for _ in range(3)}
    assert errors == {"more than 5000000 VM instructions"}


def test_row_cap() -> None:
    pairs = "SELECT * FROM orders a, orders b"  # 3 x 3 = 9 rows
    assert run_query(DB, pairs, RunnerLimits(max_rows=9)).status is Status.OK  # exactly at cap
    assert run_query(DB, pairs, RunnerLimits(max_rows=8)).status is Status.TOO_MANY_ROWS


def test_query_length_cap() -> None:
    limits = RunnerLimits(max_sql_length=50)
    sql = "SELECT order_id FROM orders WHERE " + " OR ".join(["amount > 1"] * 10)
    assert run_query(DB, sql, limits).status is Status.FORBIDDEN


def test_run_on_all_siblings() -> None:
    other = Database(DB.table, DB.columns, ((1, "shipped", 10.0),))
    results = run_on_all([DB, other], "SELECT COUNT(*) FROM orders")
    assert [r.rows for r in results] == [((3,),), ((1,),)]


def test_database_rejects_unsafe_identifiers() -> None:
    with pytest.raises(ValueError):
        Database("orders; DROP", (("a", "INTEGER"),), ())
    with pytest.raises(ValueError):
        Database("orders", (("a", "BLOB"),), ())
