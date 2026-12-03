"""Question templates, gold SQL, and the well-posedness checks."""

import pytest

from execreward.config import DatabaseSettings
from execreward.generate import example_rng, sample_siblings
from execreward.questions import (
    PHRASINGS_PER_TYPE,
    QUESTION_TYPES,
    TEMPLATES,
    TEST_PHRASING,
    TRAIN_PHRASINGS,
    Question,
    draw_question,
    literal,
    rejection_reason,
    threshold,
)
from execreward.runner import Database, Row, Status, run_on_all, run_query
from execreward.schema import THEMES, Theme

SETTINGS = DatabaseSettings(
    siblings=4, min_rows=10, max_rows=30, null_rate=0.1, tables_per_database=1
)


def test_templates_cover_every_type_and_reserve_one_phrasing() -> None:
    assert set(TEMPLATES) == set(QUESTION_TYPES)
    for phrasings in TEMPLATES.values():
        assert len(phrasings) == PHRASINGS_PER_TYPE == len(set(phrasings))
    assert TEST_PHRASING not in TRAIN_PHRASINGS
    assert sorted((*TRAIN_PHRASINGS, TEST_PHRASING)) == list(range(PHRASINGS_PER_TYPE))


@pytest.mark.parametrize("qtype", QUESTION_TYPES)
@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.table)
def test_every_drawn_question_is_filled_in_and_compiles(qtype: str, theme: Theme) -> None:
    for i in range(10):
        rng = example_rng(0, "q", i)
        db = sample_siblings(theme, rng, SETTINGS)[0]
        for phrasing in range(PHRASINGS_PER_TYPE):
            q = draw_question(qtype, theme, rng, phrasing)
            assert "{" not in q.text and "}" not in q.text
            assert run_query(db, q.sql).status is Status.OK, q.sql


def test_drawing_is_deterministic() -> None:
    theme = THEMES[0]
    a = draw_question("count", theme, example_rng(0, "q", 1), 0)
    b = draw_question("count", theme, example_rng(0, "q", 1), 0)
    assert a == b


def test_bad_arguments() -> None:
    with pytest.raises(ValueError):
        draw_question("join", THEMES[0], example_rng(0, "q", 0), 0)
    with pytest.raises(ValueError):
        draw_question("count", THEMES[0], example_rng(0, "q", 0), PHRASINGS_PER_TYPE)


def test_literal() -> None:
    assert literal(60.0) == "60"
    assert literal(3.2) == "3.2"
    assert literal(70000) == "70000"


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.table)
def test_thresholds_are_round_and_inside_the_range(theme: Theme) -> None:
    for column in theme.numbers:
        span = column.high - column.low
        for i in range(50):
            k = threshold(column, example_rng(0, column.name, i))
            assert column.low + 0.15 * span <= k <= column.low + 0.85 * span
            assert isinstance(k, int) == (column.sql_type == "INTEGER")
            assert k == round(k, 1)  # the finest step is 0.1 (rating)


# Hand-made databases for the well-posedness checks.

ORDERS = next(t for t in THEMES if t.table == "orders")


def _db(rows: list[Row]) -> Database:
    return Database("orders", ORDERS.sql_columns(), tuple(rows))


GOOD = _db(
    [
        (1, "shipped", "web", 60.0, 1),
        (2, "shipped", None, None, 2),
        (3, "pending", "app", 40.0, 3),
        (4, "pending", "web", 10.0, 3),
    ]
)


def _reason(sql: str, *dbs: Database, qtype: str = "count", n: int | None = None) -> str | None:
    tie = None
    if n is not None:
        # The tie check selects the sorted values themselves, one row further.
        tie = sql.replace("SELECT order_id", "SELECT amount")
        tie = tie.replace(f"LIMIT {n}", f"LIMIT {n + 1}")
    q = Question(qtype, 0, "text", sql, n, tie)
    return rejection_reason(q, dbs, run_on_all(dbs, q.sql))


def test_well_posed_question_is_kept() -> None:
    sql = "SELECT COUNT(*) FROM orders WHERE status = 'shipped' AND amount > 50"
    assert _reason(sql, GOOD, GOOD) is None


def test_rejections() -> None:
    no_match = "SELECT COUNT(*) FROM orders WHERE status = 'returned' AND amount > 50"
    assert _reason(no_match, GOOD) == "zero_count"
    # One bad sibling is enough to reject: the answer must be defined on all of them.
    other = _db([(1, "pending", "web", 5.0, 1)])
    assert _reason("SELECT COUNT(*) FROM orders WHERE status = 'shipped'", GOOD, other) == (
        "zero_count"
    )
    assert _reason("SELECT nope FROM orders", GOOD) == "gold_sql_failed"
    assert _reason("SELECT order_id FROM orders WHERE amount > 1000", GOOD, qtype="filter") == (
        "empty"
    )
    assert _reason("SELECT order_id FROM orders WHERE quantity > 0", GOOD, qtype="filter") == (
        "keeps_all_rows"
    )
    # AVG over only NULLs is NULL: the question has no answer.
    all_null = "SELECT AVG(amount) FROM orders WHERE order_id = 2"
    assert _reason(all_null, GOOD, qtype="sum_or_avg") == "null_answer"
    one_group = "SELECT status, COUNT(*) FROM orders WHERE status = 'shipped' GROUP BY status"
    assert _reason(one_group, GOOD, qtype="group_by") == "one_group"


TOP = "SELECT order_id FROM orders WHERE amount IS NOT NULL ORDER BY amount DESC LIMIT {n}"


def test_top_n_rejects_ties_and_too_few_values() -> None:
    assert _reason(TOP.format(n=2), GOOD, qtype="top_n", n=2) is None  # 60, 40 | 10
    tied = _db([(1, "shipped", "web", 60.0, 1), (2, "shipped", "web", 40.0, 1),
                (3, "shipped", "web", 40.0, 1)])  # fmt: skip
    assert _reason(TOP.format(n=2), tied, qtype="top_n", n=2) == "tie_at_cutoff"
    # Only 3 known amounts: no 4th value to show the top 3 is not tied at the cut-off.
    assert _reason(TOP.format(n=3), GOOD, qtype="top_n", n=3) == "too_few_values"


def test_top_n_lowest_excludes_nulls() -> None:
    # SQLite sorts NULL first in ascending order. The gold query must not
    # return the order with an unknown amount as one of the "cheapest".
    gold = "SELECT order_id FROM orders WHERE amount IS NOT NULL ORDER BY amount ASC LIMIT 2"
    naive = "SELECT order_id FROM orders ORDER BY amount ASC LIMIT 2"
    assert run_query(GOOD, gold).rows == ((4,), (3,))
    assert run_query(GOOD, naive).rows == ((2,), (4,))  # order 2 has amount NULL
