"""Comparing results, scoring predictions, bootstrap intervals and summaries."""

from dataclasses import replace
from pathlib import Path

import pytest

from execreward.config import RunnerLimits, SplitSizes, load_data_config
from execreward.evaluate import (
    Bootstrap,
    Category,
    Score,
    bootstrap_ci,
    floor_scores,
    read_predictions,
    results_match,
    score_predictions,
    score_reply,
    score_sql,
    summarise_scores,
    values_equal,
)
from execreward.generate import Example, canonical, generate_split, write_jsonl
from execreward.runner import Database, Row, run_query

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

COLUMNS = (("order_id", "INTEGER"), ("status", "TEXT"), ("amount", "REAL"))


def _example(gold_sql: str, *amounts: list[float | None], qtype: str = "count") -> Example:
    """An example whose siblings hold the given amounts; answers come from `gold_sql`."""
    databases = tuple(
        Database(
            "orders",
            COLUMNS,
            tuple((1000 + i, "shipped" if i % 2 else "pending", a) for i, a in enumerate(rows)),
        )
        for rows in amounts
    )
    answers = tuple(canonical(run_query(db, gold_sql).rows) for db in databases)
    return Example(
        id="t-0",
        split="test",
        theme="orders",
        qtype=qtype,
        phrasing=2,
        question="How many orders have an amount over 50?",
        sql=gold_sql,
        databases=databases,
        answers=answers,
        null_affected=(False,) * len(databases),
    )


# ---------------------------------------------------------------------------
# values_equal and results_match


def test_values_equal() -> None:
    assert values_equal(2, 2)
    assert values_equal(2, 2.0)
    assert values_equal(0.1 + 0.2, 0.3)  # float noise
    assert not values_equal(2, 3)
    assert not values_equal(66.67, 200 / 3)  # a rounded answer is not the answer
    assert values_equal(None, None)
    assert not values_equal(None, 0)
    assert not values_equal("2", 2)
    assert values_equal("Rome", "Rome")
    assert not values_equal("rome", "Rome")


def test_row_order_is_ignored_but_duplicates_count() -> None:
    gold: list[Row] = [("a",), ("b",), ("b",)]
    assert results_match([("b",), ("a",), ("b",)], gold)
    assert not results_match([("a",), ("b",)], gold)
    assert not results_match([("a",), ("a",), ("b",)], gold)


def test_columns_may_come_in_any_order_but_must_be_the_same_number() -> None:
    gold: list[Row] = [("sales", 3), ("finance", 5)]
    assert results_match([(5, "finance"), (3, "sales")], gold)
    assert not results_match([("sales", 3, 1), ("finance", 5, 1)], gold)
    assert not results_match([("sales",), ("finance",)], gold)


def test_a_permutation_must_fit_every_row() -> None:
    # Each row matches under some column order, but no single order fits both.
    assert not results_match([(1, 2), (4, 3)], [(1, 2), (3, 4)])


def test_empty_results() -> None:
    assert results_match([], [])
    assert not results_match([], [(1,)])
    assert not results_match([(1,)], [])


# ---------------------------------------------------------------------------
# score_sql: one test per category

GOLD = "SELECT COUNT(*) FROM orders WHERE amount > 50"
# Sibling 0 has no amount between 50 and 60, so "> 60" gives the same count
# there by luck. Sibling 1 has 55, which tells the two queries apart.
LUCKY = _example(GOLD, [10, 45, 70, 80], [55, 70, 20])


def test_lucky_match_amount_over_60_versus_over_50() -> None:
    assert LUCKY.answers[0] == ((2,),) and LUCKY.answers[1] == ((2,),)
    score = score_sql(LUCKY, "SELECT COUNT(*) FROM orders WHERE amount > 60")
    assert score.category is Category.LUCKY_MATCH
    assert score.lenient and not score.strict


def test_correct() -> None:
    for sql in (GOLD, "SELECT COUNT(order_id) FROM orders WHERE amount > 50.0", GOLD + ";"):
        score = score_sql(LUCKY, sql)
        assert score.category is Category.CORRECT
        assert score.lenient and score.strict


@pytest.mark.parametrize(
    ("sql", "category"),
    [
        (None, Category.NO_SQL),
        ("SELEC COUNT(*) FROM orders", Category.SQL_ERROR),
        ("SELECT COUNT(*) FROM orders WHERE price > 50", Category.SQL_ERROR),  # no such column
        ("SELECT abs(-9223372036854775808)", Category.RUNTIME_ERROR),  # integer overflow
        (
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
            "SELECT COUNT(*) FROM n",
            Category.RUNTIME_ERROR,  # never ends: stopped by the instruction budget
        ),
        ("DELETE FROM orders", Category.FORBIDDEN),
        ("SELECT random()", Category.FORBIDDEN),
        ("SELECT COUNT(*) FROM orders", Category.WRONG_RESULT),
        ("SELECT 3", Category.WRONG_RESULT),
    ],
)
def test_failure_categories(sql: str | None, category: Category) -> None:
    score = score_sql(LUCKY, sql, RunnerLimits(max_vm_steps=100_000))
    assert score.category is category
    assert not score.lenient and not score.strict
    if category in (Category.SQL_ERROR, Category.RUNTIME_ERROR, Category.FORBIDDEN):
        assert score.error


def test_a_failure_on_another_sibling_is_a_lucky_match() -> None:
    # Both siblings have the answer 2. The query returns 2 on sibling 0 (2 rows)
    # and overflows on sibling 1 (3 rows).
    example = _example(GOLD, [70, 80], [55, 70, 20])
    sql = "SELECT CASE WHEN COUNT(*) = 3 THEN abs(-9223372036854775807 - 1) ELSE 2 END FROM orders"
    score = score_sql(example, sql)
    assert score.category is Category.LUCKY_MATCH
    assert score.error == "integer overflow"


def test_score_reply_extracts_first() -> None:
    reply = f"Sure!\n```sql\n{GOLD};\n```\nThis counts them."
    score = score_reply(LUCKY, reply)
    assert score.sql == GOLD and score.category is Category.CORRECT
    assert score_reply(LUCKY, "There are 2.").category is Category.NO_SQL


def test_every_gold_query_is_strictly_correct() -> None:
    config = replace(
        load_data_config(CONFIGS / "data.toml"),
        splits=SplitSizes(train_gold=1, train_answers=1, test=60),
    )
    examples, _ = generate_split(config, "test", RunnerLimits())
    scores = [score_sql(e, e.sql) for e in examples]
    assert all(s.category is Category.CORRECT for s in scores)


# ---------------------------------------------------------------------------
# Bootstrap and summaries


def test_bootstrap_ci() -> None:
    values = [1.0] * 30 + [0.0] * 70
    low, high = bootstrap_ci(values, seed=0, resamples=2000)
    assert low < 0.3 < high
    assert low > 0.15 and high < 0.45
    assert bootstrap_ci(values, seed=0, resamples=2000) == (low, high)  # seeded
    assert bootstrap_ci([1.0] * 10, seed=0, resamples=100) == (1.0, 1.0)


def test_bootstrap_interval_narrows_with_more_questions() -> None:
    small = bootstrap_ci([1.0, 0.0] * 25, seed=0, resamples=2000)
    large = bootstrap_ci([1.0, 0.0] * 250, seed=0, resamples=2000)
    assert large[1] - large[0] < small[1] - small[0]


@pytest.mark.parametrize("kwargs", [{"level": 1.0}, {"level": 0.0}, {"resamples": 0}])
def test_bootstrap_rejects_bad_settings(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], seed=0, **kwargs)  # type: ignore[arg-type]


def test_summary_counts_and_the_lenient_strict_gap() -> None:
    def s(qtype: str, category: Category) -> Score:
        return Score("x", qtype, category, None, None)

    scores = [
        s("count", Category.CORRECT),
        s("count", Category.LUCKY_MATCH),
        s("count", Category.WRONG_RESULT),
        s("filter", Category.CORRECT),
        s("filter", Category.NO_SQL),
    ]
    summary = summarise_scores(scores, Bootstrap(seed=0, resamples=200))
    overall = summary["overall"]
    assert overall["n"] == 5
    assert sum(overall["categories"].values()) == 5
    assert overall["lenient"]["mean"] == pytest.approx(3 / 5)
    assert overall["strict"]["mean"] == pytest.approx(2 / 5)
    gap = overall["lenient"]["mean"] - overall["strict"]["mean"]
    assert overall["lucky_match"]["mean"] == pytest.approx(gap)
    assert set(summary["by_qtype"]) == {"count", "filter"}
    assert summary["by_qtype"]["count"]["n"] == 3
    assert summary["bootstrap"] == {"seed": 0, "resamples": 200, "level": 0.95}
    assert "ci" in overall["strict"]

    exact = summarise_scores(scores, None)
    assert exact["bootstrap"] is None
    assert "ci" not in exact["overall"]["strict"]
    assert exact["overall"]["strict"]["mean"] == overall["strict"]["mean"]


# ---------------------------------------------------------------------------
# Prediction files and the constant floor


def test_read_and_score_predictions(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    write_jsonl(path, [{"id": "t-0", "reply": f"```sql\n{GOLD}\n```"}])
    predictions = read_predictions(path)
    assert predictions == {"t-0": f"```sql\n{GOLD}\n```"}
    (score,) = score_predictions([LUCKY], predictions)
    assert score.category is Category.CORRECT


def test_predictions_must_cover_every_question_exactly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="1 ids missing"):
        score_predictions([LUCKY], {})
    with pytest.raises(ValueError, match="1 unknown"):
        score_predictions([LUCKY], {"t-0": "", "t-9": ""})
    path = tmp_path / "p.jsonl"
    write_jsonl(path, [{"id": "t-0", "reply": "a"}, {"id": "t-0", "reply": "b"}])
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(path)


def test_floor_scores() -> None:
    (score,) = floor_scores([LUCKY], "SELECT 2")
    assert score.category is Category.CORRECT  # the answer is 2 on every sibling
    (score,) = floor_scores([LUCKY], "SELECT 1")
    assert score.category is Category.WRONG_RESULT
