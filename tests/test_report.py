"""Report tables, built from summaries made by the real evaluator."""

from execreward.evaluate import Bootstrap, Category, Score, summarise_scores
from execreward.report import (
    by_type_table,
    categories_table,
    floor_table,
    main_table,
    markdown_table,
    pattern_table,
    pct_ci,
    sweep_table,
    train_blocks,
    train_table,
    val_table,
)


def _scores(*pairs: tuple[str, Category], sql: str = "SELECT 1") -> list[Score]:
    return [Score(f"q{i}", qtype, cat, sql, None) for i, (qtype, cat) in enumerate(pairs)]


# 4 questions: count right, count lucky, filter wrong, filter sql error.
SCORES = _scores(
    ("count", Category.CORRECT),
    ("count", Category.LUCKY_MATCH),
    ("filter", Category.WRONG_RESULT),
    ("filter", Category.SQL_ERROR),
)
SUMMARY = summarise_scores(SCORES, Bootstrap(seed=0, resamples=200))


def _rows(table: str) -> list[list[str]]:
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in table.splitlines()]


def test_markdown_table_has_header_rule_and_rows() -> None:
    assert markdown_table(["a", "b"], [["1", "2"]]) == "| a | b |\n| --- | --- |\n| 1 | 2 |"


def test_pct_ci_formats_mean_and_interval() -> None:
    assert pct_ci({"mean": 0.622, "ci": [0.578, 0.666]}) == "62.2% (57.8-66.6)"


def test_main_table_reads_overall_rates() -> None:
    row = _rows(main_table({"v": SUMMARY}))[2]
    assert row[0] == "v"
    assert row[1].startswith("25.0% (")  # strict: 1 of 4
    assert row[2] == "50.0%"  # lenient: correct + lucky
    assert row[3].startswith("25.0% (")  # lucky match = lenient - strict
    assert row[4] == "25.0%"  # invalid: the sql error


def test_by_type_table_has_one_column_per_version() -> None:
    rows = _rows(by_type_table({"a": SUMMARY, "b": SUMMARY}))
    assert rows[0] == ["Question type", "a", "b"]
    assert rows[2] == ["count", "50.0%", "50.0%"]
    assert rows[3] == ["filter", "0.0%", "0.0%"]


def test_categories_table_counts_add_up_to_the_total() -> None:
    rows = _rows(categories_table(SUMMARY))
    header, total = rows[0], rows[-1]
    assert total[0] == "all"
    assert dict(zip(header[1:], map(int, total[1:]), strict=True)) == {
        "correct": 1,
        "lucky_match": 1,
        "wrong_result": 1,
        "no_sql": 0,
        "sql_error": 1,
        "runtime_error": 0,
        "forbidden": 0,
    }


def test_pattern_table_counts_replies_of_the_pattern_type_only() -> None:
    records = [
        {"qtype": "sum_or_avg", "sql": "SELECT mean(x) FROM t"},
        {"qtype": "sum_or_avg", "sql": "SELECT AVG(x) FROM t"},
        {"qtype": "top_n", "sql": "SELECT a FROM t WHERE b > ?"},
        {"qtype": "group_by", "sql": "SELECT a, COUNT(*) FROM t group  by a"},
        {"qtype": "group_by", "sql": None},
        {"qtype": "count", "sql": "SELECT mean(x) FROM t"},
    ]
    rows = _rows(pattern_table({"v": records}))
    assert [r[1] for r in rows[2:]] == ["1 of 2", "1 of 1", "1 of 2"]


def test_train_blocks_average_consecutive_steps() -> None:
    log = [
        {"step": s, "reward": r, "all_equal_groups": 0.5, "invalid_sql": 0.0, "lucky_match": 0.0}
        for s, r in enumerate([0.0, 1.0, 0.5])
    ]
    blocks = train_blocks(log, size=2)
    assert [b["reward"] for b in blocks] == [0.5, 0.5]
    assert [(b["first_step"], b["last_step"]) for b in blocks] == [(0, 1), (2, 2)]
    assert _rows(train_table(blocks))[2][:2] == ["0-1", "50.0%"]


def test_val_table_has_one_row_per_validation() -> None:
    plain = summarise_scores(SCORES, None)
    rows = _rows(val_table([{"step": 0, **plain}, {"step": 50, **plain}]))
    assert rows[2:] == [["0", "25.0%", "50.0%"], ["50", "25.0%", "50.0%"]]


def test_sweep_table_shows_both_splits() -> None:
    row = _rows(sweep_table([(10, SUMMARY, SUMMARY)]))[2]
    assert row[0] == "10"
    assert row[1].startswith("25.0% (") and row[2].startswith("25.0% (")


def test_floor_table_shows_count_questions_separately() -> None:
    plain = summarise_scores(SCORES, None)
    assert _rows(floor_table({"SELECT 1": plain}))[2] == [
        "`SELECT 1`",
        "50.0%",
        "25.0%",
        "100.0%",
        "50.0%",
    ]
