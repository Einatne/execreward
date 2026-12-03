"""The model prompt and pulling SQL out of a model reply."""

import pytest

from execreward.generate import Example
from execreward.prompts import (
    INSTRUCTION,
    SAMPLE_ROWS,
    build_messages,
    build_prompt,
    describe_table,
    extract_sql,
)
from execreward.runner import Database

COLUMNS = (("order_id", "INTEGER"), ("status", "TEXT"), ("amount", "REAL"))


def _db(rows: list[tuple[int, str, float | None]]) -> Database:
    return Database("orders", COLUMNS, tuple(rows))


SIBLING_0 = _db([(1000 + i, "shipped" if i % 2 else "pending", 10.5 * i) for i in range(8)])
SIBLING_1 = _db([(2000, "returned", None), (2001, "delivered", 99.0)])

EXAMPLE = Example(
    id="test-00000",
    split="test",
    theme="orders",
    qtype="count",
    phrasing=2,
    question="What is the number of orders with status 'shipped' and amount above 20?",
    sql="SELECT COUNT(*) FROM orders WHERE status = 'shipped' AND amount > 20",
    databases=(SIBLING_0, SIBLING_1),
    answers=(((3,),), ((0,),)),
    null_affected=(False, False),
)


# ---------------------------------------------------------------------------
# Prompt


def test_prompt_layout() -> None:
    text = build_prompt(EXAMPLE)
    assert text.startswith(
        "CREATE TABLE orders (order_id INTEGER, status TEXT, amount REAL);\n"
        "\n"
        "First 5 of 8 rows:\n"
        "order_id | status | amount\n"
        "1000 | pending | 0.0\n"
        "1001 | shipped | 10.5\n"
    )
    assert f"\n\nQuestion: {EXAMPLE.question}\n\n" in text
    assert text.endswith(INSTRUCTION)


def test_prompt_shows_only_the_first_rows_of_sibling_0() -> None:
    text = build_prompt(EXAMPLE)
    for row in SIBLING_0.rows[:SAMPLE_ROWS]:
        assert str(row[0]) in text
    for row in SIBLING_0.rows[SAMPLE_ROWS:] + SIBLING_1.rows:
        assert str(row[0]) not in text


def test_prompt_never_contains_the_gold_sql() -> None:
    assert EXAMPLE.sql is not None
    assert EXAMPLE.sql not in build_prompt(EXAMPLE)
    assert "COUNT" not in build_prompt(EXAMPLE)


def test_null_is_shown_and_small_tables_are_shown_whole() -> None:
    text = describe_table(SIBLING_1)
    assert "First 2 of 2 rows:" in text
    assert "2000 | returned | NULL" in text


def test_prompt_does_not_need_the_sql() -> None:
    # Examples from train_answers.jsonl have no SQL; the prompt is the same.
    hidden = Example(**{**EXAMPLE.__dict__, "sql": None})
    assert build_prompt(hidden) == build_prompt(EXAMPLE)


def test_messages_are_one_user_turn() -> None:
    assert build_messages(EXAMPLE) == [{"role": "user", "content": build_prompt(EXAMPLE)}]


# ---------------------------------------------------------------------------
# extract_sql

Q = "SELECT COUNT(*) FROM orders WHERE amount > 20"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        # code blocks
        (f"```sql\n{Q};\n```", Q),
        (f"Here you go:\n```SQL\n{Q}\n```\nThis counts the orders.", Q),
        (f"```sqlite\n{Q}\n```", Q),
        (f"```\n{Q}\n```", Q),
        # a ```sql block is preferred over an earlier block of another kind
        (f"```python\nprint(1)\n```\n```sql\n{Q}\n```", Q),
        # otherwise the first block, whatever it holds
        ("```python\nprint(1)\n```", "print(1)"),
        # an empty block is skipped
        (f"```sql\n\n```\n```sql\n{Q}\n```", Q),
        # a reply cut off before its closing fence
        (f"```sql\n{Q}", Q),
        # only the first statement is kept
        (f"```sql\n{Q}; DROP TABLE orders;\n```", Q),
        # a semicolon inside a string literal does not end the statement
        ("```sql\nSELECT * FROM t WHERE s = 'a;b';\n```", "SELECT * FROM t WHERE s = 'a;b'"),
        # no code block: from the first SELECT to a blank line
        (f"The query is {Q}\n\nIt counts the orders.", Q),
        (f"{Q};", Q),
        ("select 1", "select 1"),
        # a bare CTE
        (
            "WITH big AS (SELECT * FROM orders WHERE amount > 20) SELECT COUNT(*) FROM big",
            "WITH big AS (SELECT * FROM orders WHERE amount > 20) SELECT COUNT(*) FROM big",
        ),
    ],
)
def test_extract_sql(reply: str, expected: str) -> None:
    assert extract_sql(reply) == expected


def test_the_word_with_in_prose_is_not_a_query() -> None:
    reply = f"I will answer with a count.\n\n{Q}"
    assert extract_sql(reply) == Q


@pytest.mark.parametrize(
    "reply",
    ["", "I don't know.", "There are 3 orders.", "```sql\n   \n```", "```sql\n;\n```"],
)
def test_no_sql(reply: str) -> None:
    assert extract_sql(reply) is None
