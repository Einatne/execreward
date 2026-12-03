"""Question templates, gold SQL, and the checks that make a question well posed.

Six question types, three phrasings each. Phrasings 0 and 1 are used in the
training splits; phrasing 2 is reserved for the test split, so the test
measures whether the model handles wording it has not seen.

| Type        | Example gold SQL                                             |
|-------------|--------------------------------------------------------------|
| count       | SELECT COUNT(*) FROM t WHERE cat = 'v' AND num > k           |
| sum_or_avg  | SELECT SUM(num) FROM t WHERE cat = 'v'      (or AVG)         |
| filter      | SELECT key FROM t WHERE num > k             (or <)           |
| group_by    | SELECT g, COUNT(*) FROM t GROUP BY g        (or SUM/AVG/MAX) |
| top_n       | SELECT key FROM t WHERE num IS NOT NULL ORDER BY num DESC LIMIT n |
| min_or_max  | SELECT MAX(num) FROM t WHERE cat = 'v'      (or MIN)         |

No type asks for a row order: top_n asks *which* n rows, not their ranking,
so results are compared as sets of rows.

A drawn question is kept only if it is well posed on every sibling database
(`rejection_reason` returns None): the gold query runs, the answer is not
empty and contains no NULL, and type-specific checks pass (a count is at
least 1; a filter keeps some rows but not all; a group-by has 2+ groups;
top_n has no tie at the cut-off).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from execreward.runner import Database, QueryResult, run_query
from execreward.schema import ColumnSpec, Theme

QUESTION_TYPES = ("count", "sum_or_avg", "filter", "group_by", "top_n", "min_or_max")
PHRASINGS_PER_TYPE = 3
TRAIN_PHRASINGS = (0, 1)
TEST_PHRASING = 2

TEMPLATES: dict[str, tuple[str, str, str]] = {
    "count": (
        "How many {entities} have {cat} '{value}' and {num} {over} {k}?",
        "Count the {entities} whose {cat} is '{value}' and whose {num} is {greater} than {k}.",
        "What is the number of {entities} with {cat} '{value}' and {num} {above} {k}?",
    ),
    "sum_or_avg": (
        "What is the {total} {num} of {entities} with {cat} '{value}'?",
        "Find the {total} {num} over all {entities} whose {cat} is '{value}'.",
        "For {entities} with {cat} '{value}', what is the {sum} of their {num}?",
    ),
    "filter": (
        "Which {entities} have {num} {over} {k}? Give their {key}.",
        "List the {key} of every {entity} whose {num} is {greater} than {k}.",
        "Show the {key} for {entities} with {num} {above} {k}.",
    ),
    "group_by": (
        "For each {group}, what is the {measure}?",
        "Show the {measure} per {group}.",
        "Group the {entities} by {group} and give the {measure} of each group.",
    ),
    "top_n": (
        "Which {n} {entities} have the {highest} {num}? Give their {key}.",
        "List the {key} of the {n} {entities} with the {largest} {num}.",
        "Give the {key} of the {n} {entities} whose {num} is {highest}.",
    ),
    "min_or_max": (
        "What is the {highest} {num} among {entities} with {cat} '{value}'?",
        "Find the {maximum} {num} of {entities} whose {cat} is '{value}'.",
        "Among {entities} with {cat} '{value}', what is the {largest} {num}?",
    ),
}

# Words that change with the direction of a comparison or an aggregate.
_UP = {"over": "over", "greater": "greater", "above": "above"}
_DOWN = {"over": "under", "greater": "less", "above": "below"}
_MAX = {"highest": "highest", "largest": "largest", "maximum": "maximum"}
_MIN = {"highest": "lowest", "largest": "smallest", "maximum": "minimum"}


@dataclass(frozen=True)
class Question:
    qtype: str
    phrasing: int
    text: str
    sql: str
    # top_n only: how many rows are asked for, and a trusted query returning
    # the top n+1 values, used to detect a tie at the cut-off.
    n: int | None = None
    tie_check_sql: str | None = None


def literal(x: int | float) -> str:
    """How a number appears in question text and SQL: 60, not 60.0."""
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def threshold(column: ColumnSpec, rng: random.Random) -> int | float:
    """A round number in the middle 60% of the column's range.

    Round numbers read naturally ("amount over 60") and sit where a filter
    keeps some rows but not all.
    """
    span = column.high - column.low
    x = rng.uniform(column.low + 0.2 * span, column.low + 0.8 * span)
    step = 10.0 ** (math.floor(math.log10(span)) - 1)
    # The outer round removes float noise: 3.2, not 3.2000000000000006.
    k = round(round(x / step) * step, 6)
    return int(k) if column.sql_type == "INTEGER" else k


def draw_question(qtype: str, theme: Theme, rng: random.Random, phrasing: int) -> Question:
    """Draw one question of `qtype` about `theme`, worded with template `phrasing`."""
    if qtype not in TEMPLATES:
        raise ValueError(f"unknown question type: {qtype!r}")
    if not 0 <= phrasing < PHRASINGS_PER_TYPE:
        raise ValueError(f"phrasing must be in 0..{PHRASINGS_PER_TYPE - 1}")

    t = theme.table
    num = rng.choice(theme.numbers)
    cat = rng.choice(theme.categories)
    value = rng.choice(cat.values)
    slots: dict[str, str] = {
        "entity": theme.entity,
        "entities": theme.entities,
        "key": theme.key.phrase,
        "num": num.phrase,
        "cat": cat.phrase,
        "value": value,
    }
    n: int | None = None
    tie_check_sql: str | None = None

    if qtype in ("count", "filter"):
        up = rng.random() < 0.5
        op = ">" if up else "<"
        k = literal(threshold(num, rng))
        slots |= (_UP if up else _DOWN) | {"k": k}
        if qtype == "count":
            sql = f"SELECT COUNT(*) FROM {t} WHERE {cat.name} = '{value}' AND {num.name} {op} {k}"
        else:
            sql = f"SELECT {theme.key.name} FROM {t} WHERE {num.name} {op} {k}"

    elif qtype == "sum_or_avg":
        is_sum = rng.random() < 0.5
        func = "SUM" if is_sum else "AVG"
        slots |= {"total": "total" if is_sum else "average", "sum": "sum" if is_sum else "mean"}
        sql = f"SELECT {func}({num.name}) FROM {t} WHERE {cat.name} = '{value}'"

    elif qtype == "group_by":
        group = rng.choice(theme.group_columns)
        measure, expr = rng.choice(
            [
                (f"number of {theme.entities}", "COUNT(*)"),
                (f"total {num.phrase}", f"SUM({num.name})"),
                (f"average {num.phrase}", f"AVG({num.name})"),
                (f"highest {num.phrase}", f"MAX({num.name})"),
            ]
        )
        slots |= {"group": group.phrase, "measure": measure}
        sql = f"SELECT {group.name}, {expr} FROM {t} GROUP BY {group.name}"

    elif qtype == "top_n":
        n = rng.choice((2, 3, 5))
        up = rng.random() < 0.5
        order = "DESC" if up else "ASC"
        slots |= (_MAX if up else _MIN) | {"n": str(n)}
        # IS NOT NULL: "the 3 cheapest products" means among known prices.
        # SQLite sorts NULLs first in ASC order, so without it NULLs would win.
        where = f"WHERE {num.name} IS NOT NULL ORDER BY {num.name} {order}"
        sql = f"SELECT {theme.key.name} FROM {t} {where} LIMIT {n}"
        tie_check_sql = f"SELECT {num.name} FROM {t} {where} LIMIT {n + 1}"

    else:  # min_or_max
        up = rng.random() < 0.5
        slots |= _MAX if up else _MIN
        sql = f"SELECT {'MAX' if up else 'MIN'}({num.name}) FROM {t} WHERE {cat.name} = '{value}'"

    text = TEMPLATES[qtype][phrasing].format(**slots)
    return Question(qtype, phrasing, text, sql, n, tie_check_sql)


def rejection_reason(
    question: Question, siblings: Sequence[Database], results: Sequence[QueryResult]
) -> str | None:
    """Why `question` is not well posed on these siblings, or None if it is.

    `results` are the gold query's results on `siblings`, in the same order.
    """
    for db, result in zip(siblings, results, strict=True):
        if not result.ok:
            return "gold_sql_failed"
        if not result.rows:
            return "empty"
        if any(v is None for row in result.rows for v in row):
            return "null_answer"  # e.g. AVG over a group whose values are all NULL
        q = question.qtype
        if q == "count" and result.rows[0][0] == 0:
            return "zero_count"
        if q == "filter" and len(result.rows) == len(db.rows):
            return "keeps_all_rows"
        if q == "group_by" and len(result.rows) < 2:
            return "one_group"
        if q == "top_n":
            assert question.n is not None and question.tie_check_sql is not None
            n = question.n
            values = [row[0] for row in run_query(db, question.tie_check_sql).rows]
            if len(values) <= n:  # fewer than n+1 known values: no clear top n
                return "too_few_values"
            if values[n - 1] == values[n]:
                return "tie_at_cutoff"
    return None
