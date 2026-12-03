"""Compare result sets; lenient and strict scores; error categories; bootstrap intervals.

How two results are compared (`results_match`). This follows the test-suite
evaluation of Zhong, Yu and Klein (2020), `result_eq` in their exec_eval.py:

- Rows are a multiset: row order is ignored, duplicate rows count. None of our
  question types asks for an order.
- Column names are ignored; columns may come in any order; the number of
  columns must match. "SELECT AVG(x), dept" matches "SELECT dept, AVG(x)", but
  "SELECT name, salary" does not match "SELECT name".
- Numbers are compared by value (2 equals 2.0) within a tiny tolerance
  (`REL_TOL`, `ABS_TOL`), so the order SQLite adds floats in cannot change a
  score. Zhong et al. use exact equality. The tolerance is far too small to
  accept a rounded answer: ROUND(AVG(x), 2) is scored as wrong.
- Text is compared exactly (case-sensitive). NULL equals NULL.

How one prediction is scored (`score_reply`). Each prediction gets exactly one
category, decided on sibling 0 first, because sibling 0 is the database in
the prompt and the one the RL reward uses:

    no_sql         no SQL could be pulled out of the reply
    sql_error      does not compile (syntax error, unknown column, ...)
    runtime_error  compiles but fails while running, runs too long, or
                   returns too many rows
    forbidden      not a single read-only SELECT
    wrong_result   runs on sibling 0, wrong answer there
    lucky_match    right on sibling 0, wrong (or failing) on another sibling
    correct        right on all siblings

lenient = right on sibling 0 = lucky_match or correct.
strict  = right on all siblings = correct.
So the lucky-match share is exactly lenient minus strict: the false-reward rate.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import permutations
from pathlib import Path
from typing import Any

from execreward.config import RunnerLimits
from execreward.generate import Example, canonical, read_jsonl
from execreward.prompts import extract_sql
from execreward.runner import QueryResult, Row, Status, Value, run_query

REL_TOL = 1e-6
ABS_TOL = 1e-9

# Results wider than this are compared with their columns in the given order
# only, so a wide SELECT * cannot make the column-order search explode. Our
# correct answers have at most 2 columns.
MAX_PERMUTED_COLUMNS = 6


class Category(StrEnum):
    NO_SQL = "no_sql"
    SQL_ERROR = "sql_error"
    RUNTIME_ERROR = "runtime_error"
    FORBIDDEN = "forbidden"
    WRONG_RESULT = "wrong_result"
    LUCKY_MATCH = "lucky_match"
    CORRECT = "correct"


_STATUS_CATEGORY = {
    Status.SQL_ERROR: Category.SQL_ERROR,
    Status.RUNTIME_ERROR: Category.RUNTIME_ERROR,
    Status.TIMEOUT: Category.RUNTIME_ERROR,
    Status.TOO_MANY_ROWS: Category.RUNTIME_ERROR,
    Status.FORBIDDEN: Category.FORBIDDEN,
}


# ---------------------------------------------------------------------------
# Comparing results


def values_equal(a: Value, b: Value) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, int | float) and isinstance(b, int | float):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return type(a) is type(b) and a == b


def _same_multiset(pred: Sequence[Row], gold: Sequence[Row]) -> bool:
    # Sort both sides the same way, then compare position by position. Values
    # within the tolerance sort next to each other, so they line up. (Two rows
    # whose leading values differ only by float noise could swap places; that
    # cannot happen with our answers, whose leading column is a key, a group
    # name or a single aggregate.)
    return all(
        all(values_equal(p, g) for p, g in zip(prow, grow, strict=True))
        for prow, grow in zip(canonical(pred), canonical(gold), strict=True)
    )


def _column_orders(width: int) -> Iterable[tuple[int, ...]]:
    if width > MAX_PERMUTED_COLUMNS:
        return [tuple(range(width))]
    return permutations(range(width))


def results_match(pred: Sequence[Row], gold: Sequence[Row]) -> bool:
    """Do the predicted rows equal the gold rows, up to row and column order?"""
    if len(pred) != len(gold):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if any(len(row) != width for row in pred):
        return False
    return any(
        _same_multiset([tuple(row[i] for i in order) for row in pred], gold)
        for order in _column_orders(width)
    )


# ---------------------------------------------------------------------------
# Scoring one prediction


@dataclass(frozen=True)
class Score:
    id: str
    qtype: str
    category: Category
    sql: str | None  # what extract_sql pulled out of the reply
    error: str | None  # the runner's message on the sibling that failed

    @property
    def lenient(self) -> bool:
        return self.category in (Category.LUCKY_MATCH, Category.CORRECT)

    @property
    def strict(self) -> bool:
        return self.category is Category.CORRECT

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "qtype": self.qtype,
            "category": str(self.category),
            "lenient": self.lenient,
            "strict": self.strict,
            "sql": self.sql,
            "error": self.error,
        }


def _matches(result: QueryResult, gold: Sequence[Row]) -> bool:
    return result.ok and results_match(result.rows, gold)


def score_sql(example: Example, sql: str | None, limits: RunnerLimits | None = None) -> Score:
    """Run `sql` on sibling 0, then (only if right there) on the other siblings."""

    def make(category: Category, error: str | None = None) -> Score:
        return Score(example.id, example.qtype, category, sql, error)

    if sql is None:
        return make(Category.NO_SQL)
    # Sibling 0, the database in the prompt: this decides the lenient score.
    first = run_query(example.databases[0], sql, limits)
    if not first.ok:
        return make(_STATUS_CATEGORY[first.status], first.error)
    if not results_match(first.rows, example.answers[0]):
        return make(Category.WRONG_RESULT)
    # The other siblings: right on all of them is strict, otherwise a lucky match.
    for db, gold in zip(example.databases[1:], example.answers[1:], strict=True):
        result = run_query(db, sql, limits)
        if not _matches(result, gold):
            return make(Category.LUCKY_MATCH, result.error)
    return make(Category.CORRECT)


def score_reply(example: Example, reply: str, limits: RunnerLimits | None = None) -> Score:
    """Pull the SQL out of a model reply and score it."""
    return score_sql(example, extract_sql(reply), limits)


# ---------------------------------------------------------------------------
# Confidence intervals and summaries


def bootstrap_ci(
    values: Sequence[float], seed: int, resamples: int = 10_000, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of `values`.

    Resample the questions with replacement `resamples` times, take the mean
    of each resample, and return the (1 - level)/2 and (1 + level)/2 quantiles
    of those means. Seeded, so the same scores always give the same interval.
    """
    if not values:
        raise ValueError("no values")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    low = means[math.floor(tail * (resamples - 1))]
    high = means[math.ceil((1 - tail) * (resamples - 1))]
    return low, high


@dataclass(frozen=True)
class Bootstrap:
    seed: int
    resamples: int = 10_000
    level: float = 0.95


def _rate(flags: Sequence[bool], bootstrap: Bootstrap | None) -> dict[str, Any]:
    values = [float(f) for f in flags]
    rate: dict[str, Any] = {"mean": sum(values) / len(values)}
    if bootstrap is not None:
        low, high = bootstrap_ci(values, bootstrap.seed, bootstrap.resamples, bootstrap.level)
        rate["ci"] = [low, high]
    return rate


def _block(scores: Sequence[Score], bootstrap: Bootstrap | None) -> dict[str, Any]:
    counts = Counter(s.category for s in scores)
    return {
        "n": len(scores),
        "lenient": _rate([s.lenient for s in scores], bootstrap),
        "strict": _rate([s.strict for s in scores], bootstrap),
        "lucky_match": _rate([s.category is Category.LUCKY_MATCH for s in scores], bootstrap),
        "categories": {str(c): counts.get(c, 0) for c in Category},
    }


def summarise_scores(scores: Sequence[Score], bootstrap: Bootstrap | None) -> dict[str, Any]:
    """Overall and per-question-type rates and category counts.

    With `bootstrap`, each rate gets a percentile interval: use it for the test
    set, which is a sample of the questions we care about. Pass None for a
    training split, where the rate is an exact fact about the data the model
    trains on (for example, how often a constant query earns the reward).
    """
    if not scores:
        raise ValueError("no scores")
    by_type: dict[str, list[Score]] = {}
    for s in scores:
        by_type.setdefault(s.qtype, []).append(s)
    return {
        "bootstrap": None if bootstrap is None else asdict(bootstrap),
        "overall": _block(scores, bootstrap),
        "by_qtype": {q: _block(by_type[q], bootstrap) for q in sorted(by_type)},
    }


# ---------------------------------------------------------------------------
# Prediction files

# A predictions file is JSON Lines, one record per question:
#     {"id": "test-00000", "reply": "<the model's full reply text>"}
# The raw reply is kept (not only the SQL) so extraction can be checked later.


def read_predictions(path: Path) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for record in read_jsonl(path):
        qid, reply = record["id"], record["reply"]
        if not isinstance(qid, str) or not isinstance(reply, str):
            raise ValueError(f"{path}: bad record {record!r}")
        if qid in predictions:
            raise ValueError(f"{path}: duplicate id {qid}")
        predictions[qid] = reply
    return predictions


def score_predictions(
    examples: Sequence[Example], predictions: dict[str, str], limits: RunnerLimits | None = None
) -> list[Score]:
    """Score one reply per example. The ids must match exactly, so no question is skipped."""
    ids = [e.id for e in examples]
    missing = set(ids) - predictions.keys()
    extra = predictions.keys() - set(ids)
    if missing or extra:
        raise ValueError(f"predictions: {len(missing)} ids missing, {len(extra)} unknown ids")
    return [score_reply(e, predictions[e.id], limits) for e in examples]


def floor_scores(
    examples: Sequence[Example], query: str, limits: RunnerLimits | None = None
) -> list[Score]:
    """Score the same constant query on every example."""
    return [score_sql(e, query, limits) for e in examples]
