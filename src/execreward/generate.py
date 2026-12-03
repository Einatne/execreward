"""Build databases, questions, gold SQL, answers and the three data splits from a seed.

Determinism: every example gets its own `random.Random`, seeded from the
string "<seed>:<split>:<index>" (see `example_rng`). Python seeds from a
string by hashing it with SHA-512, so this does not depend on PYTHONHASHSEED,
and changing the size of one split never shifts the examples of another.
Nothing here uses the global `random` module.

Output files (JSON Lines, one example per line, keys sorted, fixed separators):

    train_gold.jsonl         full examples, gold SQL included
    train_answers.jsonl      the same fields without "sql": RL sees answers only
    train_answers_sql.jsonl  {"id", "sql"} for train_answers; read only by the
                             full-data fine-tuning (the ceiling)
    test.jsonl               full examples, reserved phrasing only
    manifest.json            seed, versions, and the sha256 of every file
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from execreward.config import DatabaseSettings, DataConfig, RunnerLimits
from execreward.questions import (
    QUESTION_TYPES,
    TEST_PHRASING,
    TRAIN_PHRASINGS,
    draw_question,
    rejection_reason,
)
from execreward.runner import Database, Row, Value, run_on_all
from execreward.schema import THEMES, ColumnSpec, Role, Theme

SPLITS = ("train_gold", "train_answers", "test")

# Draws allowed per example before giving up. Rejection rates are at most
# about 55% per draw, so running out means a bug, not bad luck.
MAX_ATTEMPTS = 200


def example_rng(seed: int, split: str, index: int) -> random.Random:
    """The random stream for one example. Same arguments, same stream, on any run."""
    return random.Random(f"{seed}:{split}:{index}")


def sample_value(column: ColumnSpec, rng: random.Random) -> Value:
    """One non-NULL value for a CATEGORY or NUMBER column."""
    if column.role is Role.CATEGORY:
        return rng.choice(column.values)
    if column.role is Role.NUMBER:
        if column.sql_type == "INTEGER":
            return rng.randint(int(column.low), int(column.high))
        return round(rng.uniform(column.low, column.high), column.decimals)
    raise ValueError(f"{column.name}: keys are sampled per table, not per value")


def _sample_keys(column: ColumnSpec, rng: random.Random, n: int) -> list[Value]:
    """n distinct keys, drawn without replacement."""
    if column.sql_type == "TEXT":
        return list(rng.sample(column.values, n))
    return list(rng.sample(range(int(column.low), int(column.high) + 1), n))


def sample_database(theme: Theme, rng: random.Random, settings: DatabaseSettings) -> Database:
    """One table of `theme` with min_rows..max_rows rows and NULLs in nullable columns."""
    n_rows = rng.randint(settings.min_rows, settings.max_rows)
    keys = _sample_keys(theme.key, rng, n_rows)
    rows: list[Row] = []
    for key in keys:
        row: list[Value] = [key]
        for column in theme.columns[1:]:
            value = sample_value(column, rng)
            # Always draw the value, then decide on NULL: the stream of draws
            # does not depend on which cells end up NULL.
            if column.nullable and rng.random() < settings.null_rate:
                value = None
            row.append(value)
        rows.append(tuple(row))
    return Database(theme.table, theme.sql_columns(), tuple(rows))


def sample_siblings(
    theme: Theme, rng: random.Random, settings: DatabaseSettings
) -> tuple[Database, ...]:
    """`settings.siblings` databases: same columns and vocabularies, independent rows.

    Sibling 0 is the one shown in the prompt and used for the lenient score.
    """
    return tuple(sample_database(theme, rng, settings) for _ in range(settings.siblings))


def fill_nulls(theme: Theme, database: Database, rng: random.Random) -> Database:
    """A copy of `database` with every NULL replaced by a freshly drawn value.

    Used to measure whether NULLs change a question's answer: if the gold query
    gives a different result on the filled copy, the answer is NULL-affected.
    """
    rows = tuple(
        tuple(
            sample_value(column, rng) if value is None else value
            for column, value in zip(theme.columns, row, strict=True)
        )
        for row in database.rows
    )
    return Database(database.table, database.columns, rows)


# ---------------------------------------------------------------------------
# Examples


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    theme: str
    qtype: str
    phrasing: int
    question: str
    sql: str | None  # None when read from train_answers.jsonl
    databases: tuple[Database, ...]  # sibling 0 is shown in the prompt
    answers: tuple[tuple[Row, ...], ...]  # gold result per sibling, canonical order
    null_affected: tuple[bool, ...]  # per sibling: would filling the NULLs change it?


def _sort_key(row: Row) -> tuple[tuple[int, Any], ...]:
    # Numbers before text; None first. Results are compared as sets of rows,
    # so a fixed order makes the stored bytes independent of SQLite's scan order.
    return tuple(
        (0, 0) if v is None else (1, v) if isinstance(v, int | float) else (2, str(v)) for v in row
    )


def canonical(rows: Iterable[Row]) -> tuple[Row, ...]:
    return tuple(sorted(rows, key=_sort_key))


def generate_example(
    config: DataConfig,
    split: str,
    index: int,
    limits: RunnerLimits,
    rejections: Counter[tuple[str, str]],
) -> Example:
    """Draw until a well-posed example comes up; count each rejection by (type, reason)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split!r}")
    # Question type in turn; phrasing 2 for test, 0 or 1 for training.
    rng = example_rng(config.seed, split, index)
    types = config.questions.types
    qtype = types[index % len(types)]  # round-robin: equal counts per type
    phrasing = TEST_PHRASING if split == "test" else rng.choice(TRAIN_PHRASINGS)

    # Draw tables and a question (text + SQL), run the SQL on every sibling,
    # and keep the first draw that is well posed.
    for _ in range(MAX_ATTEMPTS):
        theme = rng.choice(THEMES)
        siblings = sample_siblings(theme, rng, config.database)
        question = draw_question(qtype, theme, rng, phrasing)
        results = run_on_all(siblings, question.sql, limits)
        reason = rejection_reason(question, siblings, results)
        if reason is None:
            break
        rejections[(qtype, reason)] += 1
    else:
        raise RuntimeError(f"{split}-{index}: no well-posed {qtype} question")

    # The answers are the gold SQL's results. Rerun it with the NULLs filled in
    # to mark which answers depend on NULLs.
    answers = tuple(canonical(r.rows) for r in results)
    fill_rng = example_rng(config.seed, f"{split}:fill", index)
    filled = [fill_nulls(theme, db, fill_rng) for db in siblings]
    filled_answers = [canonical(r.rows) for r in run_on_all(filled, question.sql, limits)]
    return Example(
        id=f"{split}-{index:05d}",
        split=split,
        theme=theme.table,
        qtype=qtype,
        phrasing=phrasing,
        question=question.text,
        sql=question.sql,
        databases=siblings,
        answers=answers,
        null_affected=tuple(a != f for a, f in zip(answers, filled_answers, strict=True)),
    )


def generate_split(
    config: DataConfig, split: str, limits: RunnerLimits
) -> tuple[list[Example], Counter[tuple[str, str]]]:
    unknown = set(config.questions.types) - set(QUESTION_TYPES)
    if unknown:
        raise ValueError(f"unknown question types in config: {sorted(unknown)}")
    size = getattr(config.splits, split)
    rejections: Counter[tuple[str, str]] = Counter()
    examples = [generate_example(config, split, i, limits, rejections) for i in range(size)]
    return examples, rejections


# ---------------------------------------------------------------------------
# JSON Lines


def example_to_json(example: Example, include_sql: bool = True) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": example.id,
        "split": example.split,
        "theme": example.theme,
        "qtype": example.qtype,
        "phrasing": example.phrasing,
        "question": example.question,
        "table": example.databases[0].table,
        "columns": [list(c) for c in example.databases[0].columns],
        "databases": [[list(row) for row in db.rows] for db in example.databases],
        "answers": [[list(row) for row in rows] for rows in example.answers],
        "null_affected": list(example.null_affected),
    }
    if include_sql:
        record["sql"] = example.sql
    return record


def example_from_json(record: dict[str, Any]) -> Example:
    columns = tuple((name, sql_type) for name, sql_type in record["columns"])
    databases = tuple(
        Database(record["table"], columns, tuple(tuple(row) for row in rows))
        for rows in record["databases"]
    )
    return Example(
        id=record["id"],
        split=record["split"],
        theme=record["theme"],
        qtype=record["qtype"],
        phrasing=record["phrasing"],
        question=record["question"],
        sql=record.get("sql"),
        databases=databases,
        answers=tuple(tuple(tuple(row) for row in rows) for rows in record["answers"]),
        null_affected=tuple(record["null_affected"]),
    )


def _dumps(record: dict[str, Any]) -> str:
    # Sorted keys and fixed separators: the same record always gives the same bytes.
    # allow_nan=False: NaN is not valid JSON and never a real answer.
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    text = "".join(_dumps(r) + "\n" for r in records)
    path.write_bytes(text.encode("utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_examples(path: Path) -> list[Example]:
    return [example_from_json(r) for r in read_jsonl(path)]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# The whole dataset


def _share(flags: Iterable[bool]) -> float:
    flags = list(flags)
    return round(sum(flags) / len(flags), 4)


def summarise(
    examples: Mapping[str, Sequence[Example]], rejections: Counter[tuple[str, str]]
) -> dict[str, Any]:
    """Counts per split and type, NULL effect, row counts, rejection rates."""
    all_examples = [e for split in SPLITS for e in examples[split]]
    accepted = Counter(e.qtype for e in all_examples)
    rejected = Counter[str]()
    for (qtype, _), n in rejections.items():
        rejected[qtype] += n
    rows = [len(db.rows) for e in all_examples for db in e.databases]
    return {
        "examples": {split: len(examples[split]) for split in SPLITS},
        "per_type": {
            split: dict(sorted(Counter(e.qtype for e in examples[split]).items()))
            for split in SPLITS
        },
        "per_theme": dict(sorted(Counter(e.theme for e in all_examples).items())),
        "rows_per_database": {
            "min": min(rows),
            "mean": round(sum(rows) / len(rows), 2),
            "max": max(rows),
        },
        "null_affected": {
            "sibling_0": _share(e.null_affected[0] for e in all_examples),
            "any_sibling": _share(any(e.null_affected) for e in all_examples),
            "per_type_sibling_0": {
                q: _share(e.null_affected[0] for e in all_examples if e.qtype == q)
                for q in sorted(accepted)
            },
        },
        "rejection_rate": {
            q: round(rejected[q] / (rejected[q] + accepted[q]), 4) for q in sorted(accepted)
        },
        "rejection_reasons": {
            q: dict(sorted((r, n) for (qt, r), n in rejections.items() if qt == q))
            for q in sorted(accepted)
        },
    }


def write_dataset(
    config: DataConfig, out_dir: Path, limits: RunnerLimits, config_path: Path | None = None
) -> dict[str, Any]:
    """Generate all splits into `out_dir`; return the data summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    examples: dict[str, list[Example]] = {}
    rejections: Counter[tuple[str, str]] = Counter()
    for split in SPLITS:
        examples[split], split_rejections = generate_split(config, split, limits)
        rejections.update(split_rejections)

    write_jsonl(out_dir / "train_gold.jsonl", (example_to_json(e) for e in examples["train_gold"]))
    write_jsonl(
        out_dir / "train_answers.jsonl",
        (example_to_json(e, include_sql=False) for e in examples["train_answers"]),
    )
    write_jsonl(
        out_dir / "train_answers_sql.jsonl",
        ({"id": e.id, "sql": e.sql} for e in examples["train_answers"]),
    )
    write_jsonl(out_dir / "test.jsonl", (example_to_json(e) for e in examples["test"]))

    files = ["train_gold.jsonl", "train_answers.jsonl", "train_answers_sql.jsonl", "test.jsonl"]
    manifest = {
        "seed": config.seed,
        "config_sha256": sha256_file(config_path) if config_path else None,
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "files": {name: sha256_file(out_dir / name) for name in files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return summarise(examples, rejections)


def format_summary(summary: dict[str, Any]) -> str:
    """A short plain-text table for the terminal."""
    lines = ["examples: " + ", ".join(f"{k} {v}" for k, v in summary["examples"].items())]
    lines.append(
        f"{'type':12}{'gold':>6}{'answers':>9}{'test':>6}{'rejected':>10}{'NULL-aff.':>11}"
    )
    for q in summary["rejection_rate"]:
        counts = [summary["per_type"][s].get(q, 0) for s in SPLITS]
        lines.append(
            f"{q:12}{counts[0]:>6}{counts[1]:>9}{counts[2]:>6}"
            f"{summary['rejection_rate'][q]:>10.1%}"
            f"{summary['null_affected']['per_type_sibling_0'][q]:>11.1%}"
        )
    na = summary["null_affected"]
    lines.append(
        f"NULL-affected answers: {na['sibling_0']:.1%} on sibling 0, "
        f"{na['any_sibling']:.1%} on at least one sibling"
    )
    lines.append("themes: " + ", ".join(f"{k} {v}" for k, v in summary["per_theme"].items()))
    r = summary["rows_per_database"]
    lines.append(f"rows per database: min {r['min']}, mean {r['mean']}, max {r['max']}")
    return "\n".join(lines)
