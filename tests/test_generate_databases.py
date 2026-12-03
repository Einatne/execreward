"""Sampling databases and sibling databases from a theme."""

import os
import subprocess
import sys

import pytest

from execreward.config import DatabaseSettings
from execreward.generate import example_rng, fill_nulls, sample_database, sample_siblings
from execreward.runner import run_query
from execreward.schema import THEMES, Role, Theme

SETTINGS = DatabaseSettings(
    siblings=4, min_rows=10, max_rows=30, null_rate=0.1, tables_per_database=1
)


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.table)
def test_values_respect_the_theme(theme: Theme) -> None:
    for i in range(20):
        db = sample_database(theme, example_rng(0, "t", i), SETTINGS)
        assert SETTINGS.min_rows <= len(db.rows) <= SETTINGS.max_rows
        keys = [row[0] for row in db.rows]
        assert None not in keys and len(set(keys)) == len(keys)
        for j, column in enumerate(theme.columns):
            values = [row[j] for row in db.rows]
            if not column.nullable:
                assert None not in values, column.name
            present = [v for v in values if v is not None]
            if column.role is Role.CATEGORY:
                assert set(present) <= set(column.values)
            if column.role is Role.NUMBER:
                assert all(column.low <= v <= column.high for v in present)
                kind = int if column.sql_type == "INTEGER" else float
                assert all(type(v) is kind for v in present)
                assert all(round(v, column.decimals) == v for v in present)


def test_null_rate_is_close_to_the_setting() -> None:
    theme = THEMES[0]
    nullable = [j for j, c in enumerate(theme.columns) if c.nullable]
    cells = nulls = 0
    for i in range(200):
        db = sample_database(theme, example_rng(0, "t", i), SETTINGS)
        for row in db.rows:
            cells += len(nullable)
            nulls += sum(row[j] is None for j in nullable)
    assert 0.08 < nulls / cells < 0.12  # about 8,000 cells; seeded, so not flaky


def test_siblings_share_columns_but_not_rows() -> None:
    siblings = sample_siblings(THEMES[1], example_rng(0, "t", 0), SETTINGS)
    assert len(siblings) == 4
    assert len({(db.table, db.columns) for db in siblings}) == 1
    assert len({db.rows for db in siblings}) == 4


def test_same_seed_same_databases_different_seed_different() -> None:
    def make(seed: int, index: int) -> object:
        return sample_siblings(THEMES[2], example_rng(seed, "train_gold", index), SETTINGS)

    assert make(0, 5) == make(0, 5)
    assert make(0, 5) != make(1, 5)
    assert make(0, 5) != make(0, 6)


def test_rng_does_not_depend_on_pythonhashseed() -> None:
    # Python randomises str hashes per process; string seeding must not.
    code = "from execreward.generate import example_rng; print(example_rng(0, 'test', 3).random())"
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for hash_seed in ("0", "1", "12345")
    }
    assert len(outputs) == 1


def test_fill_nulls() -> None:
    theme = THEMES[0]
    db = sample_database(theme, example_rng(0, "t", 1), SETTINGS)
    assert any(v is None for row in db.rows for v in row)  # this seed has NULLs
    filled = fill_nulls(theme, db, example_rng(0, "fill", 1))
    assert all(v is not None for row in filled.rows for v in row)
    for row, new in zip(db.rows, filled.rows, strict=True):
        assert all(a == b for a, b in zip(row, new, strict=True) if a is not None)


def test_sampled_database_runs() -> None:
    db = sample_database(THEMES[4], example_rng(0, "t", 0), SETTINGS)
    result = run_query(db, "SELECT COUNT(*), COUNT(delay_minutes) FROM flights")
    assert result.ok and result.rows[0][0] == len(db.rows)
