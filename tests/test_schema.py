from pathlib import Path

import pytest

from execreward.config import load_data_config
from execreward.runner import Database
from execreward.schema import THEMES, ColumnSpec, Role, Theme

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_five_distinct_themes() -> None:
    assert len(THEMES) == 5
    assert len({t.table for t in THEMES}) == 5


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.table)
def test_theme_fits_the_data_config(theme: Theme) -> None:
    max_rows = load_data_config(CONFIGS / "data.toml").database.max_rows
    # Unique keys for every row, so "which X ...?" answers name distinct rows.
    key = theme.key
    capacity = len(key.values) if key.sql_type == "TEXT" else int(key.high - key.low) + 1
    assert capacity >= max_rows


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.table)
def test_theme_builds_a_valid_database(theme: Theme) -> None:
    # The runner accepts the theme's names and types as a table definition.
    Database(theme.table, theme.sql_columns(), ())


def _key() -> ColumnSpec:
    return ColumnSpec("id", Role.KEY, "INTEGER", "ID", low=1, high=100)


def _group() -> ColumnSpec:
    return ColumnSpec("kind", Role.CATEGORY, "TEXT", "kind", values=("a", "b", "c"))


def _num(name: str, nullable: bool) -> ColumnSpec:
    return ColumnSpec(name, Role.NUMBER, "INTEGER", name, nullable=nullable, low=0, high=9)


def test_minimal_theme_is_valid() -> None:
    Theme("t", "thing", "things", (_key(), _group(), _num("x", True), _num("y", False)))


@pytest.mark.parametrize(
    "columns",
    [
        (_group(), _key(), _num("x", True), _num("y", False)),  # key not first
        (_key(), _num("x", True), _num("y", False)),  # nothing to group by
        (_key(), _group(), _num("x", False), _num("y", False)),  # no NULLs anywhere numeric
        (_key(), _group(), _num("x", True)),  # only one number
    ],
)
def test_bad_themes(columns: tuple[ColumnSpec, ...]) -> None:
    with pytest.raises(ValueError):
        Theme("t", "thing", "things", columns)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "id", "role": Role.KEY, "sql_type": "INTEGER", "phrase": "", "nullable": True},
        {"name": "c", "role": Role.CATEGORY, "sql_type": "TEXT", "phrase": "", "values": ("a",)},
        {"name": "c", "role": Role.CATEGORY, "sql_type": "TEXT", "phrase": "",
         "values": ("a", "b", "O'Brien")},
        {"name": "n", "role": Role.NUMBER, "sql_type": "INTEGER", "phrase": "", "low": 5,
         "high": 1},
        {"name": "n", "role": Role.NUMBER, "sql_type": "REAL", "phrase": "", "low": 0,
         "high": 1},  # REAL with 0 decimals
    ],
)  # fmt: skip
def test_bad_columns(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ColumnSpec(**kwargs)
