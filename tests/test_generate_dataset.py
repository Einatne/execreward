"""The whole dataset: determinism, gold SQL on every sibling, split rules, file layout."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from execreward.config import DataConfig, RunnerLimits, SplitSizes, load_data_config
from execreward.generate import (
    SPLITS,
    canonical,
    example_from_json,
    example_to_json,
    read_examples,
    read_jsonl,
    sha256_file,
    write_dataset,
)
from execreward.questions import QUESTION_TYPES, TEST_PHRASING, TRAIN_PHRASINGS
from execreward.runner import run_on_all

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DATA_FILES = ("train_gold.jsonl", "train_answers.jsonl", "train_answers_sql.jsonl", "test.jsonl")

# The real settings, with small splits so the test takes about a second.
SMALL = replace(
    load_data_config(CONFIGS / "data.toml"),
    splits=SplitSizes(train_gold=24, train_answers=24, test=24),
)


def _hashes(out: Path) -> dict[str, str]:
    return {name: sha256_file(out / name) for name in DATA_FILES}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, object]]:
    out = tmp_path_factory.mktemp("data")
    summary = write_dataset(SMALL, out, RunnerLimits())
    return out, summary


def test_same_seed_gives_byte_identical_files(
    dataset: tuple[Path, dict[str, object]], tmp_path: Path
) -> None:
    out, _ = dataset
    write_dataset(SMALL, tmp_path, RunnerLimits())
    assert _hashes(tmp_path) == _hashes(out)


def test_different_seed_gives_different_files(
    dataset: tuple[Path, dict[str, object]], tmp_path: Path
) -> None:
    out, _ = dataset
    write_dataset(replace(SMALL, seed=SMALL.seed + 1), tmp_path, RunnerLimits())
    new, old = _hashes(tmp_path), _hashes(out)
    assert all(new[name] != old[name] for name in DATA_FILES)


def test_manifest_records_the_file_hashes(dataset: tuple[Path, dict[str, object]]) -> None:
    out, _ = dataset
    m = json.loads((out / "manifest.json").read_text())
    assert m["seed"] == SMALL.seed
    assert m["files"] == _hashes(out)


def test_every_gold_query_runs_on_all_siblings(dataset: tuple[Path, dict[str, object]]) -> None:
    out, _ = dataset
    sql_by_id = {r["id"]: r["sql"] for r in read_jsonl(out / "train_answers_sql.jsonl")}
    for name in ("train_gold.jsonl", "train_answers.jsonl", "test.jsonl"):
        for example in read_examples(out / name):
            sql = example.sql if example.sql is not None else sql_by_id[example.id]
            results = run_on_all(example.databases, sql)
            assert all(r.ok for r in results), example.id
            # The stored answers are exactly what the safe runner returns now.
            assert tuple(canonical(r.rows) for r in results) == example.answers, example.id
            assert len(example.databases) == SMALL.database.siblings


def test_answers_only_split_hides_the_sql(dataset: tuple[Path, dict[str, object]]) -> None:
    out, _ = dataset
    records = read_jsonl(out / "train_answers.jsonl")
    assert all("sql" not in r for r in records)
    assert all(example_from_json(r).sql is None for r in records)
    sql_ids = [r["id"] for r in read_jsonl(out / "train_answers_sql.jsonl")]
    assert sql_ids == [r["id"] for r in records]


def test_phrasings_types_and_ids(dataset: tuple[Path, dict[str, object]]) -> None:
    out, _ = dataset
    ids = []
    for split in SPLITS:
        examples = read_examples(out / f"{split}.jsonl")
        ids += [e.id for e in examples]
        allowed = {TEST_PHRASING} if split == "test" else set(TRAIN_PHRASINGS)
        assert {e.phrasing for e in examples} <= allowed
        assert all(e.split == split for e in examples)
        # Round-robin over types: 24 examples, 6 types, 4 each.
        counts = [sum(e.qtype == q for e in examples) for q in QUESTION_TYPES]
        assert counts == [4] * 6
    assert len(set(ids)) == len(ids)


def test_json_round_trip(dataset: tuple[Path, dict[str, object]]) -> None:
    out, _ = dataset
    for example in read_examples(out / "train_gold.jsonl"):
        assert example_from_json(example_to_json(example)) == example


def test_summary(dataset: tuple[Path, dict[str, object]]) -> None:
    _, summary = dataset
    assert summary["examples"] == {"train_gold": 24, "train_answers": 24, "test": 24}
    null_affected = summary["null_affected"]
    assert isinstance(null_affected, dict)
    assert 0 < null_affected["sibling_0"] <= null_affected["any_sibling"] <= 1


def test_canonical_order() -> None:
    assert canonical([("b", 2), ("a", 3), ("a", 1)]) == (("a", 1), ("a", 3), ("b", 2))
    assert canonical([(2.5,), (1,), (None,)]) == ((None,), (1,), (2.5,))


def test_unknown_question_type_is_rejected(tmp_path: Path) -> None:
    bad: DataConfig = replace(SMALL, questions=replace(SMALL.questions, types=("count", "join")))
    with pytest.raises(ValueError):
        write_dataset(bad, tmp_path, RunnerLimits())
