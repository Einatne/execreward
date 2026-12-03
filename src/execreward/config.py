"""Load TOML files from configs/ into typed, validated settings objects.

Each loader reads one file with the standard library's `tomllib`, checks that
the keys are exactly the expected ones (a typo is an error, not a silently
ignored setting), checks types and ranges, and returns a frozen dataclass.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


class ConfigError(ValueError):
    """A config file is missing a key, has an extra key, or has a bad value."""


@dataclass(frozen=True)
class SplitSizes:
    train_gold: int
    train_answers: int
    test: int


@dataclass(frozen=True)
class DatabaseSettings:
    siblings: int
    min_rows: int
    max_rows: int
    null_rate: float
    tables_per_database: int


@dataclass(frozen=True)
class QuestionSettings:
    types: tuple[str, ...]


@dataclass(frozen=True)
class DataConfig:
    seed: int
    splits: SplitSizes
    database: DatabaseSettings
    questions: QuestionSettings


@dataclass(frozen=True)
class RunnerLimits:
    """Resource limits for one query run. See configs/runner.toml."""

    progress_interval: int = 1000
    max_vm_steps: int = 5_000_000
    timeout_s: float = 1.0
    max_rows: int = 1000
    max_sql_length: int = 10_000


DTYPES = ("float32", "float16", "bfloat16")


@dataclass(frozen=True)
class ModelSpec:
    """One model and how to load it. See configs/models.toml."""

    name: str  # Hugging Face repository, or a local directory
    dtype: str = "float32"


@dataclass(frozen=True)
class TimingConfig:
    """The timing test. See configs/timing.toml."""

    seed: int
    questions: int
    samples: int
    temperature: float
    max_new_tokens: int
    micro_batch: int
    lora_r: int
    lora_alpha: int
    warmup: int
    repeats: int
    eval_questions: int
    rl_steps: int
    validate_every: int
    validation_questions: int
    test_questions: int
    budget_hours: float


TRAIN_SPLITS = ("train_gold", "train_answers")


@dataclass(frozen=True)
class SftConfig:
    """Supervised fine-tuning. See configs/sft_small.toml."""

    seed: int
    splits: tuple[str, ...]  # train_answers is read with its hidden SQL
    examples: int  # the first N examples of those splits
    epochs: int
    batch_size: int
    lr: float
    warmup_fraction: float  # share of steps over which the learning rate rises
    max_grad_norm: float
    lora_r: int
    lora_alpha: int


@dataclass(frozen=True)
class GrpoConfig:
    """RL with the execution reward. See configs/grpo.toml."""

    seed: int
    steps: int
    questions: int  # questions per step
    samples: int  # sampled replies per question (the group)
    temperature: float
    max_new_tokens: int
    micro_batch: int
    lr: float
    warmup_fraction: float
    max_grad_norm: float
    validate_every: int  # also when a checkpoint is saved
    validation_questions: int  # the first N answers-only questions, never trained on


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation settings. See configs/eval.toml."""

    seed: int
    resamples: int
    level: float
    floor_queries: tuple[str, ...]
    max_new_tokens: int
    batch_size: int


def _check_keys(table: dict[str, Any], expected: set[str], where: str) -> None:
    missing = expected - table.keys()
    extra = table.keys() - expected
    if missing or extra:
        raise ConfigError(f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")


def _get(table: dict[str, Any], key: str, kind: type[T], where: str) -> T:
    value = table[key]
    # bool is a subclass of int in Python; `true` must not pass as a count.
    if isinstance(value, bool) and kind is not bool:
        raise ConfigError(f"{where}.{key}: expected {kind.__name__}, got bool")
    if kind is float and isinstance(value, int):
        value = float(value)
    if not isinstance(value, kind):
        raise ConfigError(f"{where}.{key}: expected {kind.__name__}, got {type(value).__name__}")
    return value


def _positive(value: int, name: str) -> int:
    if value <= 0:
        raise ConfigError(f"{name} must be positive, got {value}")
    return value


def _read(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def load_data_config(path: str | Path) -> DataConfig:
    raw = _read(Path(path))
    _check_keys(raw, {"seed", "splits", "database", "questions"}, "data")

    s = _get(raw, "splits", dict, "data")
    _check_keys(s, {"train_gold", "train_answers", "test"}, "splits")
    splits = SplitSizes(
        train_gold=_positive(_get(s, "train_gold", int, "splits"), "splits.train_gold"),
        train_answers=_positive(_get(s, "train_answers", int, "splits"), "splits.train_answers"),
        test=_positive(_get(s, "test", int, "splits"), "splits.test"),
    )

    d = _get(raw, "database", dict, "data")
    _check_keys(
        d, {"siblings", "min_rows", "max_rows", "null_rate", "tables_per_database"}, "database"
    )
    database = DatabaseSettings(
        siblings=_get(d, "siblings", int, "database"),
        min_rows=_get(d, "min_rows", int, "database"),
        max_rows=_get(d, "max_rows", int, "database"),
        null_rate=_get(d, "null_rate", float, "database"),
        tables_per_database=_get(d, "tables_per_database", int, "database"),
    )
    if database.siblings < 2:
        raise ConfigError("database.siblings must be at least 2 for a strict score")
    if not 1 <= database.min_rows <= database.max_rows:
        raise ConfigError("database rows: need 1 <= min_rows <= max_rows")
    if not 0.0 <= database.null_rate < 1.0:
        raise ConfigError("database.null_rate must be in [0, 1)")
    if database.tables_per_database != 1:
        raise ConfigError("database.tables_per_database: only 1 is implemented (joins are off)")

    q = _get(raw, "questions", dict, "data")
    _check_keys(q, {"types"}, "questions")
    types = _get(q, "types", list, "questions")
    if not types or not all(isinstance(t, str) for t in types) or len(set(types)) != len(types):
        raise ConfigError("questions.types must be a non-empty list of distinct strings")

    return DataConfig(
        seed=_get(raw, "seed", int, "data"),
        splits=splits,
        database=database,
        questions=QuestionSettings(types=tuple(types)),
    )


def load_runner_limits(path: str | Path) -> RunnerLimits:
    raw = _read(Path(path))
    keys = {"progress_interval", "max_vm_steps", "timeout_s", "max_rows", "max_sql_length"}
    _check_keys(raw, keys, "runner")
    limits = RunnerLimits(
        progress_interval=_positive(
            _get(raw, "progress_interval", int, "runner"), "progress_interval"
        ),
        max_vm_steps=_positive(_get(raw, "max_vm_steps", int, "runner"), "max_vm_steps"),
        timeout_s=_get(raw, "timeout_s", float, "runner"),
        max_rows=_positive(_get(raw, "max_rows", int, "runner"), "max_rows"),
        max_sql_length=_positive(_get(raw, "max_sql_length", int, "runner"), "max_sql_length"),
    )
    if limits.timeout_s <= 0:
        raise ConfigError("timeout_s must be positive")
    return limits


def load_eval_config(path: str | Path) -> EvalConfig:
    raw = _read(Path(path))
    _check_keys(raw, {"seed", "bootstrap", "floor", "generation"}, "eval")

    b = _get(raw, "bootstrap", dict, "eval")
    _check_keys(b, {"resamples", "level"}, "bootstrap")
    resamples = _positive(_get(b, "resamples", int, "bootstrap"), "bootstrap.resamples")
    level = _get(b, "level", float, "bootstrap")
    if not 0.0 < level < 1.0:
        raise ConfigError("bootstrap.level must be in (0, 1)")

    f = _get(raw, "floor", dict, "eval")
    _check_keys(f, {"queries"}, "floor")
    queries = _get(f, "queries", list, "floor")
    if not queries or not all(isinstance(q, str) and q.strip() for q in queries):
        raise ConfigError("floor.queries must be a non-empty list of non-empty strings")

    g = _get(raw, "generation", dict, "eval")
    _check_keys(g, {"max_new_tokens", "batch_size"}, "generation")

    return EvalConfig(
        seed=_get(raw, "seed", int, "eval"),
        resamples=resamples,
        level=level,
        floor_queries=tuple(queries),
        max_new_tokens=_positive(_get(g, "max_new_tokens", int, "generation"), "max_new_tokens"),
        batch_size=_positive(_get(g, "batch_size", int, "generation"), "batch_size"),
    )


def load_model_specs(path: str | Path) -> dict[str, ModelSpec]:
    """All models in the file, keyed "default" and "fallback", plus "active"."""
    raw = _read(Path(path))
    _check_keys(raw, {"active", "dtype", "default", "fallback"}, "models")
    dtype = _get(raw, "dtype", str, "models")
    if dtype not in DTYPES:
        raise ConfigError(f"dtype must be one of {DTYPES}, got {dtype!r}")

    specs: dict[str, ModelSpec] = {}
    for key in ("default", "fallback"):
        m = _get(raw, key, dict, "models")
        _check_keys(m, {"name"}, key)
        specs[key] = ModelSpec(_get(m, "name", str, key), dtype)
    active = _get(raw, "active", str, "models")
    if active not in specs:
        raise ConfigError(f"active must be 'default' or 'fallback', got {active!r}")
    specs["active"] = specs[active]
    return specs


_TIMING_KEYS: dict[str, type] = {
    "seed": int,
    "questions": int,
    "samples": int,
    "temperature": float,
    "max_new_tokens": int,
    "micro_batch": int,
    "lora_r": int,
    "lora_alpha": int,
    "warmup": int,
    "repeats": int,
    "eval_questions": int,
    "rl_steps": int,
    "validate_every": int,
    "validation_questions": int,
    "test_questions": int,
    "budget_hours": float,
}


def load_timing_config(path: str | Path) -> TimingConfig:
    raw = _read(Path(path))
    _check_keys(raw, set(_TIMING_KEYS), "timing")
    values: dict[str, Any] = {}
    for key, kind in _TIMING_KEYS.items():
        value: Any = _get(raw, key, kind, "timing")
        if key != "seed" and value <= 0:
            raise ConfigError(f"{key} must be positive, got {value}")
        values[key] = value
    return TimingConfig(**values)


_SFT_NUMBERS: dict[str, type] = {
    "examples": int,
    "epochs": int,
    "batch_size": int,
    "lr": float,
    "max_grad_norm": float,
    "lora_r": int,
    "lora_alpha": int,
}


def load_sft_config(path: str | Path) -> SftConfig:
    raw = _read(Path(path))
    _check_keys(raw, {"seed", "splits", "warmup_fraction", *_SFT_NUMBERS}, "sft")
    splits = _get(raw, "splits", list, "sft")
    # The test split is never a training split.
    if not splits or len(set(splits)) != len(splits) or not set(splits) <= set(TRAIN_SPLITS):
        raise ConfigError(f"sft.splits must be distinct names from {TRAIN_SPLITS}, got {splits}")
    numbers: dict[str, Any] = {}
    for key, kind in _SFT_NUMBERS.items():
        value: Any = _get(raw, key, kind, "sft")
        if value <= 0:
            raise ConfigError(f"{key} must be positive, got {value}")
        numbers[key] = value
    warmup = _get(raw, "warmup_fraction", float, "sft")
    if not 0.0 <= warmup < 1.0:
        raise ConfigError("warmup_fraction must be in [0, 1)")
    return SftConfig(
        seed=_get(raw, "seed", int, "sft"),
        splits=tuple(splits),
        warmup_fraction=warmup,
        **numbers,
    )


_GRPO_NUMBERS: dict[str, type] = {
    "steps": int,
    "questions": int,
    "samples": int,
    "temperature": float,
    "max_new_tokens": int,
    "micro_batch": int,
    "lr": float,
    "max_grad_norm": float,
    "validate_every": int,
    "validation_questions": int,
}


def load_grpo_config(path: str | Path) -> GrpoConfig:
    raw = _read(Path(path))
    _check_keys(raw, {"seed", "warmup_fraction", *_GRPO_NUMBERS}, "grpo")
    numbers: dict[str, Any] = {}
    for key, kind in _GRPO_NUMBERS.items():
        value: Any = _get(raw, key, kind, "grpo")
        if value <= 0:
            raise ConfigError(f"{key} must be positive, got {value}")
        numbers[key] = value
    if numbers["samples"] < 2:
        raise ConfigError("samples must be at least 2: a group of one has no spread")
    warmup = _get(raw, "warmup_fraction", float, "grpo")
    if not 0.0 <= warmup < 1.0:
        raise ConfigError("warmup_fraction must be in [0, 1)")
    return GrpoConfig(seed=_get(raw, "seed", int, "grpo"), warmup_fraction=warmup, **numbers)
