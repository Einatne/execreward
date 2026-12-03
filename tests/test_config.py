from pathlib import Path

import pytest

from execreward.config import (
    ConfigError,
    RunnerLimits,
    load_data_config,
    load_eval_config,
    load_grpo_config,
    load_runner_limits,
    load_sft_config,
    load_timing_config,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

GOOD_DATA = """
seed = 7
[splits]
train_gold = 3
train_answers = 4
test = 5
[database]
siblings = 4
min_rows = 10
max_rows = 30
null_rate = 0.1
tables_per_database = 1
[questions]
types = ["count", "filter"]
"""


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "c.toml"
    p.write_text(text)
    return p


def test_repo_configs_load() -> None:
    data = load_data_config(CONFIGS / "data.toml")
    assert data.splits.train_gold == 300
    assert data.database.siblings == 4
    assert len(data.questions.types) == 6
    assert load_runner_limits(CONFIGS / "runner.toml") == RunnerLimits()


def test_good_data_config(tmp_path: Path) -> None:
    cfg = load_data_config(_write(tmp_path, GOOD_DATA))
    assert cfg.seed == 7
    assert cfg.questions.types == ("count", "filter")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("seed = 7", "seed = 7\nsede = 1"),  # unknown key (typo)
        ("test = 5", ""),  # missing key
        ("siblings = 4", "siblings = 1"),  # strict score needs >= 2
        ("max_rows = 30", "max_rows = 5"),  # min_rows > max_rows
        ("null_rate = 0.1", "null_rate = 1.5"),
        ("tables_per_database = 1", "tables_per_database = 2"),  # joins not built
        ("siblings = 4", "siblings = true"),  # bool is not an int here
        ('types = ["count", "filter"]', 'types = ["count", "count"]'),
        ("train_gold = 3", "train_gold = 0"),
    ],
)
def test_bad_data_config(tmp_path: Path, old: str, new: str) -> None:
    assert old in GOOD_DATA
    with pytest.raises(ConfigError):
        load_data_config(_write(tmp_path, GOOD_DATA.replace(old, new)))


def test_bad_runner_config(tmp_path: Path) -> None:
    text = (CONFIGS / "runner.toml").read_text().replace("timeout_s = 1.0", "timeout_s = 0")
    with pytest.raises(ConfigError):
        load_runner_limits(_write(tmp_path, text))


def test_eval_config_loads_and_checks(tmp_path: Path) -> None:
    cfg = load_eval_config(CONFIGS / "eval.toml")
    assert cfg.resamples == 10_000 and cfg.level == 0.95
    assert "SELECT 1" in cfg.floor_queries
    text = (CONFIGS / "eval.toml").read_text()
    for bad in (text.replace("0.95", "1.0"), text.replace("10_000", "0"), text + "\nextra = 1\n"):
        with pytest.raises(ConfigError):
            load_eval_config(_write(tmp_path, bad))


def test_timing_config_loads_and_checks(tmp_path: Path) -> None:
    cfg = load_timing_config(CONFIGS / "timing.toml")
    assert (cfg.questions, cfg.samples, cfg.rl_steps) == (4, 8, 300)
    assert cfg.eval_questions == 64 and cfg.warmup == 1
    text = (CONFIGS / "timing.toml").read_text()
    for bad in (
        text.replace("samples = 8", "samples = 0"),
        text.replace("repeats = 3", "repeats = 3\nrepeat = 1"),
        text.replace("warmup = 1", "warmup = 0"),
        text.replace("temperature = 1.0", 'temperature = "hot"'),
    ):
        with pytest.raises(ConfigError):
            load_timing_config(_write(tmp_path, bad))


def test_sft_configs_differ_only_in_data_and_epochs() -> None:
    small = load_sft_config(CONFIGS / "sft_small.toml")
    full = load_sft_config(CONFIGS / "sft_full.toml")
    assert (small.splits, small.examples, small.epochs) == (("train_gold",), 10, 57)
    assert (full.splits, full.examples, full.epochs) == (("train_gold", "train_answers"), 3300, 3)
    data = {"splits": None, "examples": None, "epochs": None}
    assert small.__dict__ | data == full.__dict__ | data


def test_sweep_configs_differ_from_small_only_in_examples_and_epochs() -> None:
    small = load_sft_config(CONFIGS / "sft_small.toml")
    for n in (25, 50, 100, 300):
        sweep = load_sft_config(CONFIGS / f"sft_n{n}.toml")
        assert sweep.examples == n
        assert 54 <= sweep.epochs * -(-n // sweep.batch_size) <= 60  # about 57 steps
        same = {"examples": None, "epochs": None}
        assert sweep.__dict__ | same == small.__dict__ | same


def test_sft_config_checks(tmp_path: Path) -> None:
    text = (CONFIGS / "sft_small.toml").read_text()
    for bad in (
        text.replace('["train_gold"]', '["train_gold", "test"]'),  # never train on test
        text.replace('["train_gold"]', "[]"),
        text.replace('["train_gold"]', '["train_gold", "train_gold"]'),
        text.replace("epochs = 57", "epochs = 0"),
        text.replace("examples = 10", "examples = 0"),
        text.replace("lr = 2e-4", "lr = -1.0"),
        text.replace("warmup_fraction = 0.1", "warmup_fraction = 1.0"),
        text.replace("lora_r = 16", "lora_r = 16\nlora_rank = 8"),
    ):
        with pytest.raises(ConfigError):
            load_sft_config(_write(tmp_path, bad))


def test_grpo_config_loads_and_checks(tmp_path: Path) -> None:
    config = load_grpo_config(CONFIGS / "grpo.toml")
    assert (config.steps, config.questions, config.samples) == (300, 4, 8)
    assert config.temperature == 1.0
    text = (CONFIGS / "grpo.toml").read_text()
    for bad in (
        text.replace("samples = 8", "samples = 1"),  # a group of one has no spread
        text.replace("steps = 300", "steps = 0"),
        text.replace("lr = 2e-5", "lr = -1.0"),
        text.replace("warmup_fraction = 0.1", "warmup_fraction = 1.0"),
        text.replace("seed = 0", 'seed = 0\nsplit = "test"'),  # unknown key
    ):
        with pytest.raises(ConfigError):
            load_grpo_config(_write(tmp_path, bad))
