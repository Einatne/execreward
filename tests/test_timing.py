"""The timing test and predict_replies, on the tiny random model."""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from execreward.config import (  # noqa: E402
    ModelSpec,
    RunnerLimits,
    SplitSizes,
    load_data_config,
    load_timing_config,
)
from execreward.generate import generate_split  # noqa: E402
from execreward.modeling import (  # noqa: E402
    decode,
    encode_prompt,
    generate,
    load_model,
    predict_replies,
)
from execreward.prompts import build_messages  # noqa: E402
from execreward.timing import project, time_greedy_eval, time_rl_steps  # noqa: E402

pytestmark = pytest.mark.needs_torch

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = ModelSpec("hf-internal-testing/tiny-random-LlamaForCausalLM")
CPU = torch.device("cpu")
DATA = replace(
    load_data_config(CONFIGS / "data.toml"),
    splits=SplitSizes(train_gold=1, train_answers=6, test=6),
)
TEST, _ = generate_split(DATA, "test", RunnerLimits())
TRAIN, _ = generate_split(DATA, "train_answers", RunnerLimits())
SMALL = replace(
    load_timing_config(CONFIGS / "timing.toml"),
    questions=2,
    samples=3,
    max_new_tokens=6,
    micro_batch=4,
    lora_r=2,
    lora_alpha=4,
    warmup=1,
    repeats=2,
)


def test_predict_replies_keeps_the_order_of_the_questions() -> None:
    lm = load_model(TINY, CPU)
    records = predict_replies(lm, TEST, max_new_tokens=5, batch_size=4)
    assert [r["id"] for r in records] == [e.id for e in TEST]
    for example, record in zip(TEST, records, strict=True):
        alone = generate(lm, [encode_prompt(lm, build_messages(example))], max_new_tokens=5)[0]
        assert record["reply"] == decode(lm, alone)
        assert record["reply_tokens"] == len(alone) <= 5
        assert record["hit_limit"] == (len(alone) == 5 and alone[-1] != lm.eos_id)


def test_time_greedy_eval() -> None:
    lm = load_model(TINY, CPU)
    out = time_greedy_eval(lm, TEST[:3], max_new_tokens=4, batch_size=2)
    assert out["questions"] == 3 and out["seconds_per_question"] > 0


def test_rl_steps_run_and_train_the_adapters() -> None:
    lm = load_model(TINY, CPU)
    out = time_rl_steps(lm, TRAIN, SMALL)
    assert len(out["steps"]) == 3 and [s["warmup"] for s in out["steps"]] == [True, False, False]
    assert all(s["sequences"] == 6 for s in out["steps"])
    assert out["step_s"] == pytest.approx(sum(out["median"].values()))
    assert out["peak_memory_gb"] is None  # CPU
    # LoRA's B matrices start at zero; after three updates they have moved.
    moved = [p.abs().sum() > 0 for n, p in lm.model.named_parameters() if "lora_B" in n]
    assert moved and all(moved)


def test_rl_steps_need_enough_questions() -> None:
    lm = load_model(TINY, CPU)
    with pytest.raises(ValueError, match="need 6 examples"):
        time_rl_steps(lm, TRAIN[:5], SMALL)


def test_projection_arithmetic() -> None:
    config = load_timing_config(CONFIGS / "timing.toml")  # 300 steps, 6 validations of 100
    out = project(config, step_s=30.0, greedy_s_per_question=0.5)
    assert out["rl_steps_hours"] == pytest.approx(300 * 30 / 3600)
    assert out["validation_hours"] == pytest.approx(6 * 100 * 0.5 / 3600)
    assert out["test_eval_hours"] == pytest.approx(500 * 0.5 / 3600)
    assert out["within_budget"] == (out["rl_run_hours"] <= 3.0)
    assert not project(config, step_s=40.0, greedy_s_per_question=0.5)["within_budget"]
