"""RL: group-normalised advantages, the GRPO loss, and the training loop.

Model tests use the tiny random model of test_modeling.py, on CPU.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from execreward import grpo  # noqa: E402
from execreward.config import (  # noqa: E402
    ModelSpec,
    RunnerLimits,
    SplitSizes,
    load_data_config,
    load_grpo_config,
)
from execreward.evaluate import Category, Score  # noqa: E402
from execreward.generate import Example, read_examples, read_jsonl, write_dataset  # noqa: E402
from execreward.grpo import group_advantages, grpo_loss  # noqa: E402
from execreward.modeling import (  # noqa: E402
    LoadedModel,
    add_lora,
    encode_prompt,
    load_adapter,
    load_model,
    sequence_logprobs,
)
from execreward.sft import sft_loss  # noqa: E402

pytestmark = pytest.mark.needs_torch

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = ModelSpec("hf-internal-testing/tiny-random-LlamaForCausalLM")
CPU = torch.device("cpu")


def test_advantages_sum_to_zero_within_each_group() -> None:
    rewards = torch.tensor([1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1], dtype=torch.float)
    adv = group_advantages(rewards, group_size=4)
    assert adv.view(3, 4).sum(dim=1).tolist() == pytest.approx([0, 0, 0], abs=1e-6)
    # One right out of four: mean 0.25, sample std 0.5.
    assert adv[8:].tolist() == pytest.approx([-0.5, -0.5, -0.5, 1.5], abs=1e-3)
    assert (adv[rewards == 1] > 0).all() and (adv[rewards == 0] < 0).all()


def test_identical_rewards_give_zero_advantage() -> None:
    rewards = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float)
    assert group_advantages(rewards, group_size=4).tolist() == [0.0] * 8


def _samples(lm: LoadedModel) -> tuple[list[list[int]], list[list[int]]]:
    prompt = encode_prompt(lm, [{"role": "user", "content": "How many orders?"}])
    replies = ["```sql\nSELECT COUNT(*) FROM orders;\n```", "SELECT 1"]
    completions = [lm.tokenizer.encode(r, add_special_tokens=False) + [lm.eos_id] for r in replies]
    return [prompt, prompt], completions


def test_with_unit_advantages_the_loss_is_the_sft_loss() -> None:
    lm = load_model(TINY, CPU)
    prompts, completions = _samples(lm)
    tokens = sum(len(c) for c in completions)
    with torch.no_grad():
        ours = grpo_loss(lm, prompts, completions, torch.ones(2), tokens)
        assert float(ours) == pytest.approx(float(sft_loss(lm, prompts, completions)), abs=1e-6)
        # Split into micro-batches, the parts add up to the whole.
        parts = [grpo_loss(lm, prompts[i : i + 1], completions[i : i + 1], torch.ones(1), tokens)
                 for i in range(2)]  # fmt: skip
        assert float(sum(parts)) == pytest.approx(float(ours), abs=1e-6)


def test_one_step_raises_the_rewarded_sample_and_lowers_the_other() -> None:
    lm = load_model(TINY, CPU)
    torch.manual_seed(0)
    add_lora(lm, r=8, alpha=16)
    prompts, completions = _samples(lm)
    advantages = group_advantages(torch.tensor([1.0, 0.0]), group_size=2)
    with torch.no_grad():
        before = sequence_logprobs(lm, prompts, completions)

    params = [p for p in lm.model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=1.0)
    grpo_loss(lm, prompts, completions, advantages, sum(len(c) for c in completions)).backward()
    optimizer.step()

    with torch.no_grad():
        after = sequence_logprobs(lm, prompts, completions)
    assert after[0] > before[0]  # rewarded: likelier
    assert after[1] < before[1]  # not rewarded: less likely


# ---------------------------------------------------------------------------
# The loop, on the tiny model. Its replies are gibberish and would never earn
# a reward, so the reward is faked: an odd-length reply counts as correct.
# That gives groups with mixed rewards, hence real gradients.


@pytest.fixture(scope="module")
def answers(tmp_path_factory: pytest.TempPathFactory) -> list[Example]:
    config = replace(
        load_data_config(CONFIGS / "data.toml"),
        splits=SplitSizes(train_gold=1, train_answers=12, test=1),
    )
    out = tmp_path_factory.mktemp("data")
    write_dataset(config, out, RunnerLimits())
    return read_examples(out / "train_answers.jsonl")


@pytest.fixture(autouse=True)
def fake_reward(monkeypatch: pytest.MonkeyPatch) -> None:
    def score(example: Example, reply: str, limits: RunnerLimits | None = None) -> Score:
        category = Category.CORRECT if len(reply) % 2 else Category.WRONG_RESULT
        return Score(example.id, example.qtype, category, None, None)

    monkeypatch.setattr(grpo, "score_reply", score)


CONFIG = replace(
    load_grpo_config(CONFIGS / "grpo.toml"),
    steps=4, questions=2, samples=4, max_new_tokens=8, micro_batch=3, lr=1e-2,
    validate_every=2, validation_questions=2,
)  # fmt: skip


def _start() -> LoadedModel:
    lm = load_model(TINY, CPU)
    torch.manual_seed(0)
    add_lora(lm, r=8, alpha=16)
    return lm


def _run(
    lm: LoadedModel,
    answers: list[Example],
    out: Path,
    resume: bool = False,
    stop_after: int | None = None,
) -> None:
    val, rest = answers[: CONFIG.validation_questions], answers[CONFIG.validation_questions :]
    grpo.train(lm, rest, val, CONFIG, out, resume, stop_after, eval_tokens=8, eval_batch=2)


def _weights(lm: LoadedModel) -> dict[str, list[float]]:
    return {n: p.flatten().tolist() for n, p in lm.model.named_parameters() if "lora_" in n}


def _steps(out: Path) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in r.items() if k != "seconds"} for r in read_jsonl(out / "train_log.jsonl")
    ]


def test_the_loop_logs_validates_and_checkpoints(answers: list[Example], tmp_path: Path) -> None:
    lm = _start()
    before = _weights(lm)
    _run(lm, answers, tmp_path)
    steps = _steps(tmp_path)
    assert [r["step"] for r in steps] == [0, 1, 2, 3]
    assert all(0 <= r["reward"] <= 1 and 0 <= r["all_equal_groups"] <= 1 for r in steps)
    assert any(r["all_equal_groups"] < 1 and r["grad_norm"] > 0 for r in steps)  # mixed rewards
    assert [r["step"] for r in read_jsonl(tmp_path / "val_log.jsonl")] == [0, 2, 4]
    assert (tmp_path / "adapter_model.safetensors").exists()
    assert _weights(lm) != before
    with pytest.raises(FileExistsError):  # a checkpoint is never overwritten by a new run
        _run(_start(), answers, tmp_path)


def test_a_resumed_run_repeats_the_uninterrupted_one(
    answers: list[Example], tmp_path: Path
) -> None:
    straight = _start()
    _run(straight, answers, tmp_path / "straight")

    _run(_start(), answers, tmp_path / "resumed", stop_after=2)
    assert len(_steps(tmp_path / "resumed")) == 2
    resumed = load_model(TINY, CPU)
    load_adapter(resumed, tmp_path / "resumed", trainable=True)
    _run(resumed, answers, tmp_path / "resumed", resume=True)

    assert _steps(tmp_path / "resumed") == _steps(tmp_path / "straight")
    a, b = _weights(resumed), _weights(straight)
    assert a.keys() == b.keys()
    for name in a:
        assert a[name] == pytest.approx(b[name], abs=1e-6)
