"""Supervised fine-tuning: training data, target format, masked loss, schedule, loop.

Model tests use the tiny random model of test_modeling.py, on CPU.
"""

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from execreward.config import (  # noqa: E402
    ModelSpec,
    RunnerLimits,
    SplitSizes,
    load_data_config,
    load_sft_config,
)
from execreward.evaluate import score_reply  # noqa: E402
from execreward.generate import Example, read_jsonl, write_dataset  # noqa: E402
from execreward.modeling import (  # noqa: E402
    LoadedModel,
    decode,
    load_adapter,
    load_model,
    sequence_logprobs,
)
from execreward.prompts import extract_sql  # noqa: E402
from execreward.sft import (  # noqa: E402
    encode_pair,
    lr_factor,
    read_training_examples,
    sft_loss,
    target_text,
    train,
)

pytestmark = pytest.mark.needs_torch

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = ModelSpec("hf-internal-testing/tiny-random-LlamaForCausalLM")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    config = replace(
        load_data_config(CONFIGS / "data.toml"),
        splits=SplitSizes(train_gold=12, train_answers=12, test=1),
    )
    out = tmp_path_factory.mktemp("data")
    write_dataset(config, out, RunnerLimits())
    return out


@pytest.fixture(scope="module")
def examples(data_dir: Path) -> list[Example]:
    return read_training_examples(data_dir, ["train_gold", "train_answers"])


def test_answers_only_examples_get_their_hidden_sql_back(
    data_dir: Path, examples: list[Example]
) -> None:
    assert [e.split for e in examples] == ["train_gold"] * 12 + ["train_answers"] * 12
    hidden = {r["id"]: r["sql"] for r in read_jsonl(data_dir / "train_answers_sql.jsonl")}
    assert {e.id: e.sql for e in examples[12:]} == hidden
    assert read_training_examples(data_dir, ["train_gold"]) == examples[:12]


def test_every_target_is_a_strictly_correct_reply(examples: list[Example]) -> None:
    for e in examples:
        assert e.sql is not None
        score = score_reply(e, target_text(e.sql))
        assert score.sql == e.sql and score.strict


def test_encoded_target_decodes_to_the_gold_sql(examples: list[Example]) -> None:
    lm = load_model(TINY, CPU)
    prompt, target = encode_pair(lm, examples[0])
    assert target[-1] == lm.eos_id and lm.eos_id not in target[:-1]
    assert extract_sql(decode(lm, target)) == examples[0].sql
    assert prompt and prompt[-1] != lm.eos_id


def test_sft_loss_equals_the_usual_masked_cross_entropy(examples: list[Example]) -> None:
    """Compare with Hugging Face's own loss, labels = -100 on the prompt, one row at a time."""
    lm = load_model(TINY, CPU)
    pairs = [encode_pair(lm, e) for e in examples[:3]]  # different lengths: padding
    total, tokens = 0.0, 0
    with torch.no_grad():
        for prompt, target in pairs:
            ids = torch.tensor([prompt + target])
            labels = torch.tensor([[-100] * len(prompt) + target])
            total += float(lm.model(input_ids=ids, labels=labels).loss) * len(target)
            tokens += len(target)
        ours = float(sft_loss(lm, [p for p, _ in pairs], [t for _, t in pairs]))
    assert ours == pytest.approx(total / tokens, abs=1e-5)


def test_lr_rises_then_falls_to_zero() -> None:
    factors = [lr_factor(s, total=10, warmup=2) for s in range(10)]
    assert factors[:3] == [0.5, 1.0, 1.0]
    assert factors[-1] == pytest.approx(1 / 8)
    assert all(a >= b for a, b in zip(factors[1:], factors[2:], strict=False))
    assert lr_factor(0, total=5, warmup=0) == 1.0


def _fit(examples: list[Example]) -> tuple[LoadedModel, list[dict[str, float]]]:
    config = replace(
        load_sft_config(CONFIGS / "sft_small.toml"), epochs=15, batch_size=2, lr=1e-2, lora_r=8
    )
    lm = load_model(TINY, CPU)
    pairs = [encode_pair(lm, e) for e in examples[:4]]
    return lm, train(lm, pairs, config)


def test_training_lowers_the_loss_reproducibly(examples: list[Example]) -> None:
    """The tiny model starts near log(32000) = 10.37 and cannot go far: its frozen
    output layer is 16 wide with weights of size 0.02, so no token can be made
    much likelier than the rest. A clear, repeatable drop is what this checks; the
    real model's smoke run (scripts/train_sft.py) shows the loss falling far."""
    lm, history = _fit(examples)
    assert len(history) == 15 * 2
    assert max(r["lr"] for r in history) == pytest.approx(1e-2)
    first = history[0]["loss"]
    last_epoch = [r["loss"] for r in history if r["epoch"] == 14]
    assert sum(last_epoch) / len(last_epoch) < first - 0.1
    assert not lm.model.training

    _, again = _fit(examples)
    assert [r["loss"] for r in again] == [r["loss"] for r in history]  # same seed, same run


def test_a_saved_adapter_reloads_to_the_same_model(examples: list[Example], tmp_path: Path) -> None:
    lm, _ = _fit(examples)
    pairs = [encode_pair(lm, e) for e in examples[:2]]
    prompts, targets = [p for p, _ in pairs], [t for _, t in pairs]
    lm.model.save_pretrained(tmp_path)
    reloaded = load_model(TINY, CPU)
    load_adapter(reloaded, tmp_path)
    with torch.no_grad():
        trained = sequence_logprobs(lm, prompts, targets)
        again = sequence_logprobs(reloaded, prompts, targets)
        base = sequence_logprobs(load_model(TINY, CPU), prompts, targets)
    assert again.tolist() == pytest.approx(trained.tolist(), abs=1e-5)
    assert again.tolist() != pytest.approx(base.tolist(), abs=1e-3)  # the adapter did something


def test_a_reloaded_adapter_can_keep_training(examples: list[Example], tmp_path: Path) -> None:
    lm, _ = _fit(examples)
    lm.model.save_pretrained(tmp_path)
    frozen, trainable = load_model(TINY, CPU), load_model(TINY, CPU)
    load_adapter(frozen, tmp_path)
    load_adapter(trainable, tmp_path, trainable=True)
    assert not any(p.requires_grad for p in frozen.model.parameters())
    names = [n for n, p in trainable.model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)  # adapters only; the base stays frozen
