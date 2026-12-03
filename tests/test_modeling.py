"""Model loading, generation and sequence log-probabilities, on a tiny random model.

The model has random weights (about 1M parameters), so its text is gibberish;
these tests check the plumbing: padding, masking, positions, gradients.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from execreward.config import ConfigError, ModelSpec, load_model_specs  # noqa: E402
from execreward.modeling import (  # noqa: E402
    LoadedModel,
    add_lora,
    decode,
    encode_prompt,
    generate,
    load_model,
    sequence_logprobs,
)

pytestmark = pytest.mark.needs_torch

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = ModelSpec("hf-internal-testing/tiny-random-LlamaForCausalLM")
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def lm() -> LoadedModel:
    return load_model(TINY, CPU)


def _prompts(lm: LoadedModel) -> list[list[int]]:
    texts = ["How many orders?", "Group the students by major and give the total score."]
    return [encode_prompt(lm, [{"role": "user", "content": t}]) for t in texts]


def _manual_logprob(lm: LoadedModel, prompt: list[int], completion: list[int]) -> float:
    """The textbook computation: one unpadded sequence, full logits."""
    ids = torch.tensor([prompt + completion])
    with torch.no_grad():
        logp = torch.log_softmax(lm.model(input_ids=ids).logits[0].float(), dim=-1)
    return sum(float(logp[len(prompt) - 1 + i, t]) for i, t in enumerate(completion))


def test_model_config_loads() -> None:
    specs = load_model_specs(CONFIGS / "models.toml")
    assert specs["active"] == specs["default"]
    assert "135M" in specs["default"].name and specs["default"].dtype == "float16"


def test_model_config_rejects_unknown_keys(tmp_path: Path) -> None:
    text = (CONFIGS / "models.toml").read_text().replace("[fallback]", "[fallback]\nloader = 1")
    path = tmp_path / "m.toml"
    path.write_text(text)
    with pytest.raises(ConfigError):
        load_model_specs(path)


def test_tiny_model_loads_with_a_usable_pad_id(lm: LoadedModel) -> None:
    vocab = lm.model.get_input_embeddings().num_embeddings
    assert 0 <= lm.pad_id < vocab  # the tiny model's config says -1
    assert not lm.model.training


def test_encode_prompt_uses_the_chat_template(lm: LoadedModel) -> None:
    ids = encode_prompt(lm, [{"role": "user", "content": "How many orders?"}])
    assert all(isinstance(t, int) for t in ids)
    text = lm.tokenizer.decode(ids)
    assert "How many orders?" in text and "[INST]" in text  # this model's template


def test_greedy_generation_is_the_same_batched_or_alone(lm: LoadedModel) -> None:
    prompts = _prompts(lm)
    batched = generate(lm, prompts, max_new_tokens=8)
    alone = [generate(lm, [p], max_new_tokens=8)[0] for p in prompts]
    assert batched == alone  # left padding does not change the result
    assert all(0 < len(c) <= 8 for c in batched)
    assert isinstance(decode(lm, batched[0]), str)


def test_sampling_is_seeded(lm: LoadedModel) -> None:
    prompts = _prompts(lm) * 4
    a = generate(lm, prompts, max_new_tokens=8, temperature=1.0, seed=3)
    b = generate(lm, prompts, max_new_tokens=8, temperature=1.0, seed=3)
    c = generate(lm, prompts, max_new_tokens=8, temperature=1.0, seed=4)
    assert a == b and a != c


def test_generation_stops_after_eos(lm: LoadedModel) -> None:
    from execreward.modeling import _trim

    assert _trim([5, 6, lm.eos_id, lm.pad_id, lm.pad_id], lm.eos_id) == [5, 6, lm.eos_id]
    assert _trim([5, 6], lm.eos_id) == [5, 6]


def test_sequence_logprobs_match_the_unpadded_computation(lm: LoadedModel) -> None:
    prompts = _prompts(lm)
    completions = [[100, 200, 300], [7, 8, 9, 10, 11, 12]]  # different lengths: padding
    with torch.no_grad():
        batched = sequence_logprobs(lm, prompts, completions)
    expected = [_manual_logprob(lm, p, c) for p, c in zip(prompts, completions, strict=True)]
    assert batched.shape == (2,)
    assert batched.tolist() == pytest.approx(expected, abs=1e-4)


def test_sequence_logprobs_reject_empty_inputs(lm: LoadedModel) -> None:
    with pytest.raises(ValueError):
        sequence_logprobs(lm, [[1, 2]], [[]])
    with pytest.raises(ValueError):
        sequence_logprobs(lm, [[1, 2]], [[3], [4]])


def test_lora_starts_as_the_identity_and_trains_only_adapters() -> None:
    lm = load_model(TINY, CPU)
    prompts = _prompts(lm)
    completions = [[100, 200, 300], [7, 8, 9]]
    with torch.no_grad():
        before = sequence_logprobs(lm, prompts, completions)
    add_lora(lm, r=4, alpha=8)
    with torch.no_grad():
        after = sequence_logprobs(lm, prompts, completions)
    # B starts at zero, so B @ A adds nothing until the first update.
    assert after.tolist() == pytest.approx(before.tolist(), abs=1e-6)

    trainable = {n for n, p in lm.model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)

    sequence_logprobs(lm, prompts, completions).sum().backward()
    grads = {n for n, p in lm.model.named_parameters() if p.grad is not None}
    assert grads and grads <= trainable
