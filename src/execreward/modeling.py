"""Load the model, tokenizer and LoRA adapters; generate; compute sequence log-probabilities.

Token layout. A batch of prompts has different lengths. We pad prompts on the
LEFT and completions on the RIGHT:

    [pad pad p p p p][c c c pad]
    [pad p p p p p p][c c c c c]
                     ^ column P: every completion starts here

Left padding is what generation needs (each row's next token is always in the
last column). For log-probabilities it means every completion starts at the
same column P, so we can ask the model for the logits of the last C + 1
positions only (`logits_to_keep`) instead of the whole sequence. With a
131k-token vocabulary, full-sequence logits would be most of the memory.

Because of the left padding, position ids come from the attention mask, so
the first real token is position 0 in every row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from execreward.config import ModelSpec
from execreward.generate import Example
from execreward.prompts import Message, build_messages

# The attention and MLP projections of a Llama-style decoder block (SmolLM2 is one).
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class LoadedModel:
    model: Any  # a transformers PreTrainedModel, or a peft PeftModel wrapping one
    tokenizer: Any
    spec: ModelSpec
    device: torch.device
    pad_id: int
    eos_id: int


def load_model(spec: ModelSpec, device: torch.device | None = None) -> LoadedModel:
    """Load weights and tokenizer as `spec` says, in eval mode, on `device`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    tokenizer: Any = AutoTokenizer.from_pretrained(spec.name)
    model: Any = AutoModelForCausalLM.from_pretrained(spec.name, dtype=_DTYPES[spec.dtype])
    model.to(device)
    model.eval()
    eos_id = tokenizer.eos_token_id
    if not isinstance(eos_id, int):
        raise ValueError(f"{spec.name}: tokenizer has no single end-of-sequence token")
    pad_id = tokenizer.pad_token_id
    # A pad id outside the vocabulary (some test models use -1) cannot be embedded.
    if not isinstance(pad_id, int) or not 0 <= pad_id < model.get_input_embeddings().num_embeddings:
        pad_id = eos_id
    return LoadedModel(model, tokenizer, spec, device, pad_id, eos_id)


def add_lora(lm: LoadedModel, r: int, alpha: int, dropout: float = 0.0) -> None:
    """Freeze the base weights and attach LoRA adapters to every decoder projection."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(LORA_TARGETS)
    )
    lm.model = get_peft_model(lm.model, config)


def load_adapter(lm: LoadedModel, path: str | Path, trainable: bool = False) -> None:
    """Attach LoRA adapters saved by scripts/train_sft.py, in eval mode.

    With `trainable`, the adapter weights keep training (RL starts from the
    fine-tuned adapter); the base stays frozen either way.
    """
    from peft import PeftModel

    lm.model = PeftModel.from_pretrained(lm.model, str(path), is_trainable=trainable)
    lm.model.eval()


# ---------------------------------------------------------------------------
# Text <-> tokens


def encode_prompt(lm: LoadedModel, messages: Sequence[Message]) -> list[int]:
    """Token ids of the chat, ending where the assistant's reply should begin."""
    out = lm.tokenizer.apply_chat_template(
        list(messages), add_generation_prompt=True, tokenize=True
    )
    ids = out["input_ids"] if isinstance(out, Mapping) else out
    if ids and isinstance(ids[0], list):  # some tokenizers return a batch of one
        (ids,) = ids
    return [int(t) for t in ids]


def decode(lm: LoadedModel, ids: Sequence[int]) -> str:
    return str(lm.tokenizer.decode(list(ids), skip_special_tokens=True))


# ---------------------------------------------------------------------------
# Padding


def _left_pad(seqs: Sequence[Sequence[int]], pad_id: int) -> tuple[Tensor, Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            ids[i, width - len(s) :] = torch.tensor(s, dtype=torch.long)
            mask[i, width - len(s) :] = 1
    return ids, mask


def _right_pad(seqs: Sequence[Sequence[int]], pad_id: int) -> tuple[Tensor, Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
    return ids, mask


def _positions(mask: Tensor) -> Tensor:
    """Position ids that start at 0 on each row's first real token."""
    return (mask.cumsum(dim=-1) - 1).clamp(min=0)


# ---------------------------------------------------------------------------
# Generation


def _trim(row: Sequence[int], eos_id: int) -> list[int]:
    """Cut a generated row after its first end-of-sequence token (kept)."""
    out: list[int] = []
    for t in row:
        out.append(t)
        if t == eos_id:
            break
    return out


@torch.no_grad()
def generate(
    lm: LoadedModel,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    temperature: float | None = None,
    batch_size: int = 16,
    seed: int = 0,
) -> list[list[int]]:
    """Generate one completion per prompt; return its token ids.

    temperature=None means greedy decoding (always the most likely token);
    otherwise sample from softmax(logits / temperature) with no top-k or
    top-p truncation. A completion ends with the end-of-sequence token, unless
    it hit `max_new_tokens` first.
    """
    if temperature is not None and temperature <= 0:
        raise ValueError("temperature must be positive, or None for greedy decoding")
    # Greedy or plain sampling, seeded.
    torch.manual_seed(seed)
    sampling: dict[str, Any] = (
        {"do_sample": False}
        if temperature is None
        else {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    )
    # In batches: Hugging Face's generate runs the token-by-token loop; keep
    # only the new tokens, cut after the end token.
    completions: list[list[int]] = []
    for start in range(0, len(prompts), batch_size):
        ids, mask = _left_pad(prompts[start : start + batch_size], lm.pad_id)
        out = lm.model.generate(
            input_ids=ids.to(lm.device),
            attention_mask=mask.to(lm.device),
            max_new_tokens=max_new_tokens,
            pad_token_id=lm.pad_id,
            eos_token_id=lm.eos_id,
            **sampling,
        )
        new = out[:, ids.shape[1] :].tolist()
        completions += [_trim(row, lm.eos_id) for row in new]
    return completions


# ---------------------------------------------------------------------------
# Log-probabilities


def sequence_logprobs(
    lm: LoadedModel, prompts: Sequence[Sequence[int]], completions: Sequence[Sequence[int]]
) -> Tensor:
    """Sum of log p(completion token | everything before it), one value per row.

    This is log pi(completion | prompt), the quantity both the fine-tuning loss
    and the RL loss are built on. Gradients flow through it.
    """
    if len(prompts) != len(completions):
        raise ValueError("one completion per prompt")
    if any(not p for p in prompts) or any(not c for c in completions):
        raise ValueError("empty prompt or completion")
    # Join each prompt (padded on the left) with its completion (padded on the right).
    p_ids, p_mask = _left_pad(prompts, lm.pad_id)
    c_ids, c_mask = _right_pad(completions, lm.pad_id)
    ids = torch.cat([p_ids, c_ids], dim=1).to(lm.device)
    mask = torch.cat([p_mask, c_mask], dim=1).to(lm.device)
    width = c_ids.shape[1]

    # Keep the logits of the last width + 1 positions: column P - 1 predicts the
    # first completion token, ..., and the very last position predicts a token
    # after the sequence, which we drop.
    logits = lm.model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=_positions(mask),
        logits_to_keep=width + 1,
    ).logits[:, :-1]
    # Log-prob of each actual completion token, summed over the real (unpadded) ones.
    logp = torch.log_softmax(logits.float(), dim=-1)
    targets = ids[:, -width:]
    token_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logp * mask[:, -width:]).sum(dim=-1)


# ---------------------------------------------------------------------------
# Replies for a set of questions


def predict_replies(
    lm: LoadedModel, examples: Sequence[Example], max_new_tokens: int, batch_size: int
) -> list[dict[str, Any]]:
    """One greedy reply per example, as records for a predictions file.

    Prompts are sorted by length before batching, so each batch carries little
    padding; greedy output does not depend on the batch (tested), and the
    records come back in the order of `examples`.
    """
    prompts = [encode_prompt(lm, build_messages(e)) for e in examples]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    completions = generate(lm, [prompts[i] for i in order], max_new_tokens, None, batch_size)
    by_index = dict(zip(order, completions, strict=True))
    records = []
    for i, example in enumerate(examples):
        ids = by_index[i]
        records.append(
            {
                "id": example.id,
                "reply": decode(lm, ids),
                "prompt_tokens": len(prompts[i]),
                "reply_tokens": len(ids),
                "hit_limit": len(ids) == max_new_tokens and ids[-1] != lm.eos_id,
            }
        )
    return records
