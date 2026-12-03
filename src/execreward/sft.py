"""Supervised fine-tuning: teach the model to answer with the gold SQL.

Each training sequence is the prompt (the same one evaluation uses) followed
by the target reply

    ```sql
    <gold SQL>;
    ```<end-of-sequence>

The loss is next-token cross-entropy on the target tokens only, with the model
fed the true previous tokens (teacher forcing). `sequence_logprobs` already
sums log p over the completion tokens and ignores the prompt and the padding,
so the masked loss is -(sum of those sums) / (number of target tokens). The
RL loss is the same quantity, weighted per sequence by the advantage.

Only LoRA adapters train. The frozen base stays in the dtype of models.toml
(float16 on the T4); peft keeps the adapters in float32, and a GradScaler
protects the float16 activations' gradients from underflow.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from execreward.config import SftConfig
from execreward.generate import Example, read_examples, read_jsonl
from execreward.modeling import LoadedModel, add_lora, encode_prompt, sequence_logprobs
from execreward.prompts import build_messages

Pair = tuple[list[int], list[int]]  # (prompt ids, target ids)


def read_training_examples(data_dir: Path, splits: Sequence[str]) -> list[Example]:
    """Examples of `splits`, each with its gold SQL.

    train_answers.jsonl has no SQL (RL must not see it); here it is joined back
    from train_answers_sql.jsonl, which only the full fine-tuning reads.
    """
    examples: list[Example] = []
    for split in splits:
        part = read_examples(data_dir / f"{split}.jsonl")
        if split == "train_answers":
            sql = {r["id"]: r["sql"] for r in read_jsonl(data_dir / "train_answers_sql.jsonl")}
            part = [replace(e, sql=sql[e.id]) for e in part]
        examples += part
    return examples


def target_text(sql: str) -> str:
    """The reply the model is trained to write: the query in a ```sql block."""
    return f"```sql\n{sql};\n```"


def encode_pair(lm: LoadedModel, example: Example) -> Pair:
    if example.sql is None:
        raise ValueError(f"{example.id}: no gold SQL")
    prompt = encode_prompt(lm, build_messages(example))
    target = lm.tokenizer.encode(target_text(example.sql), add_special_tokens=False)
    return prompt, [int(t) for t in target] + [lm.eos_id]


def sft_loss(lm: LoadedModel, prompts: Sequence[list[int]], targets: Sequence[list[int]]) -> Tensor:
    """Mean negative log-likelihood per target token, over the whole batch."""
    tokens = sum(len(t) for t in targets)
    return -sequence_logprobs(lm, prompts, targets).sum() / tokens


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Learning-rate multiplier: rises linearly to 1 over `warmup` steps, then falls
    linearly to 0 at `total`. `step` counts from 0."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / (total - warmup))


def train(
    lm: LoadedModel,
    pairs: Sequence[Pair],
    config: SftConfig,
    log: Callable[[dict[str, Any]], None] = lambda _: None,
) -> list[dict[str, Any]]:
    """Attach LoRA to `lm` and fine-tune it on `pairs`. Returns one record per step."""
    # Setup: LoRA adapters, optimizer, warm-up then linear decay, float16 scaler.
    torch.manual_seed(config.seed)  # LoRA's A matrices start random
    add_lora(lm, config.lora_r, config.lora_alpha)
    params = [p for p in lm.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr)
    steps_per_epoch = -(-len(pairs) // config.batch_size)  # ceiling division
    total = config.epochs * steps_per_epoch
    warmup = int(config.warmup_fraction * total)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total, warmup)
    )
    scaler = torch.amp.GradScaler(lm.device.type, enabled=lm.spec.dtype == "float16")

    lm.model.train()
    history: list[dict[str, Any]] = []
    for epoch in range(config.epochs):
        # Shuffle the examples, in a seeded order per epoch.
        order = list(range(len(pairs)))
        random.Random(f"{config.seed}:{epoch}").shuffle(order)
        for start in range(0, len(order), config.batch_size):
            # Loss on the SQL tokens of one batch (the prompt is not scored).
            batch = [pairs[i] for i in order[start : start + config.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss = sft_loss(lm, [p for p, _ in batch], [t for _, t in batch])
            # Backward, clip, one optimizer step, then log.
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
            grad_norm = torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
            record = {
                "step": len(history),
                "epoch": epoch,
                "lr": scheduler.get_last_lr()[0],
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm),
            }
            scaler.step(optimizer)  # skipped if the gradients overflowed
            scaler.update()
            scheduler.step()
            history.append(record)
            log(record)
    lm.model.eval()
    return history
