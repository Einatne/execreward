"""RL with the execution reward: group-normalised advantage and the GRPO loss.

For each question the model samples a group of replies; each reply's reward is
1 if its query returns the right answer on sibling 0, else 0. The advantage of
reply i is its reward minus the group's mean, over the group's standard
deviation: the group mean is the baseline, in place of a learned value
function. A group whose rewards are all equal gets advantage 0 everywhere, so
it adds nothing to the gradient.

The loss, over all replies o_i of one step:

    L = - sum_i A_i * log pi(o_i | prompt_i) / sum_i |o_i|

It is the SFT loss (sft.sft_loss) on the model's own samples, each weighted by
its advantage: with every A_i = 1 the two are equal. Dividing by all tokens of
the step, not by each reply's own length, avoids a length bias: per-reply
averaging would penalise a long wrong reply less per token than a short one.

There is no PPO ratio or clipping: we make one update per batch of rollouts, so
at the point where the gradient is taken pi / pi_old = 1, the clip never acts,
and the gradient of ratio * A is A * grad log pi. There is no KL penalty, as
in TRL's default (beta = 0), so no reference model is needed.

The loop (`train`) saves a checkpoint into its output directory at every
validation: the adapter, the optimizer, scheduler and scaler states, and the
logs. Question order and sampling seeds depend only on the step number, so a
run resumed from a checkpoint repeats exactly what the uninterrupted run would
have done.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from execreward.config import GrpoConfig, RunnerLimits
from execreward.evaluate import Category, score_reply, summarise_scores
from execreward.generate import Example, read_jsonl, write_jsonl
from execreward.modeling import (
    LoadedModel,
    decode,
    encode_prompt,
    generate,
    predict_replies,
    sequence_logprobs,
)
from execreward.prompts import build_messages
from execreward.sft import lr_factor

# Replies whose SQL cannot run at all: the invalid-SQL rate.
INVALID = (Category.NO_SQL, Category.SQL_ERROR, Category.FORBIDDEN)

# Added to the group's standard deviation, so a group with equal rewards gives
# 0 / STD_EPS = 0 instead of 0 / 0.
STD_EPS = 1e-4


def group_advantages(rewards: Tensor, group_size: int) -> Tensor:
    """(reward - group mean) / (group std + STD_EPS), for consecutive groups of `group_size`.

    The standard deviation is the sample one (divides by group_size - 1).
    """
    groups = rewards.float().view(-1, group_size)
    mean = groups.mean(dim=1, keepdim=True)
    std = groups.std(dim=1, keepdim=True)
    return ((groups - mean) / (std + STD_EPS)).view(-1)


def grpo_loss(
    lm: LoadedModel,
    prompts: Sequence[list[int]],
    completions: Sequence[list[int]],
    advantages: Tensor,
    tokens: int,
) -> Tensor:
    """-sum(A_i * log pi(o_i)) / tokens, for one micro-batch.

    `tokens` is the number of completion tokens in the whole step, so the
    micro-batch losses of a step add up to the loss of the full step.
    """
    logp = sequence_logprobs(lm, prompts, completions)
    return -(advantages.to(logp.device) * logp).sum() / tokens


def _validate(
    lm: LoadedModel,
    examples: Sequence[Example],
    step: int,
    limits: RunnerLimits | None,
    max_new_tokens: int,
    batch_size: int,
) -> dict[str, Any]:
    """Greedy replies on the held-out questions, scored as on the test set (no intervals)."""
    start = time.perf_counter()
    records = predict_replies(lm, examples, max_new_tokens, batch_size)
    scores = [score_reply(e, r["reply"], limits) for e, r in zip(examples, records, strict=True)]
    summary = summarise_scores(scores, None)
    return {"step": step, "seconds": time.perf_counter() - start, **summary}


def train(
    lm: LoadedModel,
    train_examples: Sequence[Example],
    val_examples: Sequence[Example],
    config: GrpoConfig,
    out: Path,
    resume: bool = False,
    stop_after: int | None = None,
    limits: RunnerLimits | None = None,
    eval_tokens: int = 256,
    eval_batch: int = 16,
    log: Callable[[dict[str, Any]], None] = lambda _: None,
) -> None:
    """Train `lm`'s trainable LoRA adapter with GRPO, checkpointing into `out`.

    With `resume`, carry on from the checkpoint in `out` (the caller loads its
    adapter). `stop_after` ends the run early, after that many steps in all.
    Validation runs at step 0 and every `validate_every` steps; replies there
    are greedy, with `eval_tokens` and `eval_batch` as on the test set.
    """
    if config.steps * config.questions > len(train_examples):
        raise ValueError(f"{config.steps} steps need {config.steps * config.questions} questions")
    # Setup: a seeded question order, optimizer, learning-rate schedule, float16 scaler.
    order = list(range(len(train_examples)))
    random.Random(config.seed).shuffle(order)

    params = [p for p in lm.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr)
    warmup = int(config.warmup_fraction * config.steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, config.steps, warmup)
    )
    scaler = torch.amp.GradScaler(lm.device.type, enabled=lm.spec.dtype == "float16")

    # Start fresh, or resume from the checkpoint in `out`.
    state_path = out / "state.pt"
    if resume:
        state = torch.load(state_path)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
        steps_log, val_log = read_jsonl(out / "train_log.jsonl"), read_jsonl(out / "val_log.jsonl")
    elif state_path.exists():
        raise FileExistsError(f"{out} holds a checkpoint: resume it or use another directory")
    else:
        start, steps_log, val_log = 0, [], []

    def checkpoint(step: int) -> None:
        out.mkdir(parents=True, exist_ok=True)
        lm.model.save_pretrained(out)
        write_jsonl(out / "train_log.jsonl", steps_log)
        write_jsonl(out / "val_log.jsonl", val_log)
        state = {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
        }
        torch.save(state, state_path)

    # Training loop: validate before the first step, then step; every
    # `validate_every` steps, validate again and save a checkpoint.
    end = config.steps if stop_after is None else min(stop_after, config.steps)
    if start == 0:
        lm.model.eval()
        val_log.append(_validate(lm, val_examples, 0, limits, eval_tokens, eval_batch))
        log(val_log[-1])
    for step in range(start, end):
        steps_log.append(_step(lm, train_examples, order, step, config, optimizer, scaler, limits))
        scheduler.step()
        log(steps_log[-1])
        done = step + 1
        if done % config.validate_every == 0:
            lm.model.eval()
            val_log.append(_validate(lm, val_examples, done, limits, eval_tokens, eval_batch))
            log(val_log[-1])
        if done % config.validate_every == 0 or done == end:
            checkpoint(done)
    lm.model.eval()


def _step(
    lm: LoadedModel,
    examples: Sequence[Example],
    order: Sequence[int],
    step: int,
    config: GrpoConfig,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    limits: RunnerLimits | None,
) -> dict[str, Any]:
    """One RL step: rollouts, rewards, advantages, one update. Returns its log record."""
    # 1. Prompts: this step's questions, each repeated `samples` times.
    batch = [examples[i] for i in order[step * config.questions : (step + 1) * config.questions]]
    group = [encode_prompt(lm, build_messages(e)) for e in batch]
    prompts = [p for p in group for _ in range(config.samples)]
    owners = [e for e in batch for _ in range(config.samples)]

    # 2. Rollout: the model samples one reply per prompt.
    t0 = time.perf_counter()
    lm.model.eval()
    completions = generate(
        lm, prompts, config.max_new_tokens, config.temperature, len(prompts), config.seed + step
    )
    hit_limit = sum(len(c) == config.max_new_tokens and c[-1] != lm.eos_id for c in completions)
    # An empty completion has no tokens to score; give it the end token.
    completions = [c or [lm.eos_id] for c in completions]

    # 3. Reward: run each reply's SQL; 1 if right on sibling 0. Then advantages per group.
    t1 = time.perf_counter()
    replies = [decode(lm, c) for c in completions]
    scores = [score_reply(e, r, limits) for e, r in zip(owners, replies, strict=True)]
    rewards = torch.tensor([float(s.lenient) for s in scores])
    advantages = group_advantages(rewards, config.samples)

    # 4. Update: advantage-weighted loss in micro-batches, then one optimizer step.
    t2 = time.perf_counter()
    lm.model.train()
    optimizer.zero_grad(set_to_none=True)
    tokens = sum(len(c) for c in completions)
    loss = 0.0
    for i in range(0, len(prompts), config.micro_batch):
        part = slice(i, i + config.micro_batch)
        micro = grpo_loss(lm, prompts[part], completions[part], advantages[part], tokens)
        scaler.scale(micro).backward()  # type: ignore[no-untyped-call]
        loss += float(micro.detach())
    scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
    params = [p for g in optimizer.param_groups for p in g["params"]]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
    lr = optimizer.param_groups[0]["lr"]
    scaler.step(optimizer)  # skipped if the gradients overflowed
    scaler.update()
    t3 = time.perf_counter()

    # Log record for this step.
    groups = rewards.view(-1, config.samples)
    n = len(scores)
    return {
        "step": step,
        "lr": lr,
        "loss": loss,
        "grad_norm": float(grad_norm),
        "reward": float(rewards.mean()),
        "all_equal_groups": float((groups == groups[:, :1]).all(dim=1).float().mean()),
        "invalid_sql": sum(s.category in INVALID for s in scores) / n,
        "lucky_match": sum(s.category is Category.LUCKY_MATCH for s in scores) / n,
        "reply_tokens": statistics.mean(len(c) for c in completions),
        "hit_limit": hit_limit,
        "seconds": {"rollout": t1 - t0, "reward": t2 - t1, "update": t3 - t2},
    }
