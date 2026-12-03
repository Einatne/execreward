"""The timing test: how long one RL step and the test-set evaluation take.

What one RL step costs (measured on the shape configs/grpo.toml uses):

1. Rollouts: sample `samples` replies for each of `questions` prompts (32
   sequences), with LoRA attached, at the RL temperature.
2. Rewards: pull the SQL out of each reply and run it on sibling 0.
3. Update: one forward and backward pass over the 32 sequences, in
   micro-batches, then one AdamW step on the LoRA weights.

The update here uses weight 1 for every sample (loss = -mean log pi), not the
GRPO advantage (grpo.py). The cost is the same: the advantage
only rescales each sequence's term.

Each step is timed with the GPU synchronised, after `warmup` untimed steps;
the median of `repeats` steps is used. The full RL run is then projected as
steps x step time, plus the periodic greedy validation, plus nothing else
(checkpoint saves and logging are small next to generation).
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from typing import Any

import torch

from execreward.config import RunnerLimits, TimingConfig
from execreward.evaluate import Category, score_reply
from execreward.generate import Example
from execreward.modeling import (
    LoadedModel,
    add_lora,
    decode,
    encode_prompt,
    generate,
    predict_replies,
    sequence_logprobs,
)
from execreward.prompts import build_messages


def _sync(lm: LoadedModel) -> None:
    if lm.device.type == "cuda":
        torch.cuda.synchronize(lm.device)


class _Clock:
    """Wall-clock seconds between start() and stop(), with the GPU synchronised."""

    def __init__(self, lm: LoadedModel) -> None:
        self.lm = lm
        self.started = 0.0

    def start(self) -> None:
        _sync(self.lm)
        self.started = time.perf_counter()

    def stop(self) -> float:
        _sync(self.lm)
        return time.perf_counter() - self.started


def _peak_gb(lm: LoadedModel) -> float | None:
    if lm.device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(lm.device) / 1e9


def time_greedy_eval(
    lm: LoadedModel, examples: Sequence[Example], max_new_tokens: int, batch_size: int
) -> dict[str, Any]:
    """Seconds per test question for greedy replies, on `examples`."""
    clock = _Clock(lm)
    clock.start()
    records = predict_replies(lm, examples, max_new_tokens, batch_size)
    seconds = clock.stop()
    return {
        "questions": len(examples),
        "seconds": seconds,
        "seconds_per_question": seconds / len(examples),
        "hit_limit": sum(r["hit_limit"] for r in records),
    }


def _update(
    lm: LoadedModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    prompts: Sequence[list[int]],
    completions: Sequence[list[int]],
    micro_batch: int,
) -> float:
    """One optimizer step over all sequences; returns the loss."""
    lm.model.train()  # gradient checkpointing is active only in train mode
    optimizer.zero_grad(set_to_none=True)
    n = len(prompts)
    total = 0.0
    for start in range(0, n, micro_batch):
        p = prompts[start : start + micro_batch]
        c = completions[start : start + micro_batch]
        loss = -sequence_logprobs(lm, p, c).sum() / n
        scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
        total += float(loss.detach())
    scaler.step(optimizer)
    scaler.update()
    lm.model.eval()
    return total


def time_rl_steps(
    lm: LoadedModel,
    examples: Sequence[Example],
    config: TimingConfig,
    limits: RunnerLimits | None = None,
) -> dict[str, Any]:
    """Attach LoRA, then time `warmup + repeats` RL-shaped steps on `examples`."""
    needed = config.questions * (config.warmup + config.repeats)
    if len(examples) < needed:
        raise ValueError(f"need {needed} examples, got {len(examples)}")
    add_lora(lm, config.lora_r, config.lora_alpha)
    # Recompute each layer's activations during the backward pass instead of
    # storing them: less memory, at the cost of about one extra forward pass.
    lm.model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False}
    )
    params = [p for p in lm.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5)
    # Loss scaling guards float16 gradients against underflow; a no-op otherwise.
    scaler = torch.amp.GradScaler(lm.device.type, enabled=lm.spec.dtype == "float16")
    if lm.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(lm.device)

    clock = _Clock(lm)
    steps: list[dict[str, Any]] = []
    for step in range(config.warmup + config.repeats):
        batch = examples[step * config.questions : (step + 1) * config.questions]
        group = [encode_prompt(lm, build_messages(e)) for e in batch]
        prompts = [p for p in group for _ in range(config.samples)]
        owners = [e for e in batch for _ in range(config.samples)]

        clock.start()
        completions = generate(
            lm,
            prompts,
            config.max_new_tokens,
            config.temperature,
            batch_size=len(prompts),
            seed=config.seed + step,
        )
        t_roll = clock.stop()
        # An empty completion has no tokens to score; give it the end token.
        completions = [c or [lm.eos_id] for c in completions]
        replies = [decode(lm, c) for c in completions]
        # Reward = lenient match on sibling 0, as in RL. score_reply runs the
        # other siblings only after a match on sibling 0, so this is a slight
        # overestimate of the reward's cost.
        clock.start()
        scores = [score_reply(e, r, limits) for e, r in zip(owners, replies, strict=True)]
        t_reward = clock.stop()
        clock.start()
        _update(lm, optimizer, scaler, prompts, completions, config.micro_batch)
        t_update = clock.stop()
        steps.append(
            {
                "warmup": step < config.warmup,
                "rollout_s": t_roll,
                "reward_s": t_reward,
                "update_s": t_update,
                "reply_tokens_mean": statistics.mean(len(c) for c in completions),
                "hit_limit": sum(
                    len(c) == config.max_new_tokens and c[-1] != lm.eos_id for c in completions
                ),
                "valid_sql": sum(
                    s.category not in (Category.NO_SQL, Category.SQL_ERROR, Category.FORBIDDEN)
                    for s in scores
                ),
                "lenient": sum(s.lenient for s in scores),
                "sequences": len(completions),
            }
        )

    timed = [s for s in steps if not s["warmup"]]

    def median(key: str) -> float:
        return float(statistics.median(s[key] for s in timed))

    return {
        "steps": steps,
        "median": {k: median(k) for k in ("rollout_s", "reward_s", "update_s")},
        "step_s": median("rollout_s") + median("reward_s") + median("update_s"),
        "peak_memory_gb": _peak_gb(lm),
    }


def project(config: TimingConfig, step_s: float, greedy_s_per_question: float) -> dict[str, Any]:
    """Project the full RL run and the test-set evaluation from the measured times."""
    validations = config.rl_steps // config.validate_every
    rl_h = config.rl_steps * step_s / 3600
    validation_h = validations * config.validation_questions * greedy_s_per_question / 3600
    test_h = config.test_questions * greedy_s_per_question / 3600
    total = rl_h + validation_h
    return {
        "rl_steps_hours": rl_h,
        "validation_hours": validation_h,
        "rl_run_hours": total,
        "test_eval_hours": test_h,
        "budget_hours": config.budget_hours,
        "within_budget": total <= config.budget_hours,
    }
