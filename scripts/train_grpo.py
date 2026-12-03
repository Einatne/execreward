"""Train the fine-tuned model further with RL (GRPO) on the answers-only questions.

python scripts/train_grpo.py --init checkpoints/sft_small --out checkpoints/grpo
python scripts/train_grpo.py --out checkpoints/grpo --resume   # after a disconnect

Starts from the LoRA adapter in --init and keeps training it. Writes into --out,
at every validation: the adapter (peft format, so predict.py --adapter reads it),
state.pt (to resume), train_log.jsonl (one record per step), val_log.jsonl
(greedy scores on the held-out questions) and train_meta.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from execreward.config import (
    load_eval_config,
    load_grpo_config,
    load_model_specs,
    load_runner_limits,
)
from execreward.generate import read_examples, sha256_file
from execreward.grpo import train
from execreward.modeling import load_adapter, load_model
from execreward.provenance import provenance


def show(record: dict[str, Any]) -> None:
    if "overall" in record:  # a validation record
        o = record["overall"]
        print(
            f"validation at step {record['step']}: strict {o['strict']['mean']:.1%}"
            f"  lenient {o['lenient']['mean']:.1%}  ({record['seconds']:.0f} s)"
        )
    elif record["step"] % 10 == 0:
        s = sum(record["seconds"].values())
        print(
            f"step {record['step']:4d}  reward {record['reward']:.2f}"
            f"  all-equal groups {record['all_equal_groups']:.2f}"
            f"  invalid {record['invalid_sql']:.2f}  loss {record['loss']:+.4f}  {s:.1f} s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=Path("configs/models.toml"))
    parser.add_argument("--model", choices=("active", "default", "fallback"), default="active")
    parser.add_argument("--config", type=Path, default=Path("configs/grpo.toml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval.toml"))
    parser.add_argument("--runner", type=Path, default=Path("configs/runner.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--init", type=Path, help="LoRA adapter from train_sft.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="carry on from the checkpoint in --out"
    )
    parser.add_argument("--stop-after", type=int, default=None, help="stop after N steps (timing)")
    args = parser.parse_args()
    if args.resume == (args.init is not None):
        raise SystemExit("give --init for a new run, or --resume, not both")

    spec = load_model_specs(args.models)[args.model]
    config = load_grpo_config(args.config)
    eval_config = load_eval_config(args.eval_config)
    limits = load_runner_limits(args.runner)
    data = args.data_dir / "train_answers.jsonl"
    examples = read_examples(data)
    val, rest = examples[: config.validation_questions], examples[config.validation_questions :]

    lm = load_model(spec)
    load_adapter(lm, args.out if args.resume else args.init, trainable=True)
    print(f"{len(rest)} training and {len(val)} validation questions, on {lm.device}")

    start = time.perf_counter()
    train(lm, rest, val, config, args.out, args.resume, args.stop_after, limits,
          eval_config.max_new_tokens, eval_config.batch_size, show)  # fmt: skip
    seconds = time.perf_counter() - start

    meta_path = args.out / "train_meta.json"
    if args.resume:
        meta = json.loads(meta_path.read_text())
    else:
        meta = {
            "model": {"name": spec.name, "dtype": spec.dtype, "init": str(args.init)},
            "data": {"file": str(data), "sha256": sha256_file(data),
                     "training": len(rest), "validation": len(val)},
            "trainable_parameters": sum(
                p.numel() for p in lm.model.parameters() if p.requires_grad
            ),
            "sessions": [],
        }  # fmt: skip
    # One entry per session: the first run, then one per resume.
    meta["sessions"].append(
        {
            "provenance": provenance([args.models, args.config, args.eval_config, args.runner]),
            "device": str(lm.device),
            "stop_after": args.stop_after,
            "seconds": seconds,
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"done in {seconds:.0f} s; wrote the checkpoint and logs to {args.out}")


if __name__ == "__main__":
    main()
