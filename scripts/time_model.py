"""Time one RL step and the greedy test-set evaluation for a model; project the RL run.

python scripts/time_model.py --model default --out results/timing_default.json

Run once per model on the T4. The decision rule is in configs/timing.toml.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from execreward.config import (
    load_eval_config,
    load_model_specs,
    load_runner_limits,
    load_timing_config,
)
from execreward.generate import read_examples, sha256_file
from execreward.modeling import load_model
from execreward.provenance import provenance
from execreward.timing import project, time_greedy_eval, time_rl_steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=Path("configs/models.toml"))
    parser.add_argument("--model", choices=("active", "default", "fallback"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/timing.toml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval.toml"))
    parser.add_argument("--runner", type=Path, default=Path("configs/runner.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    spec = load_model_specs(args.models)[args.model]
    config = load_timing_config(args.config)
    generation = load_eval_config(args.eval_config)  # greedy settings, as in predict.py
    limits = load_runner_limits(args.runner)
    test = read_examples(args.data_dir / "test.jsonl")
    train = read_examples(args.data_dir / "train_answers.jsonl")

    start = time.perf_counter()
    lm = load_model(spec)
    load_s = time.perf_counter() - start
    import torch  # after loading, so the device is known

    device_name = torch.cuda.get_device_name(lm.device) if lm.device.type == "cuda" else "cpu"
    print(f"loaded {spec.name} on {device_name} in {load_s:.0f} s")

    # Greedy evaluation first, on the base model (before LoRA is attached).
    greedy = time_greedy_eval(
        lm, test[: config.eval_questions], generation.max_new_tokens, generation.batch_size
    )
    print(f"greedy: {greedy['seconds_per_question']:.2f} s per question")
    rl = time_rl_steps(lm, train, config, limits)
    print(f"RL step: {rl['step_s']:.1f} s  {rl['median']}  peak {rl['peak_memory_gb']} GB")
    projection = project(config, rl["step_s"], greedy["seconds_per_question"])
    hours, ok = projection["rl_run_hours"], projection["within_budget"]
    print(f"projected RL run: {hours:.2f} h (budget {config.budget_hours} h), within: {ok}")

    configs = [args.models, args.config, args.eval_config, args.runner]
    record = {
        "provenance": provenance(configs),
        "model": {"name": spec.name, "dtype": spec.dtype,
                  "device": device_name},
        "data": {"train_answers_sha256": sha256_file(args.data_dir / "train_answers.jsonl"),
                 "test_sha256": sha256_file(args.data_dir / "test.jsonl")},
        "load_s": load_s,
        "greedy_eval": greedy,
        "rl_step": rl,
        "projection": projection,
    }  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
