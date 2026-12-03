"""Fine-tune the model with LoRA on examples with correct SQL; save the adapter.

python scripts/train_sft.py --config configs/sft_small.toml --out checkpoints/sft_small

Writes the LoRA adapter (peft format) into --out, with train_log.jsonl (one
record per step) and train_meta.json (where it came from, data, time). Score
the adapter with scripts/predict.py --adapter, then scripts/evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from execreward.config import load_model_specs, load_sft_config
from execreward.generate import sha256_file, write_jsonl
from execreward.modeling import load_model
from execreward.provenance import provenance
from execreward.sft import encode_pair, read_training_examples, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=Path("configs/models.toml"))
    parser.add_argument("--model", choices=("active", "default", "fallback"), default="active")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    spec = load_model_specs(args.models)[args.model]
    config = load_sft_config(args.config)
    examples = read_training_examples(args.data_dir, config.splits)[: config.examples]
    if len(examples) < config.examples:
        raise SystemExit(f"{config.examples} examples asked for, {len(examples)} available")

    lm = load_model(spec)
    pairs = [encode_pair(lm, e) for e in examples]
    print(f"{len(pairs)} examples, {sum(len(t) for _, t in pairs)} target tokens, on {lm.device}")

    def log(record: dict[str, float]) -> None:
        if record["step"] % 10 == 0:
            print(f"step {record['step']:4d}  loss {record['loss']:.3f}  lr {record['lr']:.2e}")

    start = time.perf_counter()
    history = train(lm, pairs, config, log)
    train_s = time.perf_counter() - start
    print(f"{len(history)} steps in {train_s:.0f} s; last loss {history[-1]['loss']:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    lm.model.save_pretrained(args.out)
    write_jsonl(args.out / "train_log.jsonl", history)
    files = [f"{s}.jsonl" for s in config.splits]
    if "train_answers" in config.splits:
        files.append("train_answers_sql.jsonl")
    meta = {
        "provenance": provenance([args.models, args.config]),
        "model": {"name": spec.name, "dtype": spec.dtype, "device": str(lm.device)},
        "data": {"files": {f: sha256_file(args.data_dir / f) for f in files},
                 "examples": len(pairs)},
        "trainable_parameters": sum(p.numel() for p in lm.model.parameters() if p.requires_grad),
        "steps": len(history),
        "seconds": train_s,
    }  # fmt: skip
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"wrote the adapter, train_log.jsonl and train_meta.json to {args.out}")


if __name__ == "__main__":
    main()
