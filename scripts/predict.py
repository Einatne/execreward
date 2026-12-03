"""Generate one greedy reply per question with a model, into a predictions file.

python scripts/predict.py --model active --out predictions.jsonl
python scripts/predict.py --adapter checkpoints/sft_small --out predictions.jsonl

Writes the replies (JSON Lines: id, reply, token counts) to --out and a record
of how they were made (model, settings, versions, time) next to it, ending in
_meta.json. Score the file with scripts/evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from execreward.config import load_eval_config, load_model_specs
from execreward.generate import read_examples, sha256_file, write_jsonl
from execreward.modeling import load_adapter, load_model, predict_replies
from execreward.provenance import provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", type=Path, default=Path("configs/models.toml"))
    parser.add_argument("--model", choices=("active", "default", "fallback"), default="active")
    parser.add_argument("--adapter", type=Path, default=None, help="LoRA adapter from train_sft.py")
    parser.add_argument("--config", type=Path, default=Path("configs/eval.toml"))
    parser.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--limit", type=int, default=None, help="first N questions (smoke test)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    spec = load_model_specs(args.models)[args.model]
    config = load_eval_config(args.config)
    examples = read_examples(args.data)[: args.limit]

    start = time.perf_counter()
    lm = load_model(spec)
    if args.adapter is not None:
        load_adapter(lm, args.adapter)
    load_s = time.perf_counter() - start
    records = predict_replies(lm, examples, config.max_new_tokens, config.batch_size)
    generate_s = time.perf_counter() - start - load_s

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out, records)
    meta = {
        "provenance": provenance([args.models, args.config]),
        "model": {"name": spec.name, "dtype": spec.dtype,
                  "adapter": None if args.adapter is None else str(args.adapter),
                  "device": str(lm.device)},
        "data": {"file": str(args.data), "sha256": sha256_file(args.data),
                 "questions": len(examples)},
        "generation": {"decoding": "greedy", "max_new_tokens": config.max_new_tokens,
                       "batch_size": config.batch_size},
        "seconds": {"load": load_s, "generate": generate_s},
        "hit_limit": sum(r["hit_limit"] for r in records),
    }  # fmt: skip
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{len(records)} replies in {generate_s:.0f} s ({meta['hit_limit']} hit the token limit)")
    print(f"wrote {args.out} and {meta_path}")


if __name__ == "__main__":
    main()
