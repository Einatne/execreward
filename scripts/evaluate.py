"""Score a predictions file against a data split, into results/.

python scripts/evaluate.py --predictions predictions.jsonl --out results/baseline.json

Writes the summary (lenient and strict scores with bootstrap intervals, error
categories, per question type) to --out, and one score per question to
--scores (default: next to --out, ending in _scores.jsonl).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from execreward.config import load_eval_config, load_runner_limits
from execreward.evaluate import Bootstrap, read_predictions, score_predictions, summarise_scores
from execreward.generate import read_examples, sha256_file, write_jsonl
from execreward.provenance import provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval.toml"))
    parser.add_argument("--runner", type=Path, default=Path("configs/runner.toml"))
    parser.add_argument("--limit", type=int, default=None, help="first N questions only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=None)
    args = parser.parse_args()
    scores_path = args.scores or args.out.with_name(args.out.stem + "_scores.jsonl")

    config = load_eval_config(args.config)
    limits = load_runner_limits(args.runner)
    examples = read_examples(args.data)[: args.limit]
    scores = score_predictions(examples, read_predictions(args.predictions), limits)
    summary = summarise_scores(scores, Bootstrap(config.seed, config.resamples, config.level))

    record = {
        "provenance": provenance([args.config, args.runner]),
        "data": {
            "file": str(args.data),
            "sha256": sha256_file(args.data),
            "questions": len(examples),
        },
        "predictions": {"file": str(args.predictions), "sha256": sha256_file(args.predictions)},
        **summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    write_jsonl(scores_path, [s.to_json() for s in scores])

    overall = summary["overall"]
    for name in ("strict", "lenient", "lucky_match"):
        rate = overall[name]
        low, high = rate["ci"]
        print(f"{name:12s} {rate['mean']:6.1%}  [{low:.1%}, {high:.1%}]")
    print("categories  ", overall["categories"])
    print(f"wrote {args.out} and {scores_path}")


if __name__ == "__main__":
    main()
