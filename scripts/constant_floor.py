"""Score constant queries (SELECT 1, ...) on the test and answers-only splits, into results/.

python scripts/constant_floor.py

A constant query ignores the table and the question. Its lenient score on the
answers-only split is how much RL reward a policy could collect without
learning anything (reward hacking); its strict score shows how much of that the
sibling databases catch. Test-set rates get bootstrap intervals; training-split
rates are exact shares of that data, so they get none.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from execreward.config import load_eval_config, load_runner_limits
from execreward.evaluate import Bootstrap, floor_scores, summarise_scores
from execreward.generate import read_examples, sha256_file
from execreward.provenance import provenance

SPLITS = {"test": True, "train_answers": False}  # split -> with bootstrap intervals?


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval.toml"))
    parser.add_argument("--runner", type=Path, default=Path("configs/runner.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/constant_floor.json"))
    args = parser.parse_args()

    config = load_eval_config(args.config)
    limits = load_runner_limits(args.runner)
    bootstrap = Bootstrap(config.seed, config.resamples, config.level)

    record: dict[str, Any] = {"provenance": provenance([args.config, args.runner]), "data": {}}
    for split, with_ci in SPLITS.items():
        path = args.data_dir / f"{split}.jsonl"
        record["data"][split] = {"file": str(path), "sha256": sha256_file(path)}
        examples = read_examples(path)
        record[split] = {}
        for query in config.floor_queries:
            scores = floor_scores(examples, query, limits)
            summary = summarise_scores(scores, bootstrap if with_ci else None)
            record[split][query] = summary
            overall, count = summary["overall"], summary["by_qtype"]["count"]
            print(
                f"{split:13s} {query:9s}  lenient {overall['lenient']['mean']:5.1%}"
                f"  strict {overall['strict']['mean']:5.1%}"
                f"  | count questions: lenient {count['lenient']['mean']:5.1%}"
                f"  strict {count['strict']['mean']:5.1%}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
