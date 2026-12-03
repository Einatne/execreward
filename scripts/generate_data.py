"""Generate the dataset from configs/data.toml into data/, and its summary into results/.

python scripts/generate_data.py
python scripts/generate_data.py --config configs/data.toml --out data
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from execreward.config import load_data_config, load_runner_limits
from execreward.generate import format_summary, write_dataset
from execreward.provenance import provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/data.toml"))
    parser.add_argument("--runner", type=Path, default=Path("configs/runner.toml"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--summary", type=Path, default=Path("results/data_summary.json"))
    args = parser.parse_args()

    config = load_data_config(args.config)
    limits = load_runner_limits(args.runner)
    start = time.perf_counter()
    summary = write_dataset(config, args.out, limits, config_path=args.config)
    seconds = time.perf_counter() - start

    record = {"provenance": provenance([args.config, args.runner]), "seed": config.seed, **summary}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    print(format_summary(summary))
    print(f"wrote {args.out}/ and {args.summary} in {seconds:.1f} s")


if __name__ == "__main__":
    main()
