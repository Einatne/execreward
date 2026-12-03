"""Write results/report/: the tables (report.md) and plots behind the README.

Reads only files in results/. Needs the 'analysis' extras (matplotlib).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from execreward import report  # noqa: E402
from execreward.generate import read_jsonl  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "report"

# The four versions compared, and their test-set files (without extension).
VERSIONS = {
    "Untrained": "baseline/smollm2_135m",
    "Fine-tuned, 10 examples": "sft/sft_small",
    "+ RL": "rl/grpo",
    "Fine-tuned, all ~3,300": "sft/sft_full",
}
SWEEP = {10: "sft_small", 25: "sft_n25", 50: "sft_n50", 100: "sft_n100", 300: "sft_n300"}
BLOCK = 25  # training steps per row of the RL training table

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference palette, slots 1-4
GRID = "#e5e5e5"
TEXT = "#666666"


def _json(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def _style(ax: Any) -> None:
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT)


def plot_training(
    blocks: list[dict[str, float]], val_log: list[dict[str, Any]], path: Path
) -> None:
    """One small panel per measure, on the same 0-100% scale."""
    titles = {
        "reward": "Mean reward (lenient)",
        "all_equal_groups": "Groups with all-equal rewards",
        "invalid_sql": "Invalid SQL",
        "lucky_match": "Lucky matches",
    }
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2), sharey=True)
    mid = [(b["first_step"] + b["last_step"]) / 2 for b in blocks]
    for ax, (field, title) in zip(axes, titles.items(), strict=False):
        ax.plot(mid, [b[field] for b in blocks], color=COLORS[0], linewidth=2, marker="o", ms=4)
        ax.set_title(f"{title}, per {BLOCK} steps", fontsize=10)
    ax = axes[-1]
    ax.plot(
        [r["step"] for r in val_log],
        [r["overall"]["strict"]["mean"] for r in val_log],
        color=COLORS[0],
        linewidth=2,
        marker="o",
        ms=4,
    )
    ax.set_title("Validation strict (100 questions)", fontsize=10)
    for ax in axes:
        _style(ax)
        ax.set_xlabel("RL step", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_type(summaries: dict[str, Any], path: Path) -> None:
    """Strict test accuracy by question type, one bar per version."""
    by_version = {name: report.strict_by_type(s) for name, s in summaries.items()}
    qtypes = list(next(iter(by_version.values())))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (name, values) in enumerate(by_version.items()):
        xs = [q + (i - 1.5) * width for q in range(len(qtypes))]
        ax.bar(xs, [values[q] for q in qtypes], width * 0.9, color=COLORS[i], label=name)
    ax.set_xticks(range(len(qtypes)), qtypes)
    ax.set_title("Strict test accuracy by question type", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    summaries = {name: _json(f"{stem}.json") for name, stem in VERSIONS.items()}
    scores = {name: read_jsonl(RESULTS / f"{stem}_scores.jsonl") for name, stem in VERSIONS.items()}
    train_log = read_jsonl(RESULTS / "rl/grpo_train_log.jsonl")
    val_log = read_jsonl(RESULTS / "rl/grpo_val_log.jsonl")
    blocks = report.train_blocks(train_log, BLOCK)
    sweep = [
        (n, _json(f"sft/{stem}_val.json"), _json(f"sft/{stem}.json")) for n, stem in SWEEP.items()
    ]
    floor = _json("constant_floor.json")["train_answers"]

    sections = [
        ("Test set, 500 questions, greedy replies", report.main_table(summaries)),
        ("Strict test accuracy by question type", report.by_type_table(summaries)),
        *(
            (f"Reply categories by question type: {name}", report.categories_table(s))
            for name, s in summaries.items()
        ),
        ("Reply patterns on the test set", report.pattern_table(scores)),
        (f"RL training, means per {BLOCK} steps (32 samples a step)", report.train_table(blocks)),
        ("RL validation, 100 held-out answers-only questions", report.val_table(val_log)),
        ("Fine-tuning data size", report.sweep_table(sweep)),
        ("Constant queries on the answers-only questions", report.floor_table(floor)),
    ]
    text = "# Report\n\nMade by `scripts/make_report.py` from the files in `results/`.\n"
    text += "".join(f"\n## {title}\n\n{table}\n" for title, table in sections)
    (OUT / "report.md").write_text(text)
    plot_training(blocks, val_log, OUT / "training.png")
    plot_by_type(summaries, OUT / "by_type.png")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
