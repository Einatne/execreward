"""Markdown tables from the files in `results/`.

Every function takes what a result file holds (a summary from
`evaluate.summarise_scores`, score records, log records) and returns a
Markdown table or the numbers behind a plot. Nothing here reads files or
recomputes a score; `scripts/make_report.py` does the reading.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

Summary = Mapping[str, Any]
Record = Mapping[str, Any]

# Categories that mean the query never produced a result on sibling 0.
INVALID = ("no_sql", "sql_error", "runtime_error", "forbidden")
CATEGORIES = ("correct", "lucky_match", "wrong_result", *INVALID)

# Training-log fields averaged per block of steps.
TRAIN_FIELDS = ("reward", "all_equal_groups", "invalid_sql", "lucky_match")


def _calls_mean(sql: str) -> bool:
    return re.search(r"\bmean\s*\(", sql, re.IGNORECASE) is not None


def _has_placeholder(sql: str) -> bool:
    return "?" in sql


def _no_group_by(sql: str) -> bool:
    return re.search(r"group\s+by", sql, re.IGNORECASE) is None


# Reply patterns behind the main failures: (question type, what, test on the SQL).
REPLY_PATTERNS: tuple[tuple[str, str, Callable[[str], bool]], ...] = (
    ("sum_or_avg", "calls `mean(...)`", _calls_mean),
    ("top_n", "has a `?` placeholder", _has_placeholder),
    ("group_by", "has no `GROUP BY`", _no_group_by),
)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pct_ci(rate: Mapping[str, Any]) -> str:
    low, high = rate["ci"]
    return f"{pct(rate['mean'])} ({100 * low:.1f}-{100 * high:.1f})"


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def invalid_rate(block: Mapping[str, Any]) -> float:
    return float(sum(block["categories"][c] for c in INVALID) / block["n"])


def main_table(summaries: Mapping[str, Summary]) -> str:
    """One row per version: strict with its interval, lenient, lucky match, invalid SQL."""
    rows = []
    for name, s in summaries.items():
        o = s["overall"]
        rows.append(
            [
                name,
                pct_ci(o["strict"]),
                pct(o["lenient"]["mean"]),
                pct_ci(o["lucky_match"]),
                pct(invalid_rate(o)),
            ]
        )
    header = ["Version", "Strict (95% interval)", "Lenient", "Lucky match", "Invalid SQL"]
    return markdown_table(header, rows)


def strict_by_type(summary: Summary) -> dict[str, float]:
    return {q: b["strict"]["mean"] for q, b in summary["by_qtype"].items()}


def by_type_table(summaries: Mapping[str, Summary]) -> str:
    """Strict accuracy, one row per question type, one column per version."""
    by_version = {name: strict_by_type(s) for name, s in summaries.items()}
    qtypes = next(iter(by_version.values()))
    rows = [[q] + [pct(v[q]) for v in by_version.values()] for q in qtypes]
    return markdown_table(["Question type", *summaries], rows)


def categories_table(summary: Summary) -> str:
    """Category counts, one row per question type plus the total."""
    blocks = {**summary["by_qtype"], "all": summary["overall"]}
    rows = [[q] + [str(b["categories"][c]) for c in CATEGORIES] for q, b in blocks.items()]
    return markdown_table(["Question type", *CATEGORIES], rows)


def pattern_table(scores: Mapping[str, Sequence[Record]]) -> str:
    """For each reply pattern, how many replies of its question type show it, per version."""
    rows = []
    for qtype, what, test in REPLY_PATTERNS:
        row = [f"{qtype}: {what}"]
        for records in scores.values():
            sqls = [r["sql"] or "" for r in records if r["qtype"] == qtype]
            row.append(f"{sum(map(test, sqls))} of {len(sqls)}")
        rows.append(row)
    return markdown_table(["Reply", *scores], rows)


def train_blocks(log: Sequence[Record], size: int) -> list[dict[str, float]]:
    """Mean of each `TRAIN_FIELDS` value over consecutive blocks of `size` steps."""
    blocks = []
    for start in range(0, len(log), size):
        chunk = log[start : start + size]
        block = {"first_step": float(chunk[0]["step"]), "last_step": float(chunk[-1]["step"])}
        for f in TRAIN_FIELDS:
            block[f] = sum(r[f] for r in chunk) / len(chunk)
        blocks.append(block)
    return blocks


def train_table(blocks: Sequence[Mapping[str, float]]) -> str:
    rows = [
        [f"{b['first_step']:.0f}-{b['last_step']:.0f}"] + [pct(b[f]) for f in TRAIN_FIELDS]
        for b in blocks
    ]
    return markdown_table(["Steps", *TRAIN_FIELDS], rows)


def val_table(log: Sequence[Record]) -> str:
    rows = [
        [str(r["step"]), pct(r["overall"]["strict"]["mean"]), pct(r["overall"]["lenient"]["mean"])]
        for r in log
    ]
    return markdown_table(["Step", "Strict", "Lenient"], rows)


def sweep_table(runs: Sequence[tuple[int, Summary, Summary]]) -> str:
    """Fine-tuning data size: (examples, answers-only summary, test summary) per run."""
    rows = [
        [str(n), pct_ci(val["overall"]["strict"]), pct_ci(test["overall"]["strict"])]
        for n, val, test in runs
    ]
    header = ["Examples with SQL", "Strict, 500 answers-only questions", "Strict, test"]
    return markdown_table(header, rows)


def floor_table(floor: Mapping[str, Summary]) -> str:
    """Constant queries on the answers-only split: overall and on count questions."""
    rows = []
    for query, s in floor.items():
        o, c = s["overall"], s["by_qtype"]["count"]
        rows.append(
            [
                f"`{query}`",
                pct(o["lenient"]["mean"]),
                pct(o["strict"]["mean"]),
                pct(c["lenient"]["mean"]),
                pct(c["strict"]["mean"]),
            ]
        )
    header = ["Query", "Lenient", "Strict", "Lenient, count", "Strict, count"]
    return markdown_table(header, rows)
