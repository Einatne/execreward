# Report

## 1. What it is

A script that turns the result files in `results/` into the tables and
plots behind the README: `results/report/report.md`, `training.png` and
`by_type.png`. It reads what the evaluator and the training loops already
wrote; it scores nothing again.

## 2. Why this design

- **Read summaries, do not recompute.** Every rate and interval is already
  in each run's `X.json`, made by `evaluate.summarise_scores`. Reading them
  means the report cannot disagree with the files it cites.
- **Lenient minus strict needs no new statistic.** Strict implies lenient,
  so the gap is exactly the lucky-match rate, whose bootstrap interval is
  already in every summary.
- **Standard library for the tables, matplotlib only in the script.** The
  package stays importable and type-checked in CI without plotting
  libraries. pandas was considered and left out: the files are small JSON.
- **README tables are copied from `report.md`, not generated into the
  README.** Writing into marked README sections would need more machinery
  for one file that changes rarely. The README cites `report.md` for every
  number.
- **Reply patterns as regex counts.** The three main failures (`mean(...)`,
  `?` placeholders, a missing `GROUP BY`) are visible in the SQL text, so a
  count over each `X_scores.jsonl` makes them script-made numbers.
- **Blocks of 25 steps, not a moving average**, so the training table and
  the plot show the same numbers.

## 3. How it works

`scripts/make_report.py` loads the four compared versions' summaries and
score records (`VERSIONS`), the RL train and validation logs, the
data-size sweep (`SWEEP`) and the constant-query floor, and passes them to
`execreward.report`:

- `main_table`: strict with its interval, lenient, lucky match, and
  `invalid_rate` (no SQL, SQL error, runtime error, forbidden).
- `by_type_table` and `strict_by_type`: strict per question type.
- `categories_table`: category counts per question type and in total.
- `pattern_table`: for each entry of `REPLY_PATTERNS` (question type,
  description, test on the SQL), how many replies of that type match.
- `train_blocks` and `train_table`: means of reward, all-equal groups,
  invalid SQL and lucky matches per 25 steps.
- `val_table`, `sweep_table`, `floor_table`.

Every table goes through `markdown_table`. `plot_training` draws one small
panel per measure on the same 0-100% scale; `plot_by_type` draws grouped
bars by question type.

## 4. How it fits the repo

```
results/**/X.json, X_scores.jsonl, grpo_*_log.jsonl, constant_floor.json
  -> scripts/make_report.py -> execreward.report -> results/report/report.md
                            -> matplotlib         -> results/report/*.png
results/report/ -> README.md (tables copied, plots linked)
```

Install with `pip install -e ".[analysis]"`. The notebook does not run it;
it runs on the laptop after the results are copied back.

## 5. Findings and pitfalls

- **The report rebuilds byte-identical** from a fresh copy of the repo,
  plots included.
- **Two README claims were too strong at first** and were softened: that
  RL was worth less than 15 more gold examples (the intervals overlap), and
  that three reply patterns explain most errors (they cover a minority).
- **Matching scores are not a bug**: the 10-example model has 241 of 500
  correct on both the answers-only and the test questions, with different
  error categories. A bootstrap on 0/1 scores moves in steps of 1/500, so
  the two intervals also coincide.
- **The training log has no per-type rewards**, so why RL drops
  `GROUP BY` cannot be read from the files.
