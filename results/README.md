# results

Result files made by the scripts, on a Colab T4. The top-level README's
numbers come from these files, through `scripts/make_report.py`.

| Folder | What |
|---|---|
| `baseline/` | Untrained models on the test set, and the timing test that picked the model |
| `sft/` | Fine-tuning on examples with correct SQL: 10 (`sft_small`), 25 to 300 (`sft_n*`), all ~3,300 (`sft_full`) |
| `rl/` | RL from `sft_small` with the execution reward |
| `report/` | Tables and plots made from the folders above |

`constant_floor.json` scores constant queries such as `SELECT 1`;
`data_summary.json` describes the generated data.

For each run, `X.json` holds the test-set summary (strict and lenient
scores with 95% bootstrap intervals, by question type), `X_scores.jsonl`
the score of each question, `X_predictions.jsonl` the model's replies and
`X_predictions_meta.json` the model and decoding. Training runs add
`X_train_log.jsonl` and `X_train_meta.json`. Files ending in `_val` score
the first 500 answers-only questions instead of the test set.

Each file records the commit and configs it ran from. Those commits are
from the development history, which is not part of this repository. Every
file says `git_dirty: true`: Colab's copy differed from the commit in some
file; the cause was not found.
