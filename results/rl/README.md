# RL with the execution reward

SmolLM2-135M-Instruct, starting from the `sft_small` adapter, trained with
`configs/grpo.toml`: 300 steps of 4 answers-only questions x 8 samples, with
the lenient reward (sibling 0 only). Test replies are greedy.

- `grpo_train_log.jsonl`: one record per step (reward, all-equal groups,
  invalid SQL, lucky matches, loss, seconds).
- `grpo_val_log.jsonl`: greedy scores on the 100 held-out answers-only
  questions, at step 0 and every 50 steps.
- `grpo_train_meta.json`: the run's model, data and timing.
- `grpo.json`, `grpo_scores.jsonl`, `grpo_predictions*`: the test set.
- `grpo_check_*`: a 10-step timing run before the full one.
