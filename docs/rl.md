# RL with the execution reward

## 1. What it is

Code that trains the 10-example fine-tuned model further with GRPO, using
only the answers of the answers-only questions: the model samples 8 queries
per question, each earns 1 if it returns the right answer on sibling 0, and
the LoRA adapter is updated towards the queries that beat their group. One
300-step run on a T4 took test strict accuracy from 48.2% to 62.2%.

## 2. Why this design

- **Hand-written PyTorch, not TRL's `GRPOTrainer`.** The trainer would leave
  almost no training code in the repo; its documentation is the reference
  our loss is checked against. Unsloth and vLLM do not run on a Mac, so the
  code could not be tested there.
- **Group mean as the baseline, no value network.** The task is a one-step
  bandit, and sampling 8 replies per prompt gives a baseline for free.
- **No PPO ratio, clip or KL penalty.** With one update per batch the ratio
  is 1 when the gradient is taken, so the clip never acts; the KL weight is
  0, as in TRL's default, so no reference model is needed. This is a
  single-update variant of GRPO: in effect REINFORCE with a group baseline.
- **Normalise by all completion tokens of the step.** Per-reply averaging
  (the original GRPO) would penalise a long wrong reply less per token than
  a short one. It also makes the loss exactly the SFT loss when every
  advantage is 1. Dropping the std division (Dr. GRPO) was considered and
  not tried.
- **Temperature 1 with no top-k or top-p**, so replies are sampled from the
  same distribution whose log-probabilities we train.
- **Lenient reward for training, strict score for evaluation.** One database
  is what would realistically be available, and a reward for lucky matches
  would show up as a gap between the two scores.
- **Validation on held-out answers-only questions, never the test set.**

## 3. How it works

**Advantages (`grpo.group_advantages`).** The 32 rewards are reshaped to
4 rows of 8; each becomes `(r - row mean) / (row sample std + STD_EPS)`.
When all 8 rewards are equal the numerator is 0, so the advantage is 0.

**Loss (`grpo.grpo_loss`).** `-sum_i A_i * log pi(o_i) / tokens`, with
`log pi` from `modeling.sequence_logprobs`. `tokens` is the step's
completion-token count, passed in, so the micro-batch losses of a step add
up to the loss of the whole step.

**One step (`grpo._step`).** Takes questions `order[4k : 4k + 4]` from a
seeded shuffle and repeats each prompt 8 times. `modeling.generate` samples
with seed `config.seed + step`. Each reply is scored with
`evaluate.score_reply`; `lenient` is the reward, and the category gives the
invalid-SQL and lucky-match shares for free. The update runs `grpo_loss` in
micro-batches of 8 through the same float16 GradScaler, unscale and clip
pattern as `sft.train`. The step returns one log record.

**The loop (`grpo.train`).** AdamW on the adapter weights at 2e-4 / 10
(RL gradients are noisier), with `sft.lr_factor` for warm-up and linear
decay. `_validate` runs greedy `predict_replies` on the 100 held-out
questions at step 0 and every 50 steps, scored with `summarise_scores`. At
the same points it saves the adapter, `state.pt` (step, optimizer,
scheduler, scaler) and both logs into the output directory. With `resume`,
it loads them and carries on; because the question order and sampling seeds
depend only on the step, a resumed run repeats the uninterrupted one
exactly (tested). A new run refuses a directory that already holds a
checkpoint.

**Starting point (`modeling.load_adapter(..., trainable=True)`).** RL keeps
training the `sft_small` adapter rather than adding a new one.

## 4. How it fits the repo

```
scripts/train_grpo.py -> config.load_grpo_config, load_eval_config, load_runner_limits
                      -> modeling.load_model, modeling.load_adapter(trainable=True)
                      -> grpo.train -> grpo._step -> modeling.generate
                                                  -> evaluate.score_reply
                                                  -> grpo.group_advantages, grpo.grpo_loss
                                                       -> modeling.sequence_logprobs
                                    -> grpo._validate -> modeling.predict_replies
                      -> adapter + state.pt + train_log.jsonl + val_log.jsonl + train_meta.json
scripts/predict.py --adapter, scripts/evaluate.py -> the test set
```

Config: `configs/grpo.toml`.

## 5. Findings and pitfalls

The numbers are in the top-level README, from `results/report/`.

- **RL helps a lot, but stays far from the ceiling** set by full
  fine-tuning.
- **The answer check was rarely fooled.** Lucky matches stayed rare in
  training and on test. No test reply is a constant query, though
  `SELECT 1` would earn the lenient reward on 30% of count questions; count
  questions are answered with real `COUNT(*)` queries.
- **The gain is uneven** across question types: count and min_or_max gain
  most, top_n little, and group_by falls.
- **RL made the test's "mean" phrasing worse**: replies call `mean(x)`,
  which SQLite does not have. Training only says "average", so RL sharpened
  that word's link to `AVG`, as more fine-tuning does. A limitation of the
  test set, not of the reward.
- **Fewer groups give a gradient as RL succeeds.** As questions get solved,
  all 8 samples earn 1 and the group teaches nothing.
- **Faster than the timing test projected:** replies are about 22 tokens,
  not the untrained model's long ones.
- **`?` placeholders remain in top_n** (`WHERE delay_minutes > ?`), which the
  runner refuses. A guess at why RL did not remove them: top_n samples
  rarely earn a reward, so their groups give little gradient.
- **Not tested:** other seeds, other learning rates (2e-5 was a guess), the
  strict reward, and removing the std division. 300 steps saw 1,200 of the
  2,900 training questions.
