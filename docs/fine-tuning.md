# Supervised fine-tuning with LoRA

## 1. What it is

Code that fine-tunes SmolLM2-135M to answer a question with its gold SQL,
training only LoRA adapters. Two versions matter: small, on the first 10
examples with correct SQL (the starting point for RL), and full, on all
~3,300 (the ceiling). A sweep over 25 to 300 examples shows how the score
grows with the number of correct queries.

## 2. Why this design

- **Reuse `sequence_logprobs` for the loss.** It already scores only the
  completion tokens, so no separate data loader or label masking is needed,
  and the RL loss is the same quantity weighted by the advantage.
- **The target ends with the end-of-sequence token**, so the model also
  learns to stop after the query.
- **One checkpoint, at the end, no resuming.** A run takes 23 s to 6 min on
  a T4, so resuming is not worth its code.
- **Fixed settings, no choice made on the test set.** LoRA r=16, alpha=32 on
  all seven projections; AdamW, lr 2e-4, 10% linear warm-up then linear
  decay to 0, gradient clip 1.0, batch 16. Epochs are fixed beforehand and no
  checkpoint is picked by its score. Dropout and activation checkpointing are
  left out.
- **10 examples for the small version.** RL needs room to improve, so the
  starting point should score between 40% and 75% strict. With 300 examples
  it scored 81.6% on test. A rule fixed before the sweep picked N: train on
  10, 25, 50 and 100 examples (balanced across types) for about 57 steps
  each, score each greedily on the first 500 answers-only questions (RL's
  own questions, so the test set chooses nothing), and take the N closest
  to 57.5%. N = 10 scored 48.2% there; N = 25 scored 71.6%. Fewer steps on
  300 examples was the other option, but an under-trained start is harder
  to interpret than a model trained to convergence on less data.

## 3. How it works

**Training data (`sft.read_training_examples`).** Reads the examples of the
chosen splits. The answers-only split has no SQL in its file, so RL cannot
see it; for the full version only, the SQL is joined back by id from
`train_answers_sql.jsonl`. `load_sft_config` refuses `test` as a split.

**One pair (`sft.encode_pair`).** The prompt is `encode_prompt` of the
same messages evaluation uses (`prompts.build_messages`). The target is
`target_text(sql)`, the SQL in a ```sql block, tokenised, plus the
end-of-sequence id. A test checks that every target scores as a strictly
correct reply.

**The loss (`sft.sft_loss`).** `sequence_logprobs` pads prompts on the left
and targets on the right and returns, per row, the summed log-probability
of the target tokens given the true previous tokens (teacher forcing). The
loss is minus the sum over the batch divided by the number of target
tokens: token-mean cross-entropy on the target only. A test checks it
equals Hugging Face's loss with `labels = -100` on the prompt.

**The loop (`sft.train`).** Seeds torch, then `modeling.add_lora` freezes
the base and adds rank-16 adapters to all seven projections of each block;
`B` starts at zero, so step 0 is the untrained model. AdamW on the adapter
weights only. `lr_factor` rises linearly over the first 10% of steps, then
falls linearly to 0. Each epoch shuffles with a seeded `random.Random`. Each
step: loss, scaled backward pass, `unscale_`, gradient clip at 1.0, then
`GradScaler.step`, which skips the step if the float16 gradients
overflowed. The base stays in float16; peft keeps the adapters in float32.
Every step is logged (loss, learning rate, gradient norm).

**Saving and reloading.** `train_sft.py` calls `save_pretrained`, which
writes only the adapter (about 20 MB). `modeling.load_adapter` loads it onto
a freshly loaded base; `predict.py --adapter` uses it. A test checks the
reloaded model gives the same log-probs as the trained one.

## 4. How it fits the repo

```
scripts/train_sft.py -> config.load_sft_config, modeling.load_model
                     -> sft.read_training_examples, sft.encode_pair
                     -> sft.train -> modeling.add_lora, sft.sft_loss
                                       -> modeling.sequence_logprobs
                     -> adapter + train_log.jsonl + train_meta.json
scripts/predict.py --adapter -> modeling.load_adapter, then as in evaluation
scripts/evaluate.py --limit  -> the first N questions
```

Configs: `sft_small.toml`, `sft_full.toml`, and the sweep `sft_n25.toml` to
`sft_n300.toml`. RL starts from the small adapter.

## 5. Findings and pitfalls

- **Correct SQL for a few hundred questions gets close to the ceiling.**
  Strict on test: 300 examples 81.6%, all ~3,300 86.4% (`results/sft/`).
- **The small version is weakest on top_n, min_or_max and group_by**, which
  leaves room for RL.
- **The test's "mean" phrasing.** Training says "average", the reserved test
  phrasing says "mean". With 50 or more examples no test average question
  is right; with 10, half are. More fine-tuning seems to tie `AVG` to the
  word "average". RL trains on the training phrasings, so it cannot learn
  "mean" either; this is a limitation of the test set.
- **"The 5 lowest" read as `< 5`** in top_n, and some replies use a `?`
  placeholder. These are reasoning errors, not format errors.
- **The tiny test model barely learns.** Its frozen output layer is 16 wide
  with small weights, so the loss falls only from 10.38 to about 10.1; the
  test checks a clear, repeatable drop. The real model's loss falls to near
  0 within 57 steps.
- **Not tested:** how much the 10-example score depends on which 10
  examples are used (one seed).
