# Evaluation, the model, and the choice of model

## 1. What it is

A prompt for each question, and code that pulls one SQL statement out of a
model's reply. An evaluator that runs that SQL on all four sibling databases
and gives each reply one category, a lenient and a strict score, and
bootstrap intervals. Model code that loads a small language model, generates
replies and computes their log-probabilities, which fine-tuning and RL train
on. A timing test that projects how long the RL run would take. Four
untrained models were measured with these, and SmolLM2-135M was chosen.

## 2. Why this design

- **Compare results, not SQL text.** Many different queries are equally
  correct. Rows are compared as a multiset, columns in any order (same
  count), names ignored, NULL equal to NULL, following Zhong et al. (2020).
  Unlike their exact equality, numbers within rel 1e-6 / abs 1e-9 count as
  equal: the order SQLite adds floats in could otherwise change a score.
  The tolerance is far too small to accept a rounded answer.
- **One category per reply, decided on sibling 0 first.** Sibling 0 is the
  database in the prompt and the one the RL reward uses. So lenient minus
  strict is exactly the lucky-match share: how often the reward is wrong.
- **Predict and score in two scripts.** The model's replies are made once on
  the GPU and saved; scoring runs anywhere and can be repeated.
- **Intervals for the test set only.** A rate on the answers-only split is
  an exact fact about the data RL trains on, not a sample.
- **A timing test before any long run**, so the model choice rests on a
  measurement: a model is kept only if the RL run projects to 3 hours or
  less on a free Colab T4.
- **A small model.** A model that already solves the task untrained leaves
  nothing for training to show. The rule: take the larger model whose
  untrained strict score is under about 30% and that still writes runnable
  SQL for most questions. Making the questions harder (joins) was the other
  option; a model change is one config line, harder questions mean new
  templates and new data.

## 3. How it works

**The prompt (`prompts.build_prompt`).** The `CREATE TABLE` line, the first
5 rows of sibling 0 with the total row count, the question, and one
instruction: reply with one SQLite query in a ```sql block. The model sees
too few rows to read the answer off the table. The correct SQL is never in
the prompt.

**Pulling out the SQL (`prompts.extract_sql`).** The first ```sql block;
otherwise the first code block of any kind; otherwise the text from the
first `SELECT` (or `WITH name AS (`) to a blank line. Then
`_first_statement` keeps text up to the first `;` that ends a statement,
using `sqlite3.complete_statement` so a `;` inside a string does not count.

**Comparing results (`evaluate.results_match`).** Same number of rows and
columns; then, for each order of the columns, sort both sides with
`generate.canonical` and compare row by row with `values_equal` (2 equals
2.0; floats within the tolerance; text exactly; NULL equals NULL). Results
wider than `MAX_PERMUTED_COLUMNS` are compared in their given column order
only.

**Scoring (`evaluate.score_sql`).** Run on sibling 0. A runner failure gives
`sql_error`, `runtime_error` or `forbidden`; a wrong result gives
`wrong_result`. Only if sibling 0 is right are the other three run: wrong
or failing on any of them gives `lucky_match`, right on all gives `correct`.

**Intervals (`evaluate.bootstrap_ci`).** Resample the 500 questions with
replacement 10,000 times, seeded, and take the 2.5th and 97.5th percentiles
of the resampled means. `summarise_scores` does this overall and per
question type.

**The model (`modeling.py`).** `load_model` loads any Hugging Face causal LM
in float16 and moves it to the GPU. `generate` pads prompts on the left, so
every row's next token is in the last column, and decodes greedily or by
plain softmax sampling (`top_k=0`, `top_p=1.0`). `sequence_logprobs` pads
prompts left and completions right, so every completion starts at the same
column; it then asks for the logits of only the last C + 1 positions
(`logits_to_keep`), which saves most of the memory with a large vocabulary.
`add_lora` freezes the model and adds LoRA adapters to the seven projection
layers of each block; `B` starts at zero, so the model starts unchanged.

**Timing (`timing.time_rl_steps`, `timing.project`).** One step has the
shape of `configs/grpo.toml`: 4 questions x 8 sampled replies, the reward on
sibling 0, then one forward and backward pass with activation checkpointing
and one AdamW step. One warm-up step, then the median of three. `project`
multiplies by 300 steps and adds the validation checks.

## 4. How it fits the repo

```
scripts/predict.py      -> modeling.load_model, modeling.predict_replies
                             -> prompts.build_messages, modeling.generate
                        -> predictions .jsonl + _meta.json
scripts/evaluate.py     -> evaluate.read_predictions, evaluate.score_predictions
                             -> prompts.extract_sql, evaluate.score_sql
                                  -> runner.run_query, evaluate.results_match
                        -> evaluate.summarise_scores -> results/*/X.json
scripts/constant_floor.py -> evaluate.floor_scores -> results/constant_floor.json
scripts/time_model.py   -> timing.time_greedy_eval, timing.time_rl_steps,
                           timing.project -> results/baseline/X_timing.json
```

Fine-tuning reuses `sequence_logprobs` for its loss; RL reuses `generate`,
`score_reply` and `add_lora`.

## 5. Findings and pitfalls

- **The task is too easy for larger models.** Untrained, Ministral 3 3B gets
  96.2% strict and SmolLM2-1.7B 80.0%; SmolLM2-360M 59.0%; SmolLM2-135M 1.4%
  (`results/baseline/`). By the rule above, 135M: 81% of its replies run.
- **One error type remains for Ministral:** "the n lowest" without
  excluding NULLs, because SQLite sorts NULL first.
- **135M often copies the `CREATE TABLE` line** from the prompt. The runner
  refuses it (`forbidden`), as it should. Fine-tuning removes this.
- **Lucky matches are rare for every model (0-1.2%),** but a constant
  `SELECT 1` earns the lenient reward on 30% of count questions, and the
  strict reward on 2.8% (`results/constant_floor.json`). RL could learn
  that.
- **Wrong position ids cannot be caught by a test here.** Both model
  families use rotary positions, so shifting every position in a row by the
  same amount changes nothing. `_positions` passes the right ones anyway.
- **SmolLM2-1.7B was slower per RL step than Ministral 3B** (20.8 s vs
  16.3 s). A batch of samples runs until its longest reply ends: in each
  timed step one of SmolLM2's 32 replies ran to the 128-token limit, while
  Ministral's all stopped after about 25 tokens.
