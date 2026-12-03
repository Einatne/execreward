# Data generator and safe query runner

## 1. What it is

A seeded generator that builds 3,800 text-to-SQL examples. Each example has
one question, its gold SQL, four sibling databases, and the gold answer on
each sibling. A runner executes any SQL text on an in-memory SQLite table
and returns a status instead of ever raising or writing. The same seed gives
byte-identical files, and every gold query reproduces its stored answers on
all four siblings. That is what lets evaluation and RL treat "run the query,
compare the result" as a reward we can trust.

## 2. Why this design

- **SQL on SQLite, not model-written Python or pandas.** Python code can do
  anything the process can do and would need a sandbox. SQLite ships with
  Python, runs in memory, can be restricted to reads at the level of what a
  statement *does*, and the model already knows SQL. Answering directly
  with no code, or a made-up query language, were the other options.
- **Four sibling databases, not one.** One database cannot tell a correct
  query from one that is right by luck. Siblings share columns and value
  vocabularies but have independent rows, so a lucky match rarely survives
  all four. This gives two scores: lenient (sibling 0) and strict (all
  four).
- **One table, six question types, three phrasings each.** Phrasings 0 and 1
  are for training, phrasing 2 for the test set only, so the test also
  checks wording the model never trained on. Joins are left out.
- **The answers-only split's SQL lives in its own file.**
  `train_answers.jsonl` has no `sql` field; `train_answers_sql.jsonl` is
  read only by the full fine-tuning (the ceiling). Leaking gold SQL into RL
  is impossible by construction, not a rule to remember; a test checks the
  field is absent.
- **An authoriser allowlist, not checking that the text starts with
  `SELECT`.** A text check is both too strict and too weak. It would refuse
  legitimate `WITH ...` queries, and it can be fooled by comments, by
  `SELECT ...; DROP ...`, or by statements that only reveal what they do
  once compiled. The authoriser is asked about every action after parsing,
  so spelling doesn't matter. A deny-list of functions would miss
  non-deterministic ones such as `date('now')`.
- **An instruction budget, not only a timer.** A wall-clock limit gives
  different answers on a fast laptop and a slow Colab VM. A query near the
  limit could be rewarded on one machine and timed out on the other.
  Counting SQLite virtual-machine instructions is deterministic, so the
  timer is only a backstop. The limits live in `configs/runner.toml`, as
  data generation, evaluation and RL all use them.
- **Rejection sampling for well-posedness, not hand-built databases.** It is
  simpler to draw parameters, run the gold SQL with the same runner the
  model will face, and redraw when the answer is degenerate, than to
  construct data that guarantees a good answer. The cost is a bias in which
  questions survive (section 5).
- **A seed per example, not one random stream.** With one stream, adding an
  example to one split would shift every later example in every split.
- **No "ordered" flag.** None of the six types asks for a row order; top_n
  asks *which* n rows, not their ranking. Results are compared as sets of
  rows, and answers are stored in a canonical sorted order.

## 3. How it works

**The runner (`runner.run_query`).** `_connect` builds the table with our
own trusted code: `CREATE TABLE` from `Database.create_table_sql`, then a
parameterised `executemany`. Only then does it lock the connection:

1. `PRAGMA query_only = ON`.
2. `setlimit` caps the SQL length, value size and number of ATTACHed
   databases.
3. `set_authorizer(_Guard())`. SQLite calls `_Guard.__call__` once for each
   action while compiling (and for a few at run time, such as table-valued
   PRAGMA functions).
   - We return `SQLITE_OK` for `SQLITE_SELECT`, `SQLITE_READ`,
     `SQLITE_RECURSIVE`, and `SQLITE_FUNCTION` when the function name is in
     `ALLOWED_FUNCTIONS`. Everything else gets `SQLITE_DENY` and is recorded
     in `guard.denied`.
   - The allowlist leaves out `random()`, `date('now')` and
     `CURRENT_TIMESTAMP`. They are harmless, but they would make the reward
     for the same query change from run to run.

Then `run_query` does the following:

- It compiles `EXPLAIN <sql>`. This builds the query's bytecode without
  running it. A failure here is a compile failure: `forbidden` if the guard
  denied something, `sql_error` otherwise.
- If the guard never saw `SQLITE_SELECT`, the statement is not a query and
  is refused. This caught `VACUUM INTO '/path'`, which compiles without
  consulting the authoriser at all.
- It runs the real statement. Python's `execute` refuses a second statement
  (`ProgrammingError`).
- `_Budget` is the progress handler. SQLite calls it every 1,000 VM
  instructions; it returns non-zero, which interrupts the query, after 5
  million instructions or 1 s.
- `fetchmany(max_rows + 1)` detects too many rows without fetching them
  all.

**Status classification (`_failure`).** It uses facts we recorded: the
budget ran out, the guard denied something, or we were still compiling. It
does not parse error messages. SQLite gives a denied function the generic
error code `SQLITE_ERROR`, which is why we track denials ourselves.

**Determinism (`generate.example_rng`).** `random.Random("0:test:42")`
seeds from a string by hashing it with SHA-512. That is independent of
`PYTHONHASHSEED`; a test runs three subprocesses with different hash seeds
and gets the same output. Byte-identical output also needs three more
things:

- `_dumps` writes JSON with sorted keys and fixed separators.
- `canonical` sorts result rows, so stored answers do not depend on the
  order SQLite scans the table.
- `sample_database` always draws a cell's value before deciding whether it
  is NULL, so the sequence of draws does not depend on which cells end up
  NULL.

**Well-posedness (`questions.rejection_reason`).** A question is kept only
if, on every sibling:

- the gold query runs
- the answer is non-empty and contains no NULL
- the type-specific check passes: a count is at least 1, a filter keeps
  some rows but not all, a group-by has at least 2 groups, and top-n has no
  tie at the cut-off

For the top-n tie check, `Question.tie_check_sql` fetches the top n+1
values and compares the nth with the (n+1)th. At most 200 draws are made
per example.

**NULL handling.**

- `top_n` gold SQL adds `IS NOT NULL`, because SQLite sorts NULL first in
  ascending order. `test_top_n_lowest_excludes_nulls` shows the naive query
  returning a NULL-priced order as one of the "cheapest".
- GROUP BY columns are never nullable (`Theme.group_columns`), so "for each
  department" has one answer.
- `generate.fill_nulls` replaces NULLs with drawn values. If the gold answer
  changes on the filled copy, the example is marked `null_affected`.

## 4. How it fits the repo

```
scripts/generate_data.py
  -> config.load_data_config, config.load_runner_limits
  -> generate.write_dataset
       -> generate.generate_split -> generate.generate_example
            -> schema.THEMES, generate.sample_siblings
            -> questions.draw_question
            -> runner.run_on_all -> runner.run_query
            -> questions.rejection_reason
            -> generate.fill_nulls (NULL effect)
       -> write_jsonl -> data/*.jsonl, data/manifest.json
  -> provenance.provenance + summary -> results/data_summary.json
```

The templates (`questions.py`) are kept apart from databases and splits
(`generate.py`), as they are the largest part of the generator. The
evaluator calls `runner.run_on_all` on model SQL and compares results with
`Example.answers`; the RL reward uses sibling 0 only.

## 5. Findings and pitfalls

- **`VACUUM INTO` compiles without asking the authoriser.** It was stopped
  only at run time, by an internal ATTACH. No file was written, but relying
  on that was luck. The fix is the positive check that a SELECT step was
  seen.
- **Denied functions came back as `sql_error`.** SQLite reports them with a
  generic error code. Recording denials in `_Guard` fixed the
  classification.
- **A top-n check bug, caught before testing.** It read n from the number of
  rows returned, so it could never see "fewer than n known values".
  `Question` now stores `n`.
- **Count questions are rejected 53% of the time.** All four siblings need a
  row that matches both conditions. Drawing again is cheap, but the surviving
  answers lean small.
- **`SELECT 1` gets the lenient reward on 30% of count questions, but the
  strict reward on 3%** (`results/constant_floor.json`). This is the
  false-reward problem the project is about, on our own data, before any
  model is involved.
