# execreward

I wanted to see whether a small language model can learn to write SQL when
all you have to check it against are the answers, not the correct queries.

I fine-tuned SmolLM2-135M-Instruct on 10 questions with their correct SQL,
then trained it with reinforcement learning (GRPO) on about 3,000 questions
where only the answer is known. The model writes a query, the query runs in
a sandboxed SQLite database, and the model gets a reward of 1 if the result
is right.

On 500 test questions, RL took accuracy from 48% to 62%. Fine-tuning on the
correct SQL for all ~3,300 questions reaches 86%, so the answers alone got
the model part of the way. The reward was almost never fooled by queries
that were right by luck.

Everything ran on a free Colab T4, and the training loops are plain PyTorch.

## How it works

All the data comes from a seeded generator; nothing is downloaded. Each
example is a small table (10 to 30 rows, some NULLs), a question, the SQL
that answers it, and the answer:

```
question:  How many shipped orders have an amount over 50?
SQL:       SELECT COUNT(*) FROM orders WHERE status = 'shipped' AND amount > 50
answer:    2
```

There are six kinds of question (count, filter, group by, min/max,
sum/average, top n), each worded three ways. The third wording appears
only in the test set.

The generator writes SQL for every question, but training only gets to see
it for a few: 10 in the main run. For the 3,000 RL questions the SQL is
hidden and only the answer is used.

A wrong query can still return the right number. `SELECT 1`, for example,
gives the right answer to 30% of the training count questions, on the table
the model is shown. So every question comes
with four tables that share the same columns but hold different rows.
During training, the reward only checks the first table, since that's all
you would normally have. At test time, a query has to be right on all four.
I call these the lenient and strict scores; the gap between them is the
share of lucky matches.

Fine-tuning trains LoRA adapters with the usual cross-entropy loss on the
SQL tokens. RL samples 8 queries for each of 4 questions per step, runs
them, and compares each query's reward with the average of its group of 8:
queries that beat their group are made more likely, the rest less. With one
update per batch, PPO's clipping does nothing, and I left out the KL
penalty, so this is the simplest form of GRPO. The run is 300 steps.

Model-written SQL only ever runs through a locked-down runner: read-only, a
single SELECT, with time and row limits.

## Results

| Version | Strict (95% interval) | Lenient | Lucky match |
| --- | --- | --- | --- |
| Untrained | 1.4% (0.4-2.6) | 1.4% | 0.0% |
| Fine-tuned on 10 examples | 48.2% (43.8-52.6) | 50.6% | 2.4% |
| + RL | 62.2% (57.8-66.6) | 62.8% | 0.6% |
| Fine-tuned on all ~3,300 | 86.4% (83.2-89.4) | 87.4% | 1.0% |

RL added 14 points. For comparison, fine-tuning on 25 examples instead of
10 gives 69.8%, a bit more than RL got (the intervals overlap slightly).

Lucky matches stayed rare: 0.6% of test answers after RL, and never more
than 1.2% of training samples in any stretch of 25 steps. Checking one
table was enough here.

![RL training curves](results/report/training.png)

The average reward went from 38% in the first 25 steps to 63% in the last
25, and accuracy on 100 held-out questions from 50% to 66%. Most of that
came in the first 100 steps.

## Where it fails

![Strict accuracy by question type](results/report/by_type.png)

RL nearly solved count (100%) and min/max (95%), barely moved top n (10% to
16%), and made two kinds worse:

- Sum/average fell from 40% to 24%. The test asks for the "mean", a word
  training never uses, and after RL 30 of 84 replies call `mean()`, which
  SQLite doesn't have. Fine-tuning on all the data has the same problem
  (50%).
- Group by fell from 42% to 39%. After RL, 20 of 83 replies drop the
  `GROUP BY` and filter on one or two values instead. I didn't log rewards
  per question type, so I can't say why.

Top n is also held back by placeholders: 17 of 83 replies write `?` where a
number should go, and the runner rejects them.

## Limitations

- The data is synthetic: one table per question and six question
  templates. I didn't test on a real benchmark such as Spider or BIRD.
- It's one small model. I picked SmolLM2-135M because bigger models already
  solved the task without training (SmolLM2-360M scored 59%, Ministral 3B
  96%).
- Each result is one run: one seed, one learning rate that I didn't tune,
  and one choice of the 10 examples.
- The 300 RL steps only covered 1,200 of the 2,900 training questions.
- I didn't compare against simpler alternatives, such as fine-tuning on the
  model's own correct samples, or training on the strict reward.

## Running it

On a laptop (Python 3.11+), everything except training:

```bash
pip install -e ".[dev]"
python scripts/generate_data.py --config configs/data.toml --out data/
pytest
```

Training runs in Colab with
[`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb), which just
calls the scripts. The RL run took about 23 minutes. Copy the results back
into `results/`, then rebuild the tables and plots:

```bash
pip install -e ".[analysis]"
python scripts/make_report.py
```

Every number in this README comes from
[`results/report/report.md`](results/report/report.md), which that script
writes, or from the files in [`results/`](results/README.md).

## Code

- [`generate.py`](src/execreward/generate.py),
  [`questions.py`](src/execreward/questions.py),
  [`schema.py`](src/execreward/schema.py): the data generator
- [`runner.py`](src/execreward/runner.py): the safe SQL runner
- [`evaluate.py`](src/execreward/evaluate.py): scoring
- [`modeling.py`](src/execreward/modeling.py): loading the model, LoRA,
  sampling
- [`sft.py`](src/execreward/sft.py): the fine-tuning loop
- [`grpo.py`](src/execreward/grpo.py): the RL loop
- [`scripts/`](scripts/README.md), [`configs/`](configs/README.md):
  entry points and their settings

[`docs/`](docs/README.md) explains each part in more detail.

## References

- Shao et al., *DeepSeekMath* (2024), where GRPO comes from:
  [arXiv 2402.03300](https://arxiv.org/abs/2402.03300)
- Yao et al., *Arctic-Text2SQL-R1* (2025), GRPO with an execution reward
  for text-to-SQL at scale: [arXiv 2505.20315](https://arxiv.org/abs/2505.20315)
- Zhong, Yu and Klein, *Semantic Evaluation for Text-to-SQL with Distilled
  Test Suites* (EMNLP 2020), the idea of checking queries on several
  databases

## License

MIT. See [`LICENSE`](LICENSE).
