# Design notes

One note per part of the system:

- [`data-and-runner.md`](data-and-runner.md): the data generator and the safe query runner
- [`evaluation.md`](evaluation.md): prompts, scoring, the model and the choice of model
- [`fine-tuning.md`](fine-tuning.md): supervised fine-tuning with LoRA
- [`rl.md`](rl.md): RL with the execution reward
- [`report.md`](report.md): the tables and plots behind the README

Each follows the same outline:

1. **What it is**, in a few sentences.
2. **Why this design**: what was chosen, what else was considered, and why.
3. **How it works**, tied to named functions in the code.
4. **How it fits the repo**: which files, what calls what.
5. **Findings and pitfalls**.
