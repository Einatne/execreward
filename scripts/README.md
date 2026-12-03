# scripts

Thin entry points. Each one reads a config, calls the package, and writes
files.

| Script | What it does |
|---|---|
| `generate_data.py` | Build the dataset from `configs/data.toml` into `data/` |
| `constant_floor.py` | Score constant queries (`SELECT 1`, ...): the reward-hacking floor |
| `predict.py` | One greedy reply per test question from a model, into a predictions file |
| `evaluate.py` | Score a predictions file, into `results/` |
| `time_model.py` | Time one RL step and the evaluation for a model |
| `train_sft.py` | Fine-tune with LoRA on examples with correct SQL; save the adapter |
| `train_grpo.py` | Train the fine-tuned adapter further with RL on answers-only questions; checkpoint, resume |
| `make_report.py` | Tables and plots from `results/` into `results/report/` |
