# Supervised fine-tuning with LoRA

SmolLM2-135M-Instruct, greedy replies. `sft_small` is trained on the first
10 examples with correct SQL (`configs/sft_small.toml`) and is the starting
point for RL. `sft_n25` ... `sft_n300` use 25 to 300 examples, with epochs
set so that each run takes about 57 steps. `sft_full` uses correct SQL for
all ~3,300 training questions, the ceiling.

`sft_n300` was run with the `sft_small.toml` of its commit (then 300
examples) and `sft_small` with what is now `sft_small.toml` under another
name; their configs are otherwise those in `configs/`.
