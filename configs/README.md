# configs

One TOML file per concern, read with the standard library's `tomllib`.

| File | Used by |
|---|---|
| `data.toml` | data generation |
| `runner.toml` | the safe query runner (data generation, evaluation, RL) |
| `eval.toml` | test-set replies and scoring; the constant-query floor |
| `models.toml` | every script that loads a model |
| `timing.toml` | the timing test that picks the model |
| `sft_small.toml`, `sft_full.toml` | supervised fine-tuning on 10 or ~3,300 examples with correct SQL |
| `sft_n25.toml` ... `sft_n300.toml` | the data-size sweep: 25 to 300 examples with correct SQL |
| `grpo.toml` | RL with the execution reward, from the `sft_small` adapter |
