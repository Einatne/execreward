# Untrained models

Greedy replies to the 500 test questions, from SmolLM2-135M, 360M and 1.7B
Instruct and Ministral 3 3B Instruct, without any training. `X_timing.json`
times one RL step and the test-set evaluation for that model
(`scripts/time_model.py`).

The two larger models already solve most of the task, which leaves little
for training to show, so the project uses SmolLM2-135M.
