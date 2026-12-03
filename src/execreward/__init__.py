"""execreward: learning text-to-SQL from an execution reward.

Modules:

    config    load the TOML files in configs/
    schema    table themes: columns, types, value ranges
    questions question templates, correct SQL, well-posedness checks
    generate  build databases, siblings and the data splits
    runner    run a query safely on in-memory SQLite
    prompts   build the model prompt; pull the SQL out of a reply
    evaluate  compare results; lenient and strict scores; error categories
    modeling  load the model and LoRA; generate; sequence log-probabilities
    timing    time one RL step and the evaluation; project the RL run

Everything except `modeling` and `timing` uses the standard library only.
"""

__version__ = "0.1.0"
