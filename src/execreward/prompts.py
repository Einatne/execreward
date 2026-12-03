"""Build the model prompt from a table and a question; pull the SQL out of a model reply.

The prompt is fixed here and reused unchanged by fine-tuning and RL,
because a fine-tuned model learns the exact format it was trained on.

What the model sees (one user message, no system prompt):

    the table definition, as the CREATE TABLE line our runner uses
    the first `SAMPLE_ROWS` rows of sibling 0, and how many rows there are
    the question
    the instruction to answer with one SQLite query in a ```sql block

The model sees only a few rows, so it cannot read the answer off the table; it
has to write a query. The gold SQL is never part of the prompt.

`extract_sql` turns a free-text reply into at most one SQL statement. It never
runs or checks the SQL; that is the runner's job.
"""

from __future__ import annotations

import re
import sqlite3

from execreward.generate import Example
from execreward.runner import Database, Value

SAMPLE_ROWS = 5

INSTRUCTION = (
    "Write one SQLite query that answers the question. Reply with the query in a ```sql code block."
)

Message = dict[str, str]


def _cell(value: Value) -> str:
    return "NULL" if value is None else str(value)


def describe_table(database: Database, sample_rows: int = SAMPLE_ROWS) -> str:
    """The CREATE TABLE line, then a header and the first rows, separated by ' | '."""
    shown = database.rows[:sample_rows]
    lines = [
        database.create_table_sql() + ";",
        "",
        f"First {len(shown)} of {len(database.rows)} rows:",
        " | ".join(name for name, _ in database.columns),
    ]
    lines += [" | ".join(_cell(v) for v in row) for row in shown]
    return "\n".join(lines)


def build_prompt(example: Example) -> str:
    """The text of the user message for `example`. Uses sibling 0 only."""
    return (
        f"{describe_table(example.databases[0])}\n\nQuestion: {example.question}\n\n{INSTRUCTION}"
    )


def build_messages(example: Example) -> list[Message]:
    """The chat for `example`, ready for a tokenizer's chat template."""
    return [{"role": "user", "content": build_prompt(example)}]


# ---------------------------------------------------------------------------
# Pulling SQL out of a reply

# A fenced code block: ``` + optional language tag, then the body up to the
# closing fence. A reply cut off by the token limit may never close its fence,
# so the end of the text also closes a block.
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)

# Where a query starts in a reply with no code block. SELECT anywhere; WITH only
# when it looks like a CTE ("WITH name AS (" or "WITH name(cols) AS ("), so the
# English word "with" in a sentence is not mistaken for SQL.
_QUERY_START = re.compile(
    r"\bSELECT\b|\bWITH\s+(?:RECURSIVE\s+)?\w+\s*(?:\([^)]*\))?\s*AS\s*\(",
    re.IGNORECASE,
)


def _first_statement(sql: str) -> str:
    """Keep the text up to the first semicolon that ends a statement.

    `sqlite3.complete_statement` understands quotes and comments, so a ';'
    inside a string literal such as 'a;b' does not end the statement.
    """
    for i, char in enumerate(sql):
        if char == ";" and sqlite3.complete_statement(sql[: i + 1]):
            return sql[:i]
    return sql


def extract_sql(reply: str) -> str | None:
    """The first SQL statement in `reply`, or None if there is none.

    Order of preference:
    1. the first ```sql block
    2. otherwise the first code block of any kind
    3. otherwise the text from the first SELECT (or CTE) up to a blank line

    Only the first statement is kept, without its semicolon.
    """
    blocks = [(lang.lower(), body) for lang, body in _FENCE.findall(reply) if body.strip()]
    sql_blocks = [body for lang, body in blocks if lang in ("sql", "sqlite")]
    if sql_blocks:
        text = sql_blocks[0]
    elif blocks:
        text = blocks[0][1]
    else:
        match = _QUERY_START.search(reply)
        if match is None:
            return None
        # Prose usually follows a bare query after a blank line.
        text = reply[match.start() :].split("\n\n", 1)[0]
    statement = _first_statement(text).strip()
    return statement or None
