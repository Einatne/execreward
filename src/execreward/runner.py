"""Run one SQL query safely on a fresh in-memory SQLite database.

Model-written SQL reaches SQLite only through `run_query`. The database is
built by our own code first; then the connection is locked down before the
untrusted text is compiled:

1. Authoriser (`set_authorizer`). While SQLite compiles a statement it asks
   our callback about every action the statement would take. We allow reading
   (`SELECT`, column reads, recursive CTEs) and an allowlist of deterministic
   functions; everything else (writes, schema changes, ATTACH, PRAGMA,
   transactions, `random()`, date('now'), ...) is denied. This is the real
   safety layer: it works on what the statement does, not on how it is spelled.
2. `PRAGMA query_only = ON`: a second, independent lock against writes.
3. One statement only: Python's `execute` refuses "SELECT 1; DROP TABLE t".
4. Progress handler (`set_progress_handler`). SQLite calls it every
   `progress_interval` virtual-machine instructions; we abort once the query
   has used `max_vm_steps` instructions (deterministic across machines) or
   `timeout_s` seconds (backstop). This stops runaway recursive CTEs and huge
   cross joins.
5. Row cap: we fetch at most `max_rows + 1` rows and reject the result if the
   extra row exists.
6. Size limits (`setlimit`): long SQL text and huge strings are refused.

Compile errors and run-time errors are told apart by compiling first with
`EXPLAIN <sql>`, which builds the query's program without running it. The
compile must show at least one SELECT step to the authoriser; statements the
authoriser never sees (such as VACUUM) are refused before they run.
"""

from __future__ import annotations

import contextlib
import re
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from execreward.config import RunnerLimits

Value = int | float | str | bytes | None
Row = tuple[Value, ...]

# Column types the generator uses. SQLite is loosely typed, but declaring them
# gives the model a realistic CREATE TABLE and makes numbers compare as numbers.
SQL_TYPES = frozenset({"INTEGER", "REAL", "TEXT"})

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")

# Functions a query may call. All are deterministic: the same query on the same
# data always gives the same result, so the reward cannot change between runs.
ALLOWED_FUNCTIONS = frozenset(
    {
        # aggregates
        "count", "sum", "total", "avg", "min", "max", "group_concat", "string_agg",
        # null handling and conditionals
        "coalesce", "ifnull", "nullif", "iif", "if",
        # numbers
        "abs", "round", "ceil", "ceiling", "floor", "sqrt", "power", "pow", "mod",
        "exp", "ln", "log", "log2", "log10", "sign",
        # text
        "length", "lower", "upper", "trim", "ltrim", "rtrim", "substr", "substring",
        "replace", "instr", "like", "glob", "printf", "format", "concat", "concat_ws",
        "typeof",
        # window functions
        "row_number", "rank", "dense_rank", "ntile", "lag", "lead", "first_value",
        "last_value", "nth_value", "percent_rank", "cume_dist",
        # planner hints
        "likely", "unlikely", "likelihood",
    }
)  # fmt: skip

_ALLOWED_ACTIONS = frozenset({sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE})

# Largest string or blob a query may build, in bytes.
_MAX_VALUE_LENGTH = 1_000_000


class Status(StrEnum):
    OK = "ok"
    SQL_ERROR = "sql_error"  # does not compile: syntax error, unknown column, ...
    RUNTIME_ERROR = "runtime_error"  # compiles, then fails while running
    FORBIDDEN = "forbidden"  # not a single read-only statement, or too long
    TIMEOUT = "timeout"  # used up the instruction or time budget
    TOO_MANY_ROWS = "too_many_rows"  # result has more than max_rows rows


@dataclass(frozen=True)
class Database:
    """One table: its name, (column name, SQL type) pairs and rows."""

    table: str
    columns: tuple[tuple[str, str], ...]
    rows: tuple[Row, ...]

    def __post_init__(self) -> None:
        names = [self.table] + [name for name, _ in self.columns]
        for name in names:
            if not _IDENTIFIER.match(name):
                raise ValueError(f"bad identifier: {name!r}")
        if len(set(names[1:])) != len(names) - 1:
            raise ValueError("duplicate column names")
        for _, sql_type in self.columns:
            if sql_type not in SQL_TYPES:
                raise ValueError(f"bad SQL type: {sql_type!r}")
        for row in self.rows:
            if len(row) != len(self.columns):
                raise ValueError("row length does not match columns")

    def create_table_sql(self) -> str:
        cols = ", ".join(f"{name} {sql_type}" for name, sql_type in self.columns)
        return f"CREATE TABLE {self.table} ({cols})"


@dataclass(frozen=True)
class QueryResult:
    status: Status
    columns: tuple[str, ...] = ()
    rows: tuple[Row, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is Status.OK


class _Budget:
    """Progress-handler state: aborts the query when a budget is used up."""

    def __init__(self, limits: RunnerLimits) -> None:
        self.limits = limits
        self.steps = 0
        self.deadline = time.monotonic() + limits.timeout_s
        self.exceeded: str | None = None

    def __call__(self) -> int:
        self.steps += self.limits.progress_interval
        if self.steps > self.limits.max_vm_steps:
            self.exceeded = f"more than {self.limits.max_vm_steps} VM instructions"
        elif time.monotonic() > self.deadline:
            self.exceeded = f"more than {self.limits.timeout_s} s"
        return 1 if self.exceeded else 0  # non-zero makes SQLite interrupt the query


class _Guard:
    """Authoriser callback. Records what it saw so we can classify failures."""

    def __init__(self) -> None:
        self.saw_select = False
        self.denied: list[str] = []

    def __call__(
        self, action: int, arg1: str | None, arg2: str | None, db: str | None, src: str | None
    ) -> int:
        if action == sqlite3.SQLITE_SELECT:
            self.saw_select = True
        if action in _ALLOWED_ACTIONS:
            return sqlite3.SQLITE_OK
        # For SQLITE_FUNCTION, arg2 is the function name.
        if action == sqlite3.SQLITE_FUNCTION and arg2 is not None:
            if arg2.lower() in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_OK
            self.denied.append(f"function {arg2}")
        else:
            self.denied.append(f"action {action}")
        return sqlite3.SQLITE_DENY


def _connect(database: Database, limits: RunnerLimits, guard: _Guard) -> sqlite3.Connection:
    """Build the database with trusted code, then lock the connection."""
    con = sqlite3.connect(":memory:")
    con.execute(database.create_table_sql())
    if database.rows:
        marks = ", ".join("?" * len(database.columns))
        con.executemany(f"INSERT INTO {database.table} VALUES ({marks})", database.rows)
    con.commit()
    con.execute("PRAGMA query_only = ON")
    con.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, limits.max_sql_length)
    con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_VALUE_LENGTH)
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    con.set_authorizer(guard)
    return con


def _failure(err: Exception, budget: _Budget, guard: _Guard, compiling: bool) -> QueryResult:
    message = str(err)
    if budget.exceeded is not None:
        return QueryResult(Status.TIMEOUT, error=budget.exceeded)
    if guard.denied:
        return QueryResult(Status.FORBIDDEN, error=f"not allowed: {', '.join(guard.denied)}")
    # ProgrammingError: more than one statement, or a NUL character in the text.
    if isinstance(err, sqlite3.ProgrammingError | ValueError):
        return QueryResult(Status.FORBIDDEN, error=message)
    code = getattr(err, "sqlite_errorcode", None)
    if compiling and code in (sqlite3.SQLITE_AUTH, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_TOOBIG):
        return QueryResult(Status.FORBIDDEN, error=message)
    if compiling:
        return QueryResult(Status.SQL_ERROR, error=message)
    return QueryResult(Status.RUNTIME_ERROR, error=message)


def run_query(database: Database, sql: str, limits: RunnerLimits | None = None) -> QueryResult:
    """Run `sql` on a fresh copy of `database`; never raises for bad SQL."""
    limits = limits or RunnerLimits()
    if len(sql) > limits.max_sql_length:
        return QueryResult(Status.FORBIDDEN, error="query text too long")

    # A fresh in-memory copy of the table, locked before the query is seen.
    guard = _Guard()
    with contextlib.closing(_connect(database, limits, guard)) as con:
        budget = _Budget(limits)
        con.set_progress_handler(budget, limits.progress_interval)
        compiling = True
        try:
            # Compile only. Fails here = the query is not valid read-only SQL.
            con.execute("EXPLAIN " + sql)
            if not guard.saw_select:
                # Compiled without a single SELECT step (e.g. VACUUM): not a query.
                return QueryResult(Status.FORBIDDEN, error="not a SELECT query")
            # Run it, fetching one row past the cap to detect too many rows.
            compiling = False
            cursor = con.execute(sql)
            if cursor.description is None:
                return QueryResult(Status.FORBIDDEN, error="statement returns no rows")
            columns = tuple(d[0] for d in cursor.description)
            rows = cursor.fetchmany(limits.max_rows + 1)
        except (sqlite3.Error, ValueError) as err:
            return _failure(err, budget, guard, compiling)

    if len(rows) > limits.max_rows:
        return QueryResult(Status.TOO_MANY_ROWS, columns=columns, error=f"> {limits.max_rows} rows")
    return QueryResult(Status.OK, columns=columns, rows=tuple(tuple(r) for r in rows))


def run_on_all(
    databases: Sequence[Database], sql: str, limits: RunnerLimits | None = None
) -> tuple[QueryResult, ...]:
    """Run the same query on each sibling database."""
    return tuple(run_query(db, sql, limits) for db in databases)
