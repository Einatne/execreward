"""Table themes: the columns, types, value ranges and wording the generator draws from.

A theme is a fixed description of one kind of table (orders, employees, ...).
The generator samples many databases from each theme; sibling databases share
the theme's columns and value vocabularies but get different rows.

Every column has one of three roles:

- KEY: identifies a row (an ID or a name). Never NULL, unique within a table.
  Questions that return rows ("which products ...?") return the key.
- CATEGORY: text drawn from a small vocabulary ("status" in shipped, pending,
  ...). Used in WHERE filters and, if never NULL, in GROUP BY.
- NUMBER: an integer or a decimal drawn uniformly from a range. Used in
  comparisons, aggregates, ordering.

Nullable columns get NULLs at the rate set in configs/data.toml. GROUP BY
columns are never NULL, so "for each department" has one clear answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    KEY = "key"
    CATEGORY = "category"
    NUMBER = "number"


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    role: Role
    sql_type: str  # INTEGER, REAL or TEXT
    phrase: str  # how a question names the column: "amount", "delay in minutes"
    nullable: bool = False
    values: tuple[str, ...] = ()  # CATEGORY vocabulary, or TEXT KEY name pool
    low: float = 0.0  # NUMBER range, or INTEGER KEY range (inclusive)
    high: float = 0.0
    decimals: int = 0  # NUMBER only: 0 for INTEGER, 1-2 for REAL

    def __post_init__(self) -> None:
        # Names and SQL types are checked by runner.Database, which every theme becomes.
        if self.role is Role.KEY and self.nullable:
            raise ValueError(f"{self.name}: a key column cannot be nullable")
        if self.role is Role.CATEGORY and (self.sql_type != "TEXT" or len(self.values) < 3):
            raise ValueError(f"{self.name}: a category needs TEXT and at least 3 values")
        if self.role is Role.NUMBER:
            if self.sql_type not in ("INTEGER", "REAL") or not self.low < self.high:
                raise ValueError(f"{self.name}: a number needs a numeric type and low < high")
            if (self.sql_type == "INTEGER") != (self.decimals == 0):
                raise ValueError(f"{self.name}: INTEGER columns have 0 decimals, REAL ones more")
        if self.role is Role.KEY and self.sql_type == "TEXT" and not self.values:
            raise ValueError(f"{self.name}: a text key needs a name pool")
        if len(set(self.values)) != len(self.values):
            raise ValueError(f"{self.name}: repeated values")
        # Values are written into gold SQL as 'literals'; a quote would break that.
        if any("'" in v for v in self.values):
            raise ValueError(f"{self.name}: values must not contain a single quote")


@dataclass(frozen=True)
class Theme:
    table: str
    entity: str  # singular noun: "order"
    entities: str  # plural noun: "orders"
    columns: tuple[ColumnSpec, ...]

    def __post_init__(self) -> None:
        roles = [c.role for c in self.columns]
        if roles.count(Role.KEY) != 1 or roles[0] is not Role.KEY:
            raise ValueError(f"{self.table}: exactly one key column, and it comes first")
        if not self.group_columns:
            raise ValueError(f"{self.table}: needs a non-nullable category for GROUP BY")
        if len(self.numbers) < 2 or not any(c.nullable for c in self.numbers):
            raise ValueError(f"{self.table}: needs 2+ number columns, at least one nullable")

    @property
    def key(self) -> ColumnSpec:
        return self.columns[0]

    @property
    def categories(self) -> tuple[ColumnSpec, ...]:
        return tuple(c for c in self.columns if c.role is Role.CATEGORY)

    @property
    def group_columns(self) -> tuple[ColumnSpec, ...]:
        return tuple(c for c in self.categories if not c.nullable)

    @property
    def numbers(self) -> tuple[ColumnSpec, ...]:
        return tuple(c for c in self.columns if c.role is Role.NUMBER)

    def sql_columns(self) -> tuple[tuple[str, str], ...]:
        """(name, SQL type) pairs, the form `runner.Database` takes."""
        return tuple((c.name, c.sql_type) for c in self.columns)


PEOPLE = (
    "Alice", "Ben", "Chloe", "Daniel", "Emma", "Farah", "George", "Hana", "Ivan", "Julia",
    "Kofi", "Lena", "Marco", "Nina", "Omar", "Priya", "Quinn", "Rosa", "Sami", "Tara",
    "Umar", "Vera", "Will", "Xena", "Yusuf", "Zoe", "Aaron", "Bella", "Carlos", "Dina",
    "Elias", "Fiona", "Gabriel", "Helen", "Isaac", "Jade", "Karim", "Lucia", "Milo", "Noor",
)  # fmt: skip

PRODUCTS = (
    "kettle", "toaster", "blender", "lamp", "desk", "chair", "sofa", "rug", "mirror", "clock",
    "speaker", "headphones", "keyboard", "mouse", "monitor", "router", "camera", "tripod",
    "backpack", "umbrella", "jacket", "scarf", "gloves", "boots", "sandals", "wallet", "belt",
    "notebook", "pen", "stapler", "puzzle", "kite", "drone", "robot", "teapot", "mug", "plate",
    "bowl", "pan", "knife",
)  # fmt: skip

THEMES: tuple[Theme, ...] = (
    Theme(
        table="orders",
        entity="order",
        entities="orders",
        columns=(
            ColumnSpec("order_id", Role.KEY, "INTEGER", "order ID", low=1000, high=9999),
            ColumnSpec("status", Role.CATEGORY, "TEXT", "status",
                       values=("pending", "shipped", "delivered", "cancelled", "returned")),
            ColumnSpec("channel", Role.CATEGORY, "TEXT", "sales channel", nullable=True,
                       values=("web", "store", "phone", "app")),
            ColumnSpec("amount", Role.NUMBER, "REAL", "amount", nullable=True,
                       low=5, high=500, decimals=2),
            ColumnSpec("quantity", Role.NUMBER, "INTEGER", "quantity", low=1, high=20),
        ),
    ),
    Theme(
        table="employees",
        entity="employee",
        entities="employees",
        columns=(
            ColumnSpec("name", Role.KEY, "TEXT", "name", values=PEOPLE),
            ColumnSpec("department", Role.CATEGORY, "TEXT", "department",
                       values=("sales", "engineering", "finance", "marketing", "support")),
            ColumnSpec("city", Role.CATEGORY, "TEXT", "city", nullable=True,
                       values=("London", "Paris", "Berlin", "Madrid", "Rome")),
            ColumnSpec("salary", Role.NUMBER, "INTEGER", "salary", nullable=True,
                       low=30000, high=150000),
            ColumnSpec("years", Role.NUMBER, "INTEGER", "years of service", low=0, high=30),
        ),
    ),
    Theme(
        table="products",
        entity="product",
        entities="products",
        columns=(
            ColumnSpec("name", Role.KEY, "TEXT", "name", values=PRODUCTS),
            ColumnSpec("category", Role.CATEGORY, "TEXT", "category",
                       values=("electronics", "kitchen", "garden", "toys", "office")),
            ColumnSpec("brand", Role.CATEGORY, "TEXT", "brand", nullable=True,
                       values=("Acme", "Globex", "Initech", "Umbra")),
            ColumnSpec("price", Role.NUMBER, "REAL", "price", nullable=True,
                       low=1, high=300, decimals=2),
            ColumnSpec("stock", Role.NUMBER, "INTEGER", "stock", low=0, high=500),
            ColumnSpec("rating", Role.NUMBER, "REAL", "rating", nullable=True,
                       low=1, high=5, decimals=1),
        ),
    ),
    Theme(
        table="students",
        entity="student",
        entities="students",
        columns=(
            ColumnSpec("name", Role.KEY, "TEXT", "name", values=PEOPLE),
            ColumnSpec("major", Role.CATEGORY, "TEXT", "major",
                       values=("math", "physics", "history", "biology", "economics")),
            ColumnSpec("campus", Role.CATEGORY, "TEXT", "campus", nullable=True,
                       values=("north", "south", "east")),
            ColumnSpec("score", Role.NUMBER, "REAL", "score", nullable=True,
                       low=0, high=100, decimals=1),
            ColumnSpec("age", Role.NUMBER, "INTEGER", "age", low=18, high=30),
        ),
    ),
    Theme(
        table="flights",
        entity="flight",
        entities="flights",
        columns=(
            ColumnSpec("flight_id", Role.KEY, "INTEGER", "flight ID", low=100, high=999),
            ColumnSpec("airline", Role.CATEGORY, "TEXT", "airline",
                       values=("Skyways", "Aerolux", "Nordair", "Sunjet", "Bluewing")),
            ColumnSpec("origin", Role.CATEGORY, "TEXT", "origin airport", nullable=True,
                       values=("LHR", "CDG", "FRA", "MAD", "FCO")),
            ColumnSpec("distance", Role.NUMBER, "INTEGER", "distance", low=200, high=5000),
            ColumnSpec("delay_minutes", Role.NUMBER, "INTEGER", "delay in minutes",
                       nullable=True, low=0, high=180),
        ),
    ),
)  # fmt: skip
