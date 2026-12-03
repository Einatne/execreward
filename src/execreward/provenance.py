"""Where a result file came from: git commit, config, versions.

Every file a script writes into results/ carries this record, so each number
in the README can be traced to the code and settings that produced it.
"""

from __future__ import annotations

import platform
import sqlite3
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


# Versions recorded with every result; None where a package is not installed.
PACKAGES = ("torch", "transformers", "peft")


def provenance(configs: list[Path]) -> dict[str, Any]:
    """Commit, configs, and the versions of Python, SQLite and the model libraries."""
    status = _git("status", "--porcelain")
    record: dict[str, Any] = {
        "git_commit": _git("rev-parse", "HEAD"),
        # True if the working tree had uncommitted changes: the commit alone
        # does not then reproduce the result.
        "git_dirty": None if status is None else bool(status),
        "configs": [str(p) for p in configs],
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "packages": {name: _version(name) for name in PACKAGES},
    }
    return record
