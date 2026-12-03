"""Set-up check: the package installs and imports."""

import execreward


def test_package_imports() -> None:
    assert execreward.__version__ == "0.1.0"
