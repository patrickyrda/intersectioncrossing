"""Smoke test: the package can be imported."""

import aim


def test_package_imports() -> None:
    assert aim.__doc__
