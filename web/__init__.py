"""Speech Mirror web application package."""

from __future__ import annotations

__all__ = ["main"]


def main() -> None:
    from web.app import main as _main

    _main()
