"""Expected failures surfaced by the CLI."""

from typing import Never


class BenchError(Exception):
    """A problem the caller can fix: bad arguments, shapes, or files."""


def assert_never(value: Never) -> Never:
    """Fail when a union gains a variant that no branch handles."""
    raise BenchError(f"unhandled variant: {value!r}")
