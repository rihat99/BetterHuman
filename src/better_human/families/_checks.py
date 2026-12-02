"""Argument checks every family loader runs first, before it reads a file."""

from __future__ import annotations

from better_robot.exceptions import ArgumentError


def check_flags(**flags: object) -> None:
    """Check that every flag is a bool.

    Raises:
        ArgumentError: A flag that is not a bool. The message names the first one.
    """
    for name, value in flags.items():
        if not isinstance(value, bool):
            raise ArgumentError(f"{name} must be bool (True or False), got {value!r}")


__all__ = ["check_flags"]
