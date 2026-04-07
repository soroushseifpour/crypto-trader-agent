"""Minimal replica of jesse.helpers used by the project."""


def key(exchange: str, symbol: str) -> str:
    """Return the canonical dict key for an exchange/symbol pair."""
    return f"{exchange}-{symbol}"
