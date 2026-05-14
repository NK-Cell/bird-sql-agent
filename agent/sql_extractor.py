"""SQL extraction from LLM responses."""

from __future__ import annotations

import re

__all__ = ["extract_sql", "validate_select"]

_FORBIDDEN_KEYWORDS = [
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "TRUNCATE",
    "REPLACE",
    "PRAGMA",
    "ATTACH",
    "DETACH",
]


def extract_sql(response: str) -> str | None:
    """Extract SQL from an LLM response using multi-strategy extraction.

    Strategy 1 — Markdown code fence (`````sql ... `````).
    Strategy 2 — ``SQL:`` tag (fallback).
    Strategy 3 — Response starts with ``SELECT`` (fallback).

    Returns:
        Extracted SQL string with leading/trailing whitespace stripped
        and trailing ``;`` removed; ``None`` when no SQL is found.
    """
    sql: str | None = None

    # Strategy 1 — code fence
    m = re.search(r"```\w*\n(.*?)\n```", response, re.DOTALL)
    if m:
        sql = m.group(1)

    # Strategy 2 — SQL: tag
    if sql is None:
        m = re.search(r"SQL:\s*(.+?)(?:\n|$)", response, re.DOTALL)
        if m:
            sql = m.group(1)

    # Strategy 3 — starts with SELECT
    if sql is None and re.match(r"^\s*SELECT\b", response, re.IGNORECASE):
        sql = response

    if sql is None:
        return None

    sql = sql.strip()
    if sql.endswith(";"):
        sql = sql[:-1].strip()

    return sql if sql else None


def validate_select(sql: str) -> str | None:
    """Validate that *sql* is a safe ``SELECT`` statement (not DDL/DML).

    Checks that the statement starts with ``SELECT`` (case-insensitive)
    and does *not* begin with a forbidden keyword (``INSERT``, ``UPDATE``,
    ``DELETE``, ``DROP``, ``ALTER``, ``CREATE``, ``TRUNCATE``,
    ``REPLACE``, ``PRAGMA``, ``ATTACH``, ``DETACH``).

    Returns:
        ``None`` when *sql* is a valid ``SELECT`` query,
        an error-message string otherwise.
    """
    if not re.match(r"^\s*SELECT\b", sql, re.IGNORECASE):
        return "仅支持SELECT查询"

    stripped = sql.strip().upper()
    for kw in _FORBIDDEN_KEYWORDS:
        if stripped.startswith(kw):
            return "仅支持SELECT查询"

    return None
