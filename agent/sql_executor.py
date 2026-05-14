"""
sql_executor.py — Execute SELECT SQL against BIRD SQLite databases safely.

Functions
---------
execute_sql(db_id, sql) -> (list[dict] | None, str | None)
    Run a validated SELECT query against a read-only SQLite database.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

from agent.sql_extractor import validate_select

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_ROOT = _PROJECT_ROOT / "data" / "dev_databases"

_BLACKLIST_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|PRAGMA|ATTACH|DETACH)\b",
    re.IGNORECASE,
)

_HAS_LIMIT_RE = re.compile(r"\bLIMIT\b", re.IGNORECASE)

_MAX_ROWS = 1000
_TIMEOUT_MS = 30000


def execute_sql(db_id: str, sql: str) -> tuple[list[dict] | None, str | None]:
    """Execute a SELECT query against a read-only SQLite database.

    Parameters
    ----------
    db_id : str
        Database identifier (subdirectory name under ``data/dev_databases/``).
    sql : str
        The SQL query string (must be a single SELECT statement).

    Returns
    -------
    tuple[list[dict] | None, str | None]
        ``(rows, None)`` on success where each row is ``{column: value, ...}``.
        ``(None, error_message)`` on failure.
    """
    stripped = sql.strip()

    # --- 1. Pre-check: no multiple statements ---
    if stripped.count(";") > 1:
        return None, "仅支持单条SQL语句"

    # --- 2. validate_select from sql_extractor ---
    err = validate_select(stripped)
    if err is not None:
        return None, err

    # --- 3. Regex blacklist (defence-in-depth) ---
    if _BLACKLIST_KEYWORDS.search(stripped):
        return None, "仅支持SELECT查询"

    # --- 4. Resolve database path ---
    db_path = _DATA_ROOT / db_id / f"{db_id}.sqlite"
    if not db_path.is_file():
        return None, f"Database not found: {db_id}"

    # --- 5. Enforce row limit ---
    final_sql = stripped
    if not _HAS_LIMIT_RE.search(stripped):
        final_sql = f"{stripped.rstrip(';')} LIMIT {_MAX_ROWS}"

    # --- 6. Execute with safety controls ---
    try:
        uri = f"file:{os.fspath(db_path)}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout={_TIMEOUT_MS}")

        cursor = conn.execute(final_sql)

        columns = [desc[0] for desc in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchmany(_MAX_ROWS + 1)]

        conn.close()

        return rows, None

    except FileNotFoundError:
        return None, f"Database not found: {db_id}"
    except sqlite3.Error as exc:
        return None, str(exc)
