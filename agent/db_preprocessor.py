"""
db_preprocessor.py — Database preprocessor for Bird SQL Agent.

Scans each SQLite database, enumerates column values, and uses an LLM
(governance model, thinking=ON) to compact verbose schema descriptions,
infer foreign keys, and classify columns.

Output: data/enriched_schemas/{db_id}.json
Status:  data/enriched_schemas/_status.json

Usage
-----
    python agent/db_preprocessor.py                  # All databases
    python agent/db_preprocessor.py --db california_schools   # Single
    python agent/db_preprocessor.py --force          # Re-run even if already governed
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_ROOT = _PROJECT_ROOT / "data" / "dev_databases"
_ENRICHED_DIR = _PROJECT_ROOT / "data" / "enriched_schemas"
_STATUS_PATH = _ENRICHED_DIR / "_status.json"

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# LLM helper — direct HTTP with thinking mode (T1 only; replaced by T4)
# ---------------------------------------------------------------------------

def _call_llm_thinking(messages: list[dict[str, Any]], config: Any) -> str:
    """Call the governance LLM with ``thinking.enabled`` and ``reasoning_effort=high``.

    Parameters
    ----------
    messages : list[dict]
        Chat messages in the OpenAI format.
    config : LLMConfig
        Configuration with ``endpoint``, ``api_key``, and ``model`` attributes.

    Returns
    -------
    str
        Content of the assistant's reply message.
    """
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.api_key}",
    }
    resp = httpx.post(
        f"{config.endpoint.rstrip('/')}/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _extract_json(text: str) -> dict[str, Any] | None:
    """Robustly extract a JSON object from LLM response text.

    Tries direct parse, code-fence extraction, and finally a regex for ``{...}``.
    """
    try:
        return json.loads(text)  # type: ignore[no-any-return]
    except json.JSONDecodeError:
        pass

    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        try:
            return json.loads(m.group(1))  # type: ignore[no-any-return]
        except json.JSONDecodeError:
            pass

    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))  # type: ignore[no-any-return]
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Value enumeration (pure SQL, no LLM)
# ---------------------------------------------------------------------------

_NUMERIC_TYPES = frozenset({
    "INTEGER", "INT", "REAL", "FLOAT", "DOUBLE", "NUMERIC", "DECIMAL",
    "NUMBER", "BIGINT", "SMALLINT", "TINYINT", "BOOLEAN", "BOOL",
})


def _is_numeric_type(col_type: str) -> bool:
    """Return True if *col_type* looks numeric."""
    return col_type.upper().strip() in _NUMERIC_TYPES


def _is_blob_type(col_type: str) -> bool:
    """Return True if *col_type* is BLOB (skip enumeration)."""
    return col_type.upper().strip() in {"BLOB", "BINARY"}


def _enumerate_column(
    db_path: str, table: str, column: str, col_type: str
) -> dict[str, Any]:
    """Enumerate distinct values for a single column.

    Returns a dict with keys that may include ``sample_values``,
    ``value_count``, ``min``, ``max``, and ``avg``.
    Returns an empty dict if the column cannot be enumerated.
    """
    result: dict[str, Any] = {}

    if _is_blob_type(col_type):
        return result

    safe_table = f'"{table}"'
    safe_col = f'"{column}"'

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row

        sample_rows = conn.execute(
            f"SELECT DISTINCT {safe_col} FROM {safe_table} "
            f"WHERE {safe_col} IS NOT NULL LIMIT 50"
        ).fetchall()

        if not sample_rows:
            conn.close()
            return result

        sample_values = [r[0] for r in sample_rows]

        total_distinct = conn.execute(
            f"SELECT COUNT(DISTINCT {safe_col}) FROM {safe_table}"
        ).fetchone()[0]

        if total_distinct <= 30:
            result["sample_values"] = sample_values
            result["value_count"] = total_distinct
        elif total_distinct <= 200:
            result["sample_values"] = sample_values[:30]
            result["value_count"] = total_distinct
        else:
            result["sample_values"] = None
            result["value_count"] = total_distinct

        if _is_numeric_type(col_type):
            stats = conn.execute(
                f"SELECT MIN({safe_col}), MAX({safe_col}), AVG({safe_col}) "
                f"FROM {safe_table} WHERE {safe_col} IS NOT NULL"
            ).fetchone()
            if stats[0] is not None:
                result["min"] = stats[0]
                result["max"] = stats[1]
                result["avg"] = stats[2]

        conn.close()

    except Exception:
        pass

    return result


def _get_row_count(db_path: str, table: str) -> int:
    """Return the number of rows in *table*, or 0 on failure."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        cnt = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        conn.close()
        return cnt
    except Exception:
        return 0


def _get_sqlite_columns(db_path: str) -> dict[str, list[str]]:
    """Return ``{table_name: [sqlite_column_name, ...], ...}`` from the database."""
    result: dict[str, list[str]] = {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (table,) in tables:
            cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            result[table] = [c[1] for c in cols]
        conn.close()
    except Exception:
        pass
    return result


def _enumerate_database(
    db_id: str, raw_schema: dict[str, list[dict[str, str]]]
) -> dict[str, Any]:
    """Enumerate column values for every table in *raw_schema*.

    Returns
    -------
    dict
        ``{table_name: {"row_count": int, "columns": [column_dict, ...]}, ...}``
        where each ``column_dict`` has ``name``, ``type``, ``raw_description``,
        ``sample_values``, ``value_count``, and optionally ``min``/``max``/``avg``.
        ``category``, ``short_desc``, and ``is_fk`` are set to ``None``/``False`` placeholders.
    """
    db_file = _DATA_ROOT / db_id / f"{db_id}.sqlite"
    if not db_file.is_file():
        raise FileNotFoundError(f"Database file not found: {db_file}")

    db_path = str(db_file.resolve())
    sqlite_cols = _get_sqlite_columns(db_path)

    enriched: dict[str, Any] = {}

    for table_name, columns in raw_schema.items():
        row_count = _get_row_count(db_path, table_name)
        real_cols = sqlite_cols.get(table_name, [])

        # Map raw columns to real SQLite column names by position.
        # raw_schema entries come from CSV in the same order as the DB columns.
        col_map: dict[str, str] = {}
        for i, col in enumerate(columns):
            display_name = col["column"]
            real_name = real_cols[i] if i < len(real_cols) else display_name
            col_map[display_name] = real_name

        enriched_cols: list[dict[str, Any]] = []

        for col in columns:
            display_name = col["column"]
            col_type = col["type"]
            sql_name = col_map.get(display_name, display_name)

            enum_result = _enumerate_column(db_path, table_name, sql_name, col_type)

            col_entry: dict[str, Any] = {
                "name": display_name,
                "type": col_type,
                "raw_description": col.get("description", ""),
                "sample_values": enum_result.get("sample_values"),
                "value_count": enum_result.get("value_count"),
                "category": None,
                "short_desc": None,
                "is_fk": False,
            }
            for stat_key in ("min", "max", "avg"):
                if stat_key in enum_result:
                    col_entry[stat_key] = enum_result[stat_key]

            enriched_cols.append(col_entry)

        enriched[table_name] = {
            "row_count": row_count,
            "columns": enriched_cols,
        }

    return enriched


# ---------------------------------------------------------------------------
# Status tracking
# ---------------------------------------------------------------------------

def _load_status() -> dict[str, str]:
    """Load the status map from ``_status.json``, returning ``{}`` on any failure."""
    if _STATUS_PATH.is_file():
        try:
            with _STATUS_PATH.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError, ValueError):
            pass
    return {}


def _save_status(status: dict[str, str]) -> None:
    """Persist the status map to ``_status.json``."""
    _ENRICHED_DIR.mkdir(parents=True, exist_ok=True)
    with _STATUS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(status, fh, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Schema compaction (one LLM call per table)
# ---------------------------------------------------------------------------

def _compact_table(
    db_id: str, table_name: str, table_data: dict[str, Any], config: Any,
) -> None:
    """Call the governance LLM to compact column descriptions for one table.

    Mutates *table_data* in place, setting ``short_desc`` and ``category`` on
    each column entry.
    """
    columns = table_data["columns"]

    col_lines: list[str] = []
    for col in columns:
        name = col["name"]
        dtype = col["type"]
        desc = col.get("raw_description", "")

        if len(desc) > 400:
            desc = desc[:397] + "..."

        vc = col.get("value_count")
        sample = col.get("sample_values")

        parts = [f"    - {name} ({dtype})"]
        if desc:
            parts.append(f": {desc}")
        if vc is not None:
            parts.append(f"  | distinct={vc}")
        if sample is not None:
            sample_str = str(sample[:10]) if len(sample) > 10 else str(sample)
            if len(sample_str) > 250:
                sample_str = sample_str[:247] + "..."
            parts.append(f"  | sample={sample_str}")

        col_lines.append("".join(parts))

    cols_text = "\n".join(col_lines)

    prompt = (
        "You are a database expert. For each column in this table, "
        "write a ONE-SENTENCE description in English and classify it.\n\n"
        f"Table: {table_name}\n"
        f"Columns:\n{cols_text}\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "columns": [\n'
        '    {"name": "...", "short_desc": "one sentence", '
        '"category": "categorical|numeric|date|text|pk"},\n'
        "    ...\n"
        "  ]\n"
        "}"
    )

    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

    for attempt in range(2):
        try:
            response = _call_llm_thinking(messages, config)
            parsed = _extract_json(response)
            if parsed and isinstance(parsed.get("columns"), list):
                llm_map = {c["name"]: c for c in parsed["columns"] if isinstance(c, dict)}
                for col in columns:
                    llm_info = llm_map.get(col["name"], {})
                    short = llm_info.get("short_desc", "").strip()
                    cat = llm_info.get("category", "").strip().lower()
                    if short:
                        col["short_desc"] = short
                    if cat:
                        col["category"] = cat
                return
        except Exception:
            pass

        if attempt < 1:
            time.sleep(2)

    print(
        f"  [warn] Schema compaction failed for {db_id}.{table_name} "
        f"after 2 attempts — using raw descriptions",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# FK inference (one LLM call per database)
# ---------------------------------------------------------------------------

def _infer_foreign_keys(
    db_id: str, enriched: dict[str, Any], config: Any,
) -> list[dict[str, str]]:
    """Call the governance LLM to infer foreign key relationships.

    Returns a list of FK dicts (``from_table``, ``from_col``, ``to_table``,
    ``to_col``) and also marks ``is_fk=True`` on enriched column entries.
    """
    table_lines: list[str] = []
    for table_name, table_data in sorted(enriched.items()):
        row_count = table_data["row_count"]
        col_descs: list[str] = []
        for col in table_data["columns"]:
            name = col["name"]
            dtype = col["type"]
            cat = col.get("category") or "text"
            desc = col.get("short_desc") or col.get("raw_description", "")
            desc_short = (desc[:120] + "...") if len(desc) > 120 else desc
            col_descs.append(f"{name} ({dtype}, {cat}): {desc_short}")
        cols_str = "; ".join(col_descs)
        table_lines.append(f"  - {table_name} ({row_count} rows): {cols_str}")

    tables_text = "\n".join(table_lines)

    prompt = (
        "You are a database expert. Identify foreign key relationships "
        "between these tables.\n\n"
        f"Tables:\n{tables_text}\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "foreign_keys": [\n'
        '    {"from_table": "...", "from_col": "...", '
        '"to_table": "...", "to_col": "..."},\n'
        "    ...\n"
        "  ]\n"
        "}\n"
        "If no FK relationships exist, return an empty array. "
        "Only include relationships where column names/types strongly suggest "
        "a foreign key."
    )

    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

    for attempt in range(2):
        try:
            response = _call_llm_thinking(messages, config)
            parsed = _extract_json(response)
            if parsed and isinstance(parsed.get("foreign_keys"), list):
                fks: list[dict[str, str]] = []
                for fk in parsed["foreign_keys"]:
                    if not isinstance(fk, dict):
                        continue
                    from_t = str(fk.get("from_table", ""))
                    from_c = str(fk.get("from_col", ""))
                    to_t = str(fk.get("to_table", ""))
                    to_c = str(fk.get("to_col", ""))
                    if not all([from_t, from_c, to_t, to_c]):
                        continue
                    if from_t in enriched and to_t in enriched:
                        fks.append({
                            "from_table": from_t,
                            "from_col": from_c,
                            "to_table": to_t,
                            "to_col": to_c,
                        })
                        for col in enriched[from_t]["columns"]:
                            if col["name"] == from_c:
                                col["is_fk"] = True

                return fks

        except Exception:
            pass

        if attempt < 1:
            time.sleep(2)

    print(
        f"  [warn] FK inference failed for {db_id} after 2 attempts",
        file=sys.stderr,
    )
    return []


# ---------------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------------

def preprocess_database(db_id: str, config: Any) -> dict[str, Any]:
    """Preprocess a single SQLite database end-to-end.

    Steps
    -----
    1. Load raw schema from ``agent.schema_loader.load_schema()``
    2. Enumerate column values (pure SQL, no LLM)
    3. Schema compaction via LLM (1 call per table, thinking ON)
    4. FK inference via LLM (1 call per database, thinking ON)
    5. Assemble output JSON and save to ``data/enriched_schemas/{db_id}.json``

    Parameters
    ----------
    db_id : str
        Database identifier (e.g. ``"california_schools"``).
    config : LLMConfig
        Governance LLM configuration.

    Returns
    -------
    dict
        The assembled enriched schema dict.

    Raises
    ------
    ValueError
        If no schema is found for *db_id*.
    """
    from agent.schema_loader import load_schema

    raw_schema = load_schema(db_id)
    if not raw_schema:
        raise ValueError(f"No schema found for database '{db_id}'")

    enriched = _enumerate_database(db_id, raw_schema)

    for table_name, table_data in enriched.items():
        try:
            _compact_table(db_id, table_name, table_data, config)
        except Exception as exc:
            print(
                f"  [warn] Schema compaction failed for {db_id}.{table_name}: {exc}",
                file=sys.stderr,
            )

    foreign_keys: list[dict[str, str]] = []
    try:
        foreign_keys = _infer_foreign_keys(db_id, enriched, config)
    except Exception as exc:
        print(f"  [warn] FK inference failed for {db_id}: {exc}", file=sys.stderr)
    output_tables: dict[str, Any] = {}
    for table_name, table_data in enriched.items():
        output_cols: list[dict[str, Any]] = []
        for col in table_data["columns"]:
            entry: dict[str, Any] = {
                "name": col["name"],
                "type": col["type"],
                "category": col.get("category") or "text",
                "short_desc": col.get("short_desc") or col.get("raw_description", ""),
                "sample_values": col.get("sample_values"),
                "value_count": col.get("value_count"),
                "is_fk": col.get("is_fk", False),
            }
            for stat_key in ("min", "max", "avg"):
                if stat_key in col:
                    entry[stat_key] = col[stat_key]
            output_cols.append(entry)
        output_tables[table_name] = {
            "row_count": table_data["row_count"],
            "columns": output_cols,
        }

    output: dict[str, Any] = {
        "db_id": db_id,
        "tables": output_tables,
        "foreign_keys": foreign_keys,
    }

    _ENRICHED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = _ENRICHED_DIR / f"{db_id}.json"
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    status = _load_status()
    status[db_id] = "governed"
    _save_status(status)

    return output


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _available_databases() -> list[str]:
    """Return sorted list of database IDs that exist on disk."""
    from agent.schema_loader import available_databases
    return available_databases()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point for ``python -m agent.db_preprocessor``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Database preprocessor for Bird SQL Agent",
    )
    parser.add_argument(
        "--db",
        help="Process a specific database (default: all)",
        default=None,
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if already governed",
    )
    args = parser.parse_args()

    from config import load_config
    config = load_config()
    if not config.endpoint or not config.api_key:
        print(
            "Error: LLM not configured. Set LLM_ENDPOINT and LLM_API_KEY in .env",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.db:
        db_ids = [args.db]
    else:
        db_ids = _available_databases()

    if not db_ids:
        print("No databases found.")
        return

    status = _load_status()

    for db_id in db_ids:
        current = status.get(db_id, "not_governed")

        if current == "governed" and not args.force:
            print(f"[skip] {db_id} (already governed, use --force to re-run)")
            continue

        print(f"[processing] {db_id} ...")

        status[db_id] = "in_progress"
        _save_status(status)

        try:
            result = preprocess_database(db_id, config)
            table_count = len(result.get("tables", {}))
            fk_count = len(result.get("foreign_keys", []))
            print(f"[done] {db_id}: {table_count} tables, {fk_count} FKs inferred")
        except Exception as exc:
            print(f"[error] {db_id}: {exc}", file=sys.stderr)
            status[db_id] = "not_governed"
            _save_status(status)


if __name__ == "__main__":
    main()
