"""
schema_loader.py — Parse BIRD database schema descriptions into structured dicts and LLM-ready text.

Functions
---------
load_schema(db_id: str) -> dict
    Load all CSV column descriptions for a database.
load_column_meanings(db_id: str) -> dict
    Load column_meaning.json if present (graceful fallback).
format_schema_for_prompt(db_id: str) -> str
    Combine schema + meanings into a readable text block for LLM prompts.

Usage
-----
    python agent/schema_loader.py --test          # verify against all 11 databases
    python agent/schema_loader.py --test --db california_schools   # single database
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Resolve project root (this file lives at agent/schema_loader.py)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_ROOT = _PROJECT_ROOT / "data" / "dev_databases"

# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def _db_path(db_id: str) -> Path:
    """Return the path to a database's directory under dev_databases."""
    return _DATA_ROOT / db_id


def _description_dir(db_id: str) -> Path:
    """Return the database_description/ subdirectory for *db_id*."""
    return _db_path(db_id) / "database_description"


def available_databases() -> list[str]:
    """Return sorted list of database IDs found on disk."""
    if not _DATA_ROOT.exists():
        return []
    return sorted(
        d.name
        for d in _DATA_ROOT.iterdir()
        if d.is_dir() and (d / "database_description").is_dir()
    )


def load_schema(db_id: str) -> dict[str, list[dict[str, str]]]:
    """Parse all CSV column-description files for *db_id*.

    Returns
    -------
    dict
        ``{table_name: [{"column": str, "type": str, "description": str}, ...]}``
    """
    desc_dir = _description_dir(db_id)
    if not desc_dir.is_dir():
        return {}

    tables: dict[str, list[dict[str, str]]] = {}

    csv_files = sorted(desc_dir.glob("*.csv"))
    if not csv_files:
        return {}

    for csv_path in csv_files:
        table_name = csv_path.stem
        columns: list[dict[str, str]] = []

        try:
            # Try UTF-8 first, fall back to common Windows encodings
            raw = csv_path.read_bytes()
            for enc in ("utf-8-sig", "utf-8", "windows-1252", "latin-1"):
                try:
                    text = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                text = raw.decode("utf-8", errors="replace")

            reader = csv.DictReader(text.splitlines())

            col_name_key = _pick_header_key(reader.fieldnames, ["column_name", "Column Name"])
            col_orig_key = _pick_header_key(reader.fieldnames, ["original_column_name", "original column name"])
            col_desc_key = _pick_header_key(reader.fieldnames, ["column_description", "description", "Column Description"])
            col_type_key = _pick_header_key(reader.fieldnames, ["data_format", "type", "data type", "Data Format"])
            col_val_key = _pick_header_key(reader.fieldnames, ["value_description", "Value Description"])

            for row in reader:
                column = _cell(row, col_name_key) or _cell(row, col_orig_key) or ""
                if not column:
                    continue

                col_type = _cell(row, col_type_key) or ""
                col_desc = _cell(row, col_desc_key) or ""

                if col_val_key and col_val_key in row:
                    val_desc = _cell(row, col_val_key)
                    if val_desc:
                        if col_desc:
                            col_desc += "; " + val_desc
                        else:
                            col_desc = val_desc

                columns.append({
                    "column": column.strip(),
                    "type": col_type.strip(),
                    "description": col_desc.strip(),
                })

        except Exception as exc:
            print(f"  [warn] Skipping {csv_path.name}: {exc}", file=sys.stderr)
            continue

        if columns:
            tables[table_name] = columns

    return tables


def load_column_meanings(db_id: str) -> dict[str, dict[str, str]]:
    """Load ``column_meaning.json`` for *db_id* if it exists.

    Returns
    -------
    dict
        ``{table_name: {col_name: meaning, ...}, ...}``  or ``{}`` if absent.
    """
    json_path = _description_dir(db_id) / "column_meaning.json"
    if not json_path.is_file():
        return {}
    try:
        with json_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  [warn] Failed to parse {json_path.name}: {exc}", file=sys.stderr)
        return {}


def format_schema_for_prompt(db_id: str) -> str:
    """Build a human-readable schema block suitable for an LLM prompt.

    Combines ``load_schema()`` with ``load_column_meanings()``.
    """
    tables = load_schema(db_id)
    if not tables:
        return ""

    meanings = load_column_meanings(db_id)

    lines: list[str] = []
    for table_name in sorted(tables):
        lines.append(f"Table: {table_name}")
        lines.append("  Columns:")
        for col in tables[table_name]:
            col_name = col["column"]
            col_type = col["type"]
            col_desc = col["description"]

            tbl_meaning = meanings.get(table_name, {})
            if col_name in tbl_meaning:
                extra = tbl_meaning[col_name]
                if col_desc:
                    col_desc += f" ({extra})"
                else:
                    col_desc = extra

            if col_type:
                col_repr = f"      - {col_name} ({col_type})"
            else:
                col_repr = f"      - {col_name}"

            if col_desc:
                col_repr += f": {col_desc}"

            lines.append(col_repr)
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pick_header_key(fieldnames: list[str] | None, candidates: list[str]) -> str | None:
    """Return the first *candidate* header present in *fieldnames* (case-insensitive)."""
    if not fieldnames:
        return None
    lower_fns = {fn.strip().lower(): fn for fn in fieldnames}
    for cand in candidates:
        key = cand.strip().lower()
        if key in lower_fns:
            return lower_fns[key]
    return None


def _cell(row: dict[str, str], key: str | None) -> str:
    """Safely extract a cell value, stripping whitespace."""
    if key is None:
        return ""
    val = row.get(key, "")
    if val is None:
        return ""
    return val.strip()


# ---------------------------------------------------------------------------
# CLI (--test)
# ---------------------------------------------------------------------------

def _run_test(db_ids: list[str] | None = None) -> None:
    """Run verification: load schema + format for each database, print summary."""
    if db_ids:
        dbs = db_ids
    else:
        dbs = available_databases()

    if not dbs:
        print("No databases found under", _DATA_ROOT)
        sys.exit(1)

    print(f"Verifying schema_loader against {len(dbs)} database(s)...\n")
    print(f"{'Database':<28} {'Tables':>6} {'Columns':>8} {'Prompt chars':>12}")
    print("-" * 58)

    total_tables = 0
    total_columns = 0
    total_chars = 0
    errors = []

    for db_id in dbs:
        try:
            tables = load_schema(db_id)
            table_count = len(tables)
            column_count = sum(len(cols) for cols in tables.values())

            prompt = format_schema_for_prompt(db_id)
            char_count = len(prompt)

            total_tables += table_count
            total_columns += column_count
            total_chars += char_count

            print(f"{db_id:<28} {table_count:>6} {column_count:>8} {char_count:>12,}")
        except Exception as exc:
            errors.append((db_id, str(exc)))
            print(f"{db_id:<28}  ** ERROR: {exc}")

    print("-" * 58)
    print(f"{'TOTAL':<28} {total_tables:>6} {total_columns:>8} {total_chars:>12,}")

    if errors:
        print(f"\n{len(errors)} database(s) had errors:")
        for db_id, msg in errors:
            print(f"  - {db_id}: {msg}")
        sys.exit(1)

    # Show a sample preview for the first database
    if dbs:
        sample = dbs[0]
        print(f"\n--- Schema preview for '{sample}' ---\n")
        print(format_schema_for_prompt(sample))

    print("\nAll databases passed ✓")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="BIRD schema loader utilities")
    parser.add_argument("--test", action="store_true", help="Run verification against databases")
    parser.add_argument("--db", nargs="+", help="Restrict --test to specific db_id(s)")
    args = parser.parse_args()

    if args.test:
        _run_test(args.db)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
