"""
enriched.py — Build enriched prompt using value samples and FK hints.

Reads the enriched schema JSON (from ``data/enriched_schemas/{db_id}.json``)
and builds a detailed prompt that includes:

- Compact column descriptions with type, category, and short description
- Value samples for low-cardinality columns (≤ 30 unique values)
- Foreign-key annotations inline and in a dedicated FK section
- Numeric range hints (min / max) for numeric columns
- Per-table row counts

Falls back to ``zero_shot.build_prompt`` when the enriched schema file
does not exist for the requested database.
"""

from __future__ import annotations

import json
import os
from typing import Any

from agent.prompts import zero_shot

_ENRICHED_SCHEMA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "enriched_schemas",
)

_SYSTEM_TEMPLATE = """\
You are a SQL expert. Write a correct SQLite SELECT query to answer the user's question.

Database: {db_id} ({table_count} tables)

{formatted_tables}

{foreign_keys_section}\
Rules:
- Return ONLY the SQL query, nothing else
- Use valid SQLite syntax
- Only generate SELECT queries
- Use appropriate JOINs when needed
"""


def _build_fk_lookup(enriched: dict[str, Any]) -> dict[tuple[str, str], tuple[str, str]]:
    lookup: dict[tuple[str, str], tuple[str, str]] = {}
    for fk in enriched.get("foreign_keys", []):
        key = (fk["from_table"], fk["from_col"])
        lookup[key] = (fk["to_table"], fk["to_col"])
    return lookup


def _format_table(
    table_name: str,
    table_data: dict[str, Any],
    fk_lookup: dict[tuple[str, str], tuple[str, str]],
) -> list[str]:
    lines: list[str] = []

    row_count = table_data.get("row_count", "?")
    lines.append(f"Table: {table_name} ({row_count} rows)")

    for col in table_data.get("columns", []):
        col_name = col.get("name", "")
        col_type = col.get("type", "")
        category = col.get("category", "")
        short_desc = col.get("short_desc", "")
        sample_values = col.get("sample_values")
        value_count = col.get("value_count", 0)

        fk_target = fk_lookup.get((table_name, col_name))
        if fk_target:
            paren = f"{col_type}, FK\u2192{fk_target[0]}.{fk_target[1]}"
        else:
            paren = f"{col_type}, {category}"

        lines.append(f"  {col_name} ({paren}) \u2014 {short_desc}")

        if sample_values and value_count <= 30:
            values_str = ", ".join(str(v) for v in sample_values)
            lines.append(f"    Values: {values_str} ({value_count} total)")

        if category == "numeric" and "min" in col and "max" in col:
            col_min = col["min"]
            col_max = col["max"]
            if col_min is not None and col_max is not None:
                try:
                    lines.append(f"    [min: {float(col_min)}, max: {float(col_max)}]")
                except (ValueError, TypeError):
                    pass

    return lines


def build_prompt(
    db_id: str,
    question: str,
    evidence: str = "",
) -> list[dict[str, str]]:
    """Build an enriched chat prompt for text-to-SQL generation.

    Uses the enriched schema (with value samples and FK hints) when
    available. Falls back to ``zero_shot.build_prompt`` when the
    enriched schema file does not exist.

    Parameters
    ----------
    db_id : str
        Identifier of the target database (used to look up its schema).
    question : str
        The natural-language question to translate into SQL.
    evidence : str, optional
        Optional evidence / hint text to help the model answer.

    Returns
    -------
    list[dict[str, str]]
        A two-message chat prompt:
        ``[{"role": "system", "content": ...}, {"role": "user", "content": ...}]``
    """
    enriched_path = os.path.join(_ENRICHED_SCHEMA_DIR, f"{db_id}.json")

    if not os.path.exists(enriched_path):
        return zero_shot.build_prompt(db_id, question, evidence)

    with open(enriched_path, "r", encoding="utf-8") as f:
        enriched: dict[str, Any] = json.load(f)

    fk_lookup = _build_fk_lookup(enriched)
    tables: dict[str, Any] = enriched.get("tables", {})
    table_count = len(tables)

    all_lines: list[str] = []
    for table_name in tables:
        all_lines.extend(_format_table(table_name, tables[table_name], fk_lookup))
    formatted_tables = "\n".join(all_lines)

    foreign_keys: list[dict[str, str]] = enriched.get("foreign_keys", [])
    if foreign_keys:
        fk_lines = [
            f"  {fk['from_table']}.{fk['from_col']} \u2192 {fk['to_table']}.{fk['to_col']}"
            for fk in foreign_keys
        ]
        foreign_keys_section = "Foreign Keys:\n" + "\n".join(fk_lines) + "\n\n"
    else:
        foreign_keys_section = ""

    system_content = _SYSTEM_TEMPLATE.format(
        db_id=db_id,
        table_count=table_count,
        formatted_tables=formatted_tables,
        foreign_keys_section=foreign_keys_section,
    )

    user_content = question
    if evidence:
        user_content += f"\n\nAdditional context: {evidence}"

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
