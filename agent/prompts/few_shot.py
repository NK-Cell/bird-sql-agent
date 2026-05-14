"""
few_shot.py — Build few-shot prompt for text-to-SQL generation.

Loads 2 in-domain examples from the BIRD mini-dev dataset (same ``db_id``)
and includes them in the user message as question–SQL pairs before the
actual question.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.schema_loader import format_schema_for_prompt

_SYSTEM_TEMPLATE = """\
You are a SQL expert. Given a database schema, generate a correct SQLite SELECT query to answer the user's question.

Database: {db_id}

Schema:
{formatted_schema}

Rules:
- Return ONLY the SQL query, nothing else
- Use valid SQLite syntax
- Only generate SELECT queries
- Use appropriate JOINs when needed
- If the question cannot be answered, return "UNANSWERABLE\""""  # noqa: E501

_DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "mini_dev_sqlite.json"


def _load_examples(db_id: str) -> list[dict[str, Any]]:
    """Load up to 2 in-domain examples from the mini-dev dataset.

    Prefers a mix of 1 moderate + 1 simple difficulty.  Falls back to the
    first 2 records when the preferred difficulty combination is unavailable.
    Returns an empty list when the data file is missing or the *db_id* has no
    records.
    """
    try:
        with open(_DATA_PATH, "r", encoding="utf-8") as fh:
            all_records: list[dict[str, Any]] = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return []

    same_db = [r for r in all_records if r.get("db_id") == db_id]

    if len(same_db) < 2:
        return same_db

    # Prefer 1 moderate + 1 simple
    moderate = [r for r in same_db if r.get("difficulty") == "moderate"]
    simple = [r for r in same_db if r.get("difficulty") == "simple"]

    if moderate and simple:
        return [moderate[0], simple[0]]

    return same_db[:2]


def build_prompt(db_id: str, question: str, evidence: str = "") -> list[dict[str, str]]:
    """Build a few-shot chat prompt with 2 in-domain examples.

    Parameters
    ----------
    db_id : str
        Identifier of the target database (used to look up schema and
        in-domain examples).
    question : str
        The natural-language question to translate into SQL.
    evidence : str, optional
        Optional evidence / hint text to help answer the question.

    Returns
    -------
    list[dict[str, str]]
        A two-message chat prompt:
        ``[{"role": "system", "content": ...}, {"role": "user", "content": ...}]``
    """
    formatted_schema = format_schema_for_prompt(db_id)

    system_content = _SYSTEM_TEMPLATE.format(
        db_id=db_id,
        formatted_schema=formatted_schema,
    )

    examples = _load_examples(db_id)

    user_parts: list[str] = []
    for ex in examples:
        user_parts.append(f"Question: {ex['question']}")
        user_parts.append(f"Evidence: {ex.get('evidence', '')}")
        user_parts.append(f"SQL: {ex['SQL']}")
        user_parts.append("")

    if examples:
        user_parts.append("Now answer:")

    user_parts.append(f"Question: {question}")
    user_parts.append(f"Evidence: {evidence if evidence else ''}")

    user_content = "\n".join(user_parts)

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
