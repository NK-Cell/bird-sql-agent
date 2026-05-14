"""
zero_shot.py — Build zero-shot prompt for text-to-SQL generation.

Injects the database schema (via schema_loader) and optional evidence
into a system/user message pair suitable for an LLM chat-completion call.
"""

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


def build_prompt(db_id: str, question: str, evidence: str = "") -> list[dict]:
    """Build a zero-shot chat prompt for text-to-SQL generation.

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
    list[dict]
        A two-message chat prompt:
        ``[{"role": "system", "content": ...}, {"role": "user", "content": ...}]``
    """
    formatted_schema = format_schema_for_prompt(db_id)

    system_content = _SYSTEM_TEMPLATE.format(
        db_id=db_id,
        formatted_schema=formatted_schema,
    )

    user_content = question
    if evidence:
        user_content += f"\n\nAdditional context: {evidence}"

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
