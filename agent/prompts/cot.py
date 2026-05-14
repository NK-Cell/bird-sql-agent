"""
cot.py — Chain-of-Thought prompt builder for step-by-step SQL generation.

Uses the same schema loader as zero_shot.py but appends explicit
reasoning instructions that guide the LLM through a structured
thought process before producing the final SQL query.
"""

from __future__ import annotations

from agent.schema_loader import format_schema_for_prompt

# ---------------------------------------------------------------------------
# CoT reasoning instructions
# ---------------------------------------------------------------------------

_COT_INSTRUCTIONS = """Think step by step:
1. Identify which tables are relevant to the question
2. Identify which columns are needed
3. Determine JOIN conditions if multiple tables are involved
4. Determine WHERE conditions based on the question
5. Determine if aggregation (COUNT, SUM, AVG) or GROUP BY is needed
6. Write the final SQL query

Format your response as:
Reasoning: <step-by-step reasoning>
SQL: <the final SQL query>"""


def build_prompt(
    db_id: str,
    question: str,
    evidence: str = "",
) -> list[dict[str, str]]:
    """Build a CoT prompt for SQL generation.

    Parameters
    ----------
    db_id : str
        BIRD database identifier.
    question : str
        Natural-language question to translate into SQL.
    evidence : str, optional
        Optional evidence / hint text provided by BIRD.

    Returns
    -------
    list[dict[str, str]]
        ``[system_message, user_message]``  — each dict has keys
        ``"role"`` and ``"content"``.
    """
    schema_text = format_schema_for_prompt(db_id)

    system_content = f"{schema_text}\n\n{_COT_INSTRUCTIONS}"

    if evidence:
        user_content = (
            f"Use the evidence above to answer the following question.\n"
            f"Question: {question}\n"
            f"Evidence: {evidence}"
        )
    else:
        user_content = f"Question: {question}"

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
