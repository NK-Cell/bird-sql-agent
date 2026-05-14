"""
retry_handler.py — Orchestrate text-to-SQL generation with single automatic retry.

Provides ``generate_and_execute`` which:
1. Dispatches to the appropriate prompt builder based on *strategy*
2. Calls the LLM to generate SQL
3. Executes the SQL against the database
4. On execution failure, performs a **single** retry with error feedback
"""

from __future__ import annotations

import importlib
import time
from typing import Any

from agent.sql_extractor import extract_sql
from agent.sql_executor import execute_sql

__all__ = ["generate_and_execute"]

PROMPT_BUILDERS: dict[str, str] = {
    "zero_shot": "agent.prompts.zero_shot",
    "few_shot": "agent.prompts.few_shot",
    "cot": "agent.prompts.cot",
    "enriched": "agent.prompts.enriched",
}


def generate_and_execute(
    db_id: str,
    question: str,
    evidence: str,
    strategy: str,
    llm_client: Any,
    num_candidates: int = 1,
    thinking: bool = False,
    reasoning_effort: str = "high",
) -> dict[str, Any]:
    """Generate and execute SQL, with optional multi-candidate voting.

    When ``num_candidates == 1`` (default), follows the original flow:
    generate SQL → execute → single automatic retry on failure.

    When ``num_candidates > 1``, generates N candidate SQLs in parallel
    (separate LLM calls), executes all, and picks the best result.
    Self-correction (retry) is skipped in multi-candidate mode.

    Parameters
    ----------
    db_id : str
        Target database identifier.
    question : str
        Natural-language question to translate into SQL.
    evidence : str
        Optional evidence / hint text (may be an empty string).
    strategy : str
        Prompting strategy — one of ``"zero_shot"``, ``"few_shot"``,
        ``"cot"``, or ``"enriched"``.
    llm_client : LLMClient
        An instance of ``agent.llm_client.LLMClient`` (or any duck-typed
        equivalent with a ``chat(messages) -> str`` method).
    num_candidates : int, optional
        Number of candidate SQLs to generate (default ``1``).
        When ``> 1``, uses multi-candidate voting without self-correction.
    thinking : bool, optional
        Enable thinking/reasoning mode (default ``False``).
    reasoning_effort : str, optional
        Reasoning effort level when *thinking* is enabled (default ``"high"``).

    Returns
    -------
    dict[str, Any]
        A dictionary with the following keys:

        ==========  ==================  =====================================
        Key         Type                Description
        ==========  ==================  =====================================
        ``sql``     ``str | None``      The SQL that was executed (or ``None``
                                        when extraction failed in both rounds).
        ``rows``    ``list[dict] | None``  Query result rows as a list of
                                        column→value mappings (``None`` when
                                        execution failed or no SQL was found).
        ``error``   ``str | None``      Human-readable error message (``None``
                                        on success).
        ``retried`` ``bool``            ``True`` when a retry was attempted.
        ``raw_response`` ``str``        Full LLM response text.
        ``reasoning_content`` ``str | None``
                                        Reasoning/thinking content (if
                                        thinking was enabled).
        ``gen_time_ms`` ``int``         Generation time in milliseconds.
        ``retry_raw_response`` ``str | None``
                                        Retry LLM response text (``None``
                                        when no retry occurred).
        ``retry_time_ms`` ``int | None``
                                        Retry generation time in milliseconds
                                        (``None`` when no retry occurred).
        ``candidate_index`` ``int``     Index of the winning candidate
                                        (``-1`` when all candidates failed).
        ``all_candidates`` ``list[dict]``
                                        Full list of candidate results when
                                        ``num_candidates > 1``, else ``[]``.
        ==========  ==================  =====================================

    Raises
    ------
    ValueError
        If *strategy* is not one of the recognised values.
    RuntimeError
        Propagated from ``llm_client.chat()`` when the LLM call fails.
    """
    module_name = PROMPT_BUILDERS.get(strategy)
    if module_name is None:
        raise ValueError(
            f"Unknown strategy {strategy!r}. "
            f"Expected one of {set(PROMPT_BUILDERS)}"
        )

    builder = importlib.import_module(module_name)
    messages: list[dict[str, str]] = builder.build_prompt(
        db_id, question, evidence
    )

    if num_candidates == 1:
        # ---- Single-candidate flow (original behaviour + self-correction) ----
        t0 = time.time()
        response, reasoning = llm_client.chat(
            messages, thinking=thinking, reasoning_effort=reasoning_effort
        )
        gen_time_ms = int((time.time() - t0) * 1000)
        sql: str | None = extract_sql(response)

        if sql is None:
            return {
                "sql": None,
                "rows": None,
                "error": "No SQL found in response",
                "retried": False,
                "raw_response": response,
                "reasoning_content": reasoning,
                "gen_time_ms": gen_time_ms,
                "retry_raw_response": None,
                "retry_time_ms": None,
                "candidate_index": 0,
                "all_candidates": [],
            }

        rows: list[dict[str, Any]] | None
        error: str | None
        rows, error = execute_sql(db_id, sql)

        if rows is not None:
            return {
                "sql": sql,
                "rows": rows,
                "error": None,
                "retried": False,
                "raw_response": response,
                "reasoning_content": reasoning,
                "gen_time_ms": gen_time_ms,
                "retry_raw_response": None,
                "retry_time_ms": None,
                "candidate_index": 0,
                "all_candidates": [],
            }

        # Single retry with error feedback
        fix_messages: list[dict[str, str]] = list(messages)
        fix_messages.append({"role": "assistant", "content": response})
        fix_messages.append({
            "role": "user",
            "content": (
                f"The SQL execution failed with error: {error}\n"
                "Fix the error and return the corrected SQL only."
            ),
        })

        t1 = time.time()
        fix_response, fix_reasoning = llm_client.chat(fix_messages, thinking=False)
        retry_time_ms = int((time.time() - t1) * 1000)
        sql2: str | None = extract_sql(fix_response)

        if sql2 is None:
            return {
                "sql": None,
                "rows": None,
                "error": "No SQL found in response after retry",
                "retried": True,
                "raw_response": response,
                "reasoning_content": reasoning,
                "gen_time_ms": gen_time_ms,
                "retry_raw_response": fix_response,
                "retry_time_ms": retry_time_ms,
                "candidate_index": 0,
                "all_candidates": [],
            }

        rows2, error2 = execute_sql(db_id, sql2)

        return {
            "sql": sql2,
            "rows": rows2,
            "error": error2,
            "retried": True,
            "raw_response": response,
            "reasoning_content": reasoning,
            "gen_time_ms": gen_time_ms,
            "retry_raw_response": fix_response,
            "retry_time_ms": retry_time_ms,
            "candidate_index": 0,
            "all_candidates": [],
        }

    # ---- Multi-candidate flow (no self-correction — too slow) ----
    candidates: list[dict[str, Any]] = []
    for i in range(num_candidates):
        t0 = time.time()
        response, reasoning = llm_client.chat(
            messages, thinking=thinking, reasoning_effort=reasoning_effort
        )
        gen_time = int((time.time() - t0) * 1000)

        sql = extract_sql(response)
        if sql:
            rows, err = execute_sql(db_id, sql)
            candidates.append({
                "index": i,
                "sql": sql,
                "rows": rows,
                "error": err,
                "raw_response": response,
                "reasoning_content": reasoning,
                "gen_time_ms": gen_time,
            })
        else:
            candidates.append({
                "index": i,
                "sql": None,
                "rows": None,
                "error": "No SQL found in response",
                "raw_response": response,
                "reasoning_content": reasoning,
                "gen_time_ms": gen_time,
            })

    # Select winner: first with non-empty rows and no error
    winner: dict[str, Any] | None = None
    for c in candidates:
        if c["error"] is None and c["rows"] and len(c["rows"]) > 0:
            winner = c
            break

    # Fallback: first with no error (even if empty rows)
    if not winner:
        for c in candidates:
            if c["error"] is None:
                winner = c
                break

    # Last resort: first candidate
    if not winner and candidates:
        winner = candidates[0]

    if winner:
        return {
            "sql": winner["sql"],
            "rows": winner["rows"],
            "error": winner["error"],
            "retried": False,
            "raw_response": winner["raw_response"],
            "reasoning_content": winner["reasoning_content"],
            "gen_time_ms": winner["gen_time_ms"],
            "candidate_index": winner["index"],
            "all_candidates": candidates,
            "retry_raw_response": None,
            "retry_time_ms": None,
        }

    return {
        "sql": None,
        "rows": None,
        "error": "All candidates failed",
        "retried": False,
        "raw_response": "",
        "reasoning_content": None,
        "gen_time_ms": 0,
        "candidate_index": -1,
        "all_candidates": [],
        "retry_raw_response": None,
        "retry_time_ms": None,
    }
