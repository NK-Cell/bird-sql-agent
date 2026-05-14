"""
runner.py — Benchmark execution engine.

Orchestrates stratified sampling, LLM generation, SQL execution, and metric
computation with progress reporting and cancellation support.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Callable, Optional

from agent.llm_client import LLMClient
from agent.retry_handler import generate_and_execute
from benchmark.metrics import compute_ex, compute_rves, compute_soft_f1
from benchmark.sampler import sample_questions

logger = logging.getLogger(__name__)

__all__ = ["run_benchmark", "generate_report"]


def run_benchmark(
    count: int,
    strategy: str,
    seed: int = 42,
    llm_client: Optional[LLMClient] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    cancel_flag: Optional[Callable[[], bool]] = None,
    rate_limit: float = 0.5,
) -> dict[str, Any]:
    """Run a benchmark over *count* sampled questions.

    Parameters
    ----------
    count : int
        Number of questions to sample.  Clamped to [0, 500] by ``sample_questions``.
    strategy : str
        Prompting strategy: ``"zero_shot"``, ``"few_shot"``, or ``"cot"``.
    seed : int, optional
        Random seed for reproducible sampling (default 42).
    llm_client : LLMClient
        An instance of ``agent.llm_client.LLMClient``.
    progress_callback : Callable[[int, int], None] | None
        Called after each question with ``(current, total)``.
    cancel_flag : Callable[[], bool] | None
        Polled before each question; if it returns ``True`` the benchmark
        stops early and ``cancelled`` will be ``True`` in the result.
    rate_limit : float, optional
        Seconds to sleep between questions to avoid rate limits (default 0.5).

    Returns
    -------
    dict
        .. code-block:: python

            {
                "ex": 0.45,        # float in [0, 1], mean of non-None EX values
                "rves": 0.36,      # float in [0, 1], mean of non-None R-VES values
                "f1": 0.52,        # float in [0, 1], mean of non-None Soft F1 values
                "total": 10,       # number of questions attempted
                "passed": 4,       # count where EX == True
                "failed": 6,       # count where EX is not True
                "details": [...],  # per-question result dicts
                "strategy": "zero_shot",
                "seed": 42,
                "cancelled": False,
            }

    Notes
    -----
    A single question failure (e.g. LLM timeout, bad gold SQL) does **not**
    stop the benchmark — the question is recorded with ``error`` and the run
    continues.
    """
    if llm_client is None:
        raise ValueError("llm_client is required")

    questions = sample_questions(count, seed)
    total = len(questions)

    details: list[dict[str, Any]] = []
    ex_values: list[float] = []
    rves_values: list[float] = []
    f1_values: list[float] = []
    passed = 0
    failed = 0
    cancelled = False

    logger.info(
        "Starting benchmark: strategy=%r count=%d seed=%d",
        strategy,
        total,
        seed,
    )

    for i, q in enumerate(questions, start=1):
        # ---- cancellation check ----
        if cancel_flag is not None:
            try:
                if cancel_flag():
                    cancelled = True
                    logger.info("Benchmark cancelled at question %d/%d", i - 1, total)
                    break
            except Exception:
                logger.warning(
                    "cancel_flag raised an exception; ignoring and continuing",
                    exc_info=True,
                )

        db_id: str = q["db_id"]
        question: str = q["question"]
        evidence: str = q.get("evidence", "")
        gold_sql: str = q.get("SQL", q.get("gold_sql", ""))

        detail: dict[str, Any] = {
            "question_id": q.get("question_id", ""),
            "db_id": db_id,
            "question": question,
            "evidence": evidence,
            "gold_sql": gold_sql,
            "difficulty": q.get("difficulty", ""),
            "predicted_sql": None,
            "ex": None,
            "rves": None,
            "f1": None,
            "error": None,
            "retried": False,
        }

        # ---- generate & execute ----
        try:
            result = generate_and_execute(
                db_id=db_id,
                question=question,
                evidence=evidence,
                strategy=strategy,
                llm_client=llm_client,
            )
        except Exception as exc:
            logger.warning(
                "generate_and_execute failed for question %s: %s",
                q.get("question_id", "?"),
                exc,
            )
            detail["error"] = str(exc)
            detail["ex"] = False
            detail["exec_time_ms"] = 0
            details.append(detail)
            failed += 1
            if progress_callback is not None:
                try:
                    progress_callback(i, total)
                except Exception:
                    pass
            if rate_limit > 0:
                time.sleep(rate_limit)
            continue

        predicted_sql: str | None = result.get("sql")
        gen_error: str | None = result.get("error")
        retried: bool = result.get("retried", False)

        detail["predicted_sql"] = predicted_sql
        detail["retried"] = retried
        detail["raw_response"] = result.get("raw_response", "")
        detail["reasoning_content"] = result.get("reasoning_content")
        detail["gen_time_ms"] = result.get("gen_time_ms", 0)
        detail["retry_raw_response"] = result.get("retry_raw_response")
        detail["retry_time_ms"] = result.get("retry_time_ms")

        if predicted_sql is None or gen_error is not None:
            detail["error"] = gen_error or "No SQL generated"
            detail["ex"] = False
            detail["rves"] = 0.0
            detail["f1"] = 0.0
            detail["exec_time_ms"] = 0
            ex_values.append(0.0)
            rves_values.append(0.0)
            f1_values.append(0.0)
            failed += 1
            details.append(detail)
        else:
            # ---- compute metrics ----
            t_exec = time.time()
            try:
                ex = compute_ex(predicted_sql, gold_sql, db_id)
            except Exception:
                logger.warning(
                    "compute_ex failed for question %s",
                    q.get("question_id", "?"),
                    exc_info=True,
                )
                ex = None

            try:
                rves = compute_rves(predicted_sql, gold_sql, db_id)
            except Exception:
                logger.warning(
                    "compute_rves failed for question %s",
                    q.get("question_id", "?"),
                    exc_info=True,
                )
                rves = None

            try:
                f1 = compute_soft_f1(predicted_sql, gold_sql, db_id)
            except Exception:
                logger.warning(
                    "compute_soft_f1 failed for question %s",
                    q.get("question_id", "?"),
                    exc_info=True,
                )
                f1 = None
            exec_time_ms = int((time.time() - t_exec) * 1000)

            detail["ex"] = ex
            detail["rves"] = rves
            detail["f1"] = f1
            detail["exec_time_ms"] = exec_time_ms
            details.append(detail)

            if ex is True:
                passed += 1
                ex_values.append(1.0)
            elif ex is False:
                failed += 1
                ex_values.append(0.0)
            # ex is None → gold SQL failed, skip from aggregates

            if rves is not None:
                rves_values.append(rves)
            if f1 is not None:
                f1_values.append(f1)

        # ---- progress callback ----
        if progress_callback is not None:
            try:
                progress_callback(i, total)
            except Exception:
                logger.warning(
                    "progress_callback raised an exception; ignoring",
                    exc_info=True,
                )

        # ---- rate limiting ----
        if rate_limit > 0:
            time.sleep(rate_limit)

    # ---- aggregate ----
    ex_mean = _safe_mean(ex_values)
    rves_mean = _safe_mean(rves_values)
    f1_mean = _safe_mean(f1_values)

    attempted = len(details)

    result = {
        "ex": ex_mean,
        "rves": rves_mean,
        "f1": f1_mean,
        "total": attempted,
        "passed": passed,
        "failed": failed,
        "details": details,
        "strategy": strategy,
        "seed": seed,
        "cancelled": cancelled,
    }

    logger.info(
        "Benchmark complete: ex=%.4f rves=%.4f f1=%.4f passed=%d failed=%d total=%d cancelled=%s",
        ex_mean,
        rves_mean,
        f1_mean,
        passed,
        failed,
        attempted,
        cancelled,
    )

    return result


def _safe_mean(values: list[float]) -> float:
    """Return the arithmetic mean, or 0.0 if the list is empty."""
    if not values:
        return 0.0
    return sum(values) / len(values)


# ── Report generation ──────────────────────────────────────────────


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        start = 0
        while start < len(lines) and lines[start].startswith("```"):
            start += 1
        end = len(lines)
        while end > start and lines[end - 1].strip() == "```":
            end -= 1
        text = "\n".join(lines[start:end])
    return text.strip()


def _classify_error(error_msg: str) -> str:
    """Classify an error message into a human-readable category."""
    if not error_msg:
        return "No error"
    msg = error_msg.lower()
    if "no such column" in msg:
        return "Wrong column name"
    if "no such table" in msg:
        return "Wrong table name"
    if "ambiguous column" in msg:
        return "Ambiguous column"
    if "syntax error" in msg:
        return "Syntax error"
    if "only select" in msg or "only SELECT" in error_msg:
        return "Non-SELECT generated"
    return "Wrong results / other"


def generate_report(
    results: dict[str, Any],
    output_path: str | None = None,
) -> str:
    """Generate a comprehensive Markdown benchmark report.

    Parameters
    ----------
    results : dict
        The result dict returned by ``run_benchmark()``.
    output_path : str | None
        If provided, the report is written to this file.

    Returns
    -------
    str
        The Markdown report content.
    """
    details: list[dict[str, Any]] = results.get("details", [])
    strategy: str = results.get("strategy", "?")
    model: str = results.get("model", "?")
    cancelled: bool = results.get("cancelled", False)

    ex = results.get("ex", 0.0)
    rves = results.get("rves", 0.0)
    f1 = results.get("f1", 0.0)
    total = results.get("total", 0)
    passed = results.get("passed", 0)
    failed = results.get("failed", 0)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []
    _w = lines.append

    # ── Title ──
    _w(f"# Benchmark Report — {timestamp}")
    if cancelled:
        _w("")
        _w("> ⚠️ **Benchmark was cancelled before completion.**")
    _w("")

    # ── Summary ──
    _w("## Summary")
    _w("| Strategy | Model | Questions | EX | R-VES | Soft F1 |")
    _w("|----------|-------|-----------|-----|-------|---------|")
    _w(
        f"| {strategy} | {model} | {total} | {ex:.1%} | {rves:.1%} | {f1:.1%} |"
    )
    _w("")

    # ── Timing ──
    gen_times = [
        d.get("gen_time_ms", 0) or 0 for d in details
    ]
    retry_times = [
        d.get("retry_time_ms", 0) or 0 for d in details if d.get("retried")
    ]
    exec_times = [
        d.get("exec_time_ms", 0) or 0 for d in details
    ]

    gen_total = sum(gen_times) / 1000.0
    gen_avg = (gen_total / len(gen_times)) if gen_times else 0.0
    retry_total = sum(retry_times) / 1000.0
    retry_avg = (retry_total / len(retry_times)) if retry_times else 0.0
    exec_total = sum(exec_times) / 1000.0
    exec_avg = (exec_total / len(exec_times)) if exec_times else 0.0
    total_time = gen_total + retry_total + exec_total

    _w("## Timing")
    _w("| Phase | Total | Average |")
    _w("|-------|-------|---------|")
    _w(f"| Generation | {gen_total:.1f}s | {gen_avg:.1f}s |")
    _w(
        f"| Retry | {retry_total:.1f}s | {retry_avg:.1f}s ({len(retry_times)} retries) |"
    )
    _w(f"| Execution | {exec_total:.1f}s | {exec_avg:.2f}s |")
    _w(f"| **Total** | **{total_time:.1f}s** | |")
    _w("")

    # ── Results by Difficulty ──
    _w("## Results by Difficulty")
    _w("| Difficulty | Total | Passed | Failed | EX |")
    _w("|------------|-------|--------|--------|-----|")
    groups: dict[str, list[bool | None]] = {}
    for d in details:
        diff = d.get("difficulty", "unknown") or "unknown"
        groups.setdefault(diff, []).append(d.get("ex"))

    for diff in ("simple", "moderate", "challenging"):
        vals = groups.get(diff, [])
        if not vals:
            _w(f"| {diff} | 0 | 0 | 0 | — |")
            continue
        n = len(vals)
        p = sum(1 for v in vals if v is True)
        f = sum(1 for v in vals if v is False)
        rate = f"{p / n:.1%}" if n else "—"
        _w(f"| {diff} | {n} | {p} | {f} | {rate} |")
    _w("")

    # ── Error Analysis ──
    _w("## Error Analysis")
    error_map: dict[str, list[str]] = {}
    for d in details:
        ex_val = d.get("ex")
        if ex_val is not False:
            continue  # only failed questions
        err = d.get("error") or d.get("predicted_sql") or ""
        category = _classify_error(err)
        qid = str(d.get("question_id", "?"))
        error_map.setdefault(category, []).append(qid)

    if error_map:
        _w("| Error Type | Count | Questions |")
        _w("|------------|-------|-----------|")
        for etype, qids in sorted(error_map.items(), key=lambda x: -len(x[1])):
            qid_list = ", ".join(f"Q{q}" for q in qids)
            _w(f"| {etype} | {len(qids)} | {qid_list} |")
    else:
        _w("No errors — all questions passed.")
    _w("")

    # ── Per-Question Details ──
    _w("## Per-Question Details")
    _w("")
    for idx, d in enumerate(details, start=1):
        qid = d.get("question_id", idx)
        db_id = d.get("db_id", "?")
        difficulty = d.get("difficulty", "?")
        ex_val = d.get("ex")
        passed_emoji = "✅" if ex_val is True else "❌"

        _w(f"### Q{qid} — {db_id} | {difficulty} | EX {passed_emoji}")
        _w("")
        _w(f"**Question**: {d.get('question', '')}")
        _w("")
        evidence = d.get("evidence", "")
        _w(f"**Evidence**: {evidence or 'None'}")
        _w("")
        _w("**Gold SQL**:")
        _w("```sql")
        _w(str(d.get("gold_sql", "")))
        _w("```")
        _w("")

        gen_time_ms = d.get("gen_time_ms", 0) or 0
        predicted = d.get("predicted_sql")
        _w(f"**Predicted SQL** (generated in {gen_time_ms}ms):")
        _w("```sql")
        _w(str(predicted or "—"))
        _w("```")
        _w("")

        reasoning = d.get("reasoning_content")
        _w("**LLM Reasoning**:")
        _w("```")
        if reasoning:
            _w(_strip_fences(reasoning))
        else:
            raw = d.get("raw_response", "")
            _w(_strip_fences(raw[:2000]) if raw else "—")
        _w("```")
        _w("")

        if d.get("retried"):
            retry_time = d.get("retry_time_ms", 0) or 0
            retry_raw = d.get("retry_raw_response", "")
            _w(f"**Retry Response** ({retry_time}ms):")
            _w("```")
            _w(_strip_fences(retry_raw[:2000]) if retry_raw else "—")
            _w("```")
            _w("")

        # Metrics
        ex_str = "✅" if ex_val is True else "❌"
        rves_val = d.get("rves")
        rves_str = f"{rves_val:.2f}" if rves_val is not None else "N/A"
        f1_val = d.get("f1")
        f1_str = f"{f1_val:.2f}" if f1_val is not None else "N/A"
        retry_ms = d.get("retry_time_ms", 0) or 0
        exec_ms = d.get("exec_time_ms", 0) or 0
        _w(
            f"**Metrics**: EX={ex_str} | R-VES={rves_str} | F1={f1_str}"
        )
        _w(
            f"**Timing**: gen={gen_time_ms}ms | retry={retry_ms}ms | exec={exec_ms}ms"
        )
        _w("")
        _w("---")
        _w("")

    report = "\n".join(lines)

    if output_path:
        import os
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(report)

    return report
