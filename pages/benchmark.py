"""Benchmark page — configure and run BIRD-SQL benchmarks with progress tracking,
metric display, and per-question drill-down.
"""

from datetime import datetime

import streamlit as st

from agent.llm_client import LLMClient
from benchmark.runner import generate_report, run_benchmark
from config import load_config

# ── Helpers ──────────────────────────────────────────────────────────


def _compute_difficulty_breakdown(details: list[dict]) -> list[dict]:
    """Compute per-difficulty EX pass stats from benchmark detail items."""
    groups: dict[str, list[bool | None]] = {}
    for d in details:
        diff = d.get("difficulty", "unknown") or "unknown"
        groups.setdefault(diff, []).append(d.get("ex"))

    rows: list[dict] = []
    for diff in ("simple", "moderate", "challenging"):
        vals = groups.get(diff, [])
        if not vals:
            continue
        total = len(vals)
        passed = sum(1 for v in vals if v is True)
        rows.append({
            "difficulty": diff.capitalize(),
            "count": total,
            "EX pass rate": f"{passed}/{total} ({passed / total:.1%})",
        })
    return rows


# ── State initialisation ─────────────────────────────────────────────

if "benchmark_run_config" not in st.session_state:
    st.session_state.benchmark_run_config = None

if st.session_state.llm_config is None:
    st.session_state.llm_config = load_config()

llm_cfg = st.session_state.llm_config
no_config = llm_cfg is None or not llm_cfg.api_key

# ── Title ────────────────────────────────────────────────────────────

st.title("📊 Benchmark 评测")

# ── Configuration Section ────────────────────────────────────────────

in_progress = st.session_state.benchmark_in_progress
has_results = st.session_state.benchmark_results is not None

if not in_progress and not has_results:
    if no_config:
        st.warning("请先在 Settings 页面配置 LLM 连接")

    count = st.slider("题目数量", min_value=1, max_value=500, value=20)
    rate_limit = st.slider(
        "Rate Limit 延迟 (秒)",
        min_value=0.0,
        max_value=5.0,
        value=0.5,
        step=0.5,
    )
    seed = st.number_input("随机种子", value=42)
    st.info(f"当前策略: {st.session_state.prompt_strategy}")

    if st.button("Run Benchmark", disabled=no_config, type="primary"):
        st.session_state.benchmark_run_config = {
            "count": count,
            "rate_limit": rate_limit,
            "seed": seed,
            "strategy": st.session_state.prompt_strategy,
        }
        st.session_state.benchmark_in_progress = True
        st.session_state.benchmark_cancel_flag = False
        st.session_state.benchmark_results = None
        st.rerun()

# ── Execution Section ────────────────────────────────────────────────

if in_progress and st.session_state.benchmark_results is None:
    run_cfg = st.session_state.benchmark_run_config
    if run_cfg is None:
        st.error("Missing run configuration")
        st.session_state.benchmark_in_progress = False
        st.rerun()

    st.subheader("🔄 Benchmark Running...")

    progress_bar = st.progress(0)
    status_text = st.empty()
    status_text.text("准备中...")

    cancel_col, _ = st.columns([1, 4])
    with cancel_col:
        if st.button("Cancel", type="secondary"):
            st.session_state.benchmark_cancel_flag = True

    # Progress and cancel callbacks
    def progress_callback(current: int, total: int) -> None:
        st.session_state["benchmark_progress"] = (current, total)

    def cancel_flag_fn() -> bool:
        return st.session_state.get("benchmark_cancel_flag", False)

    # Run the benchmark (blocking)
    client = LLMClient(llm_cfg)
    results = run_benchmark(
        count=run_cfg["count"],
        strategy=run_cfg["strategy"],
        seed=run_cfg["seed"],
        llm_client=client,
        progress_callback=progress_callback,
        cancel_flag=cancel_flag_fn,
        rate_limit=run_cfg["rate_limit"],
    )
    st.session_state.benchmark_results = results
    st.session_state.benchmark_in_progress = False
    st.rerun()

# ── Progress Snapshot (post-execution, before results render) ────────
# Show final progress state briefly before rerunning to results view

elif in_progress and has_results:
    # Should never reach here — cleaned up after execution
    st.session_state.benchmark_in_progress = False

# ── Results Section ──────────────────────────────────────────────────

if has_results and not in_progress:
    results = st.session_state.benchmark_results
    details: list[dict] = results.get("details", [])

    st.divider()
    st.subheader("📈 Benchmark Results")

    cancelled = results.get("cancelled", False)
    if cancelled:
        st.warning("⚠️ Benchmark was cancelled before completion.")

    # ---- Metric cards ----
    ex = results.get("ex", 0.0)
    rves = results.get("rves", 0.0)
    f1 = results.get("f1", 0.0)

    col_ex, col_rves, col_f1 = st.columns(3)
    with col_ex:
        st.metric("EX (执行准确率)", f"{ex:.1%}")
    with col_rves:
        st.metric("R-VES (效率评分)", f"{rves:.1%}")
    with col_f1:
        st.metric("Soft F1 (结果相似度)", f"{f1:.1%}")

    # Summary line
    total_q = results.get("total", 0)
    passed_q = results.get("passed", 0)
    failed_q = results.get("failed", 0)
    st.caption(f"总题数: {total_q}  |  ✅ 通过: {passed_q}  |  ❌ 未通过: {failed_q}")

    # ---- Difficulty breakdown ----
    if details:
        st.subheader("📊 难度分布")
        breakdown = _compute_difficulty_breakdown(details)
        if breakdown:
            st.dataframe(
                breakdown,
                use_container_width=True,
                hide_index=True,
            )

    # ---- Per-question details ----
    if details:
        st.subheader("📋 逐题详情")
        for item in details:
            qid = item.get("question_id", "?")
            question_preview = (item.get("question") or "")[:60]
            title = f"Q{qid}: {question_preview}..."
            if len(item.get("question") or "") <= 60:
                title = f"Q{qid}: {item.get('question', '')}"

            ex_result = item.get("ex")
            if ex_result is True:
                title = f"✅ {title}"
            elif ex_result is False:
                title = f"❌ {title}"
            else:
                title = f"❓ {title}"

            with st.expander(title):
                st.markdown("**Question**")
                st.write(item.get("question", ""))

                evidence = item.get("evidence", "")
                if evidence:
                    st.markdown("**Evidence**")
                    st.write(evidence)

                st.markdown("**Gold SQL**")
                st.code(item.get("gold_sql", ""), language="sql")

                predicted = item.get("predicted_sql")
                if predicted:
                    st.markdown("**Predicted SQL**")
                    st.code(predicted, language="sql")

                st.markdown("**Metrics**")
                metric_cols = st.columns(3)
                with metric_cols[0]:
                    if ex_result is True:
                        st.success("EX: ✅")
                    elif ex_result is False:
                        st.error("EX: ❌")
                    else:
                        st.info("EX: N/A")
                with metric_cols[1]:
                    rves_val = item.get("rves")
                    st.metric("R-VES", f"{rves_val:.3f}" if rves_val is not None else "N/A")
                with metric_cols[2]:
                    f1_val = item.get("f1")
                    st.metric("F1", f"{f1_val:.3f}" if f1_val is not None else "N/A")

                error = item.get("error")
                if error:
                    st.error(error)

                if item.get("retried"):
                    st.caption("🔄 已重试")

    # ---- Report download ----
    st.divider()
    st.subheader("📄 导出报告")

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("📄 生成报告", type="primary"):
            import os
            os.makedirs("reports", exist_ok=True)
            path = f"reports/benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            report = generate_report(st.session_state.benchmark_results, path)
            st.success(f"报告已保存: {path}")
            st.session_state._last_report = (report, os.path.basename(path))
    with col2:
        if st.session_state.get("_last_report"):
            report_content, report_name = st.session_state._last_report
            st.download_button(
                "⬇️ 下载报告",
                report_content,
                file_name=report_name,
                mime="text/markdown",
            )

    # ---- Clear results ----
    if st.button("Clear Results", type="secondary"):
        st.session_state.benchmark_results = None
        st.session_state.benchmark_run_config = None
        st.session_state.benchmark_progress = None
        st.session_state._last_report = None
        st.rerun()
