"""Query page — Natural-language SQL generation chat for Bird SQL Agent.

Provides a database selector, a chat input for natural-language questions,
and displays generated SQL alongside query results.  Single-turn only —
each new question replaces the previous exchange.
"""

import glob
import os

import streamlit as st

from agent.llm_client import LLMClient
from agent.retry_handler import generate_and_execute
from config import LLMConfig, load_config

# ── Helpers ──────────────────────────────────────────────────────────


def _beautify_db_name(name: str) -> str:
    """Turn ``snake_case`` into ``Title Case`` for display labels."""
    return " ".join(word.capitalize() for word in name.split("_"))


def _discover_databases(data_dir: str) -> dict[str, str]:
    """Scan *data_dir* for SQLite database directories.

    Returns ``{label: db_id}`` where *label* is a human-friendly display
    name and *db_id* is the directory name.
    """
    db_dirs = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )
    return {_beautify_db_name(d): d for d in db_dirs}


# ── Database selector ────────────────────────────────────────────────

st.title("💬 问数 Chat")

DATA_DIR = os.path.join("data", "dev_databases")
if not os.path.isdir(DATA_DIR):
    st.warning(f"Data directory not found: {DATA_DIR}")
    st.stop()

db_options = _discover_databases(DATA_DIR)
if not db_options:
    st.warning("No databases found in data/dev_databases/")
    st.stop()

# Track previous selection for change detection
if "prev_db" not in st.session_state:
    st.session_state.prev_db = None

selected_label = st.selectbox(
    "选择数据库",
    options=list(db_options.keys()),
    index=None,
    placeholder="请选择数据库...",
)

current_db = db_options[selected_label] if selected_label else None

# Clear chat when database changes
if current_db != st.session_state.prev_db:
    st.session_state.chat_history = []
    st.session_state.prev_db = current_db
    if current_db is not None:
        st.session_state.current_db = current_db
    st.rerun()

st.session_state.current_db = current_db


# ── LLM configuration check ──────────────────────────────────────────

cfg = load_config()
llm_configured = bool(cfg.api_key and cfg.endpoint and cfg.model)

if not llm_configured:
    st.warning("请先在 Settings 页面配置 LLM 连接")


# ── Chat ─────────────────────────────────────────────────────────────

chat_disabled = (
    not st.session_state.current_db
    or st.session_state.benchmark_in_progress
    or not llm_configured
)

prompt = st.chat_input(
    "输入你的自然语言问题...",
    disabled=chat_disabled,
)

if prompt:
    # Single-turn: each message pair replaces previous history
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        try:
            client = LLMClient(cfg)
            result = generate_and_execute(
                db_id=st.session_state.current_db,
                question=prompt,
                evidence="",
                strategy=st.session_state.prompt_strategy,
                llm_client=client,
            )

            if result["error"]:
                st.error(result["error"])
                if result["retried"]:
                    st.caption("已尝试自动重试，仍然失败。")
            else:
                if result["sql"]:
                    st.code(result["sql"], language="sql")
                    if result["retried"]:
                        st.caption("首次执行失败，已自动重试修正。")

                if result["rows"] is not None:
                    st.dataframe(result["rows"])
                elif result["sql"]:
                    st.info("查询未返回任何结果。")

        except Exception as exc:
            st.error(f"请求失败: {exc}")
