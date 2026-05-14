"""Settings page — dual LLM configuration, governance status, and general settings."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from agent.schema_loader import available_databases as _available_databases
from config import AppConfig, LLMConfig, load_config, save_config

# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────

_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
_ENRICHED_DIR = _DATA_ROOT / "enriched_schemas"
_STATUS_PATH = _ENRICHED_DIR / "_status.json"


def _beautify(name: str) -> str:
    return name.replace("_", " ").title()


def _load_governance_status() -> dict[str, str]:
    if _STATUS_PATH.is_file():
        try:
            with _STATUS_PATH.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError, ValueError):
            pass
    return {}


# ──────────────────────────────────────────────────────────────────
# Governance runners
# ──────────────────────────────────────────────────────────────────


def _run_governance_single(db_id: str, llm_config: LLMConfig) -> None:
    from agent.db_preprocessor import preprocess_database

    with st.spinner(f"正在治理 {_beautify(db_id)} …"):
        preprocess_database(db_id, llm_config)
    st.rerun()


def _run_governance_all(llm_config: LLMConfig) -> None:
    from agent.db_preprocessor import preprocess_database

    status = _load_governance_status()
    dbs = [d for d in _available_databases() if status.get(d) != "governed"]
    if not dbs:
        st.info("所有数据库已治理完毕。")
        return

    progress = st.progress(0, text="准备中 …")
    for i, db in enumerate(dbs):
        progress.progress((i + 1) / len(dbs), f"治理 {_beautify(db)} ({i + 1}/{len(dbs)})")
        preprocess_database(db, llm_config)
    progress.progress(1.0, "完成！")
    st.rerun()


# ──────────────────────────────────────────────────────────────────
# Page render
# ──────────────────────────────────────────────────────────────────

st.title("⚙️ 配置")

# ── Load configuration on first visit ─────────────────────────────
if "settings_loaded" not in st.session_state:
    cfg = load_config()
    st.session_state.settings_loaded = True
    # Governance
    st.session_state.gov_endpoint = cfg.governance.endpoint
    st.session_state.gov_api_key = cfg.governance.api_key
    st.session_state.gov_model = cfg.governance.model
    st.session_state.gov_thinking = cfg.governance.thinking
    st.session_state.gov_effort = cfg.governance.reasoning_effort
    # Generation
    st.session_state.gen_endpoint = cfg.generation.endpoint
    st.session_state.gen_api_key = cfg.generation.api_key
    st.session_state.gen_model = cfg.generation.model
    st.session_state.gen_thinking = cfg.generation.thinking
    st.session_state.gen_effort = cfg.generation.reasoning_effort
    # General
    st.session_state.settings_num_candidates = cfg.num_candidates
    st.session_state.settings_prompt_strategy = cfg.prompt_strategy

# ──────────────────────────────────────────────────────────────────
# Section 1 — Governance LLM
# ──────────────────────────────────────────────────────────────────
st.subheader("🔬 治理模型")
st.caption(
    "用于数据库预处理（schema 精炼、值枚举、FK 推断），"
    "建议使用 deepseek-v4-pro"
)

col1, col2, col3 = st.columns(3)
gov_endpoint = col1.text_input(
    "Endpoint",
    value=st.session_state.gov_endpoint,
    key="gov_endpoint",
    placeholder="https://api.deepseek.com/v1",
)
gov_api_key = col2.text_input(
    "API Key",
    value=st.session_state.gov_api_key,
    type="password",
    key="gov_api_key",
    placeholder="sk-...",
)
gov_model = col3.text_input(
    "Model",
    value=st.session_state.gov_model,
    key="gov_model",
    placeholder="deepseek-v4-pro",
)
col4, col5 = st.columns(2)
gov_thinking = col4.toggle(
    "Thinking Mode",
    value=st.session_state.gov_thinking,
    key="gov_thinking",
)
gov_effort = col5.selectbox(
    "Reasoning Effort",
    ["high", "max"],
    index=0 if st.session_state.gov_effort != "max" else 1,
    key="gov_effort",
)
st.divider()

# ──────────────────────────────────────────────────────────────────
# Section 2 — Generation LLM
# ──────────────────────────────────────────────────────────────────
st.subheader("🎯 生成模型")
st.caption(
    "用于 SQL 生成，建议使用 deepseek-v4-flash"
)

col1, col2, col3 = st.columns(3)
gen_endpoint = col1.text_input(
    "Endpoint",
    value=st.session_state.gen_endpoint,
    key="gen_endpoint",
    placeholder="https://api.deepseek.com/v1",
)
gen_api_key = col2.text_input(
    "API Key",
    value=st.session_state.gen_api_key,
    type="password",
    key="gen_api_key",
    placeholder="sk-...",
)
gen_model = col3.text_input(
    "Model",
    value=st.session_state.gen_model,
    key="gen_model",
    placeholder="deepseek-v4-flash",
)
col4, col5 = st.columns(2)
gen_thinking = col4.toggle(
    "Thinking Mode",
    value=st.session_state.gen_thinking,
    key="gen_thinking",
)
gen_effort = col5.selectbox(
    "Reasoning Effort",
    ["high", "max"],
    index=0 if st.session_state.gen_effort != "max" else 1,
    key="gen_effort",
)
st.divider()

# ──────────────────────────────────────────────────────────────────
# Section 3 — Governance status
# ──────────────────────────────────────────────────────────────────
st.subheader("🗄️ 数据治理")
st.caption(
    "扫描数据库，精简 schema，枚举列值，推断外键关系。仅需运行一次。"
)

status = _load_governance_status()
dbs = _available_databases()

# Build current governance config for the buttons
_gov_cfg = LLMConfig(
    endpoint=gov_endpoint.strip(),
    api_key=gov_api_key.strip(),
    model=gov_model.strip(),
    thinking=gov_thinking,
    reasoning_effort=gov_effort,
)

for db_name in dbs:
    state = status.get(db_name, "not_governed")
    icon = {"governed": "✅", "not_governed": "❌", "in_progress": "🔄"}.get(state, "❓")

    col_a, col_b, col_c = st.columns([1, 2, 1])
    col_a.write(f"{icon} {_beautify(db_name)}")
    col_b.write(state)
    if state == "governed":
        if col_c.button("重新治理", key=f"regovern_{db_name}"):
            _run_governance_single(db_name, _gov_cfg)
    elif state == "not_governed":
        if col_c.button("治理", key=f"govern_{db_name}"):
            _run_governance_single(db_name, _gov_cfg)
    else:
        col_c.write("")

not_governed_count = sum(1 for d in dbs if status.get(d, "not_governed") != "governed")
if st.button(
    f"⚡ 一键治理全部未治理 ({not_governed_count})",
    type="primary",
    disabled=not_governed_count == 0,
):
    _run_governance_all(_gov_cfg)

st.divider()

# ──────────────────────────────────────────────────────────────────
# Section 4 — General settings
# ──────────────────────────────────────────────────────────────────
st.subheader("⚙️ 通用设置")

_strategies = ["zero_shot", "cot", "enriched"]
_strategy_labels = {
    "zero_shot": "Zero-Shot — 直接生成 SQL",
    "cot": "Chain-of-Thought — 逐步推理生成 SQL",
    "enriched": "Enriched — 使用治理后的精炼 schema",
}
current_strat = st.session_state.get("settings_prompt_strategy", "zero_shot")
if current_strat not in _strategies:
    current_strat = "zero_shot"

strategy = st.selectbox(
    "Prompt 策略",
    _strategies,
    index=_strategies.index(current_strat),
    format_func=lambda s: _strategy_labels[s],
    key="prompt_strategy_select",
)
num_candidates = st.slider(
    "候选数（多路投票）",
    min_value=1,
    max_value=8,
    value=st.session_state.get("settings_num_candidates", 1),
)
st.divider()

# ──────────────────────────────────────────────────────────────────
# Save
# ──────────────────────────────────────────────────────────────────
if st.button("💾 保存配置", type="primary"):
    app_cfg = AppConfig(
        governance=LLMConfig(
            endpoint=gov_endpoint.strip(),
            api_key=gov_api_key.strip(),
            model=gov_model.strip(),
            thinking=gov_thinking,
            reasoning_effort=gov_effort,
        ),
        generation=LLMConfig(
            endpoint=gen_endpoint.strip(),
            api_key=gen_api_key.strip(),
            model=gen_model.strip(),
            thinking=gen_thinking,
            reasoning_effort=gen_effort,
        ),
        num_candidates=num_candidates,
        prompt_strategy=strategy,
    )
    save_config(app_cfg)
    st.session_state.prompt_strategy = strategy
    st.session_state.num_candidates = num_candidates
    st.success("配置已保存！")
    st.rerun()
