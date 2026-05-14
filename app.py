import streamlit as st


def init_session_state() -> None:
    defaults = {
        "llm_config": None,
        "chat_history": [],
        "current_db": None,
        "benchmark_in_progress": False,
        "benchmark_cancel_flag": False,
        "benchmark_results": None,
        "prompt_strategy": "zero_shot",
        "num_candidates": 1,
        # Settings page form fields
        "settings_loaded": False,
        "gov_endpoint": "",
        "gov_api_key": "",
        "gov_model": "",
        "gov_thinking": False,
        "gov_effort": "high",
        "gen_endpoint": "",
        "gen_api_key": "",
        "gen_model": "",
        "gen_thinking": False,
        "gen_effort": "high",
        "settings_num_candidates": 1,
        "settings_prompt_strategy": "zero_shot",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# Must be the first Streamlit command
init_session_state()

pages = [
    st.Page("pages/query.py", title="💬 问数 Chat"),
    st.Page("pages/benchmark.py", title="📊 Benchmark"),
    st.Page("pages/settings.py", title="⚙️ Settings"),
]

pg = st.navigation(pages)
pg.run()
