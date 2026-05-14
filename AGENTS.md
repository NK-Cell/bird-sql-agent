# Bird SQL 问数 Agent — AGENTS.md

## Tech Stack

Python 3 + Streamlit + SQLite + httpx + HuggingFace datasets

## Project Structure

```
bird-sql-agent/
├── app.py                         # Streamlit 入口：st.Page + st.navigation + session state 初始化
├── config.py                      # 双 LLM 配置（AppConfig: governance + generation）
├── requirements.txt
├── agent/
│   ├── schema_loader.py           # 原始 CSV schema 解析
│   ├── db_preprocessor.py         # 数据治理：值枚举 + LLM schema 精炼 + FK 推断
│   ├── llm_client.py              # LLM HTTP 客户端（chat() → (content, reasoning)）
│   ├── sql_extractor.py           # SQL 提取（code fence / SQL: tag / raw SELECT）
│   ├── sql_executor.py            # SQLite 执行（只读 + SELECT-only 黑名单）
│   ├── retry_handler.py           # 流水线编排（prompt → LLM × N → 投票 → 执行 → 重试）
│   └── prompts/
│       ├── zero_shot.py            # Zero-shot prompt
│       ├── few_shot.py             # Few-shot prompt
│       ├── cot.py                  # Chain-of-Thought prompt
│       └── enriched.py            # Enriched prompt（值样本 + FK + 精简描述）
├── benchmark/
│   ├── sampler.py                 # 分层抽样（按 difficulty，种子 42）
│   ├── metrics.py                 # EX / R-VES / Soft F1
│   └── runner.py                  # Benchmark 引擎 + generate_report()
├── pages/
│   ├── query.py                   # 💬 问数 Chat
│   ├── benchmark.py               # 📊 Benchmark + 报告导出
│   └── settings.py                # ⚙️ 双模型配置 + 数据治理面板
└── data/
    ├── download.py                # 数据下载
    ├── mini_dev_sqlite.json       # 500 条 text-to-SQL 对
    ├── dev_databases/             # 11 个 SQLite 数据库
    └── enriched_schemas/          # 治理后的精炼 schema（{db}.json + _status.json）
```

## Core Data Flow

```
一次性：db_preprocessor → 值枚举(SQL) → LLM(governance, thinking=ON) → enriched_schemas/{db}.json

运行时：问题 → retry_handler
  ├── prompt_builder (zero_shot/cot/enriched)
  ├── LLMClient.chat() × num_candidates → (content, reasoning_content) × N
  ├── sql_extractor → N 个 SQL
  ├── sql_executor → N 个结果
  ├── 投票选最佳（非空 + 无错优先）
  └── 失败则单次重试
```

## Key APIs

```python
# Config
AppConfig(governance=LLMConfig(...), generation=LLMConfig(...))
load_config() -> AppConfig

# LLM Client
LLMClient(config).chat(messages, thinking=False, reasoning_effort="high") -> (str, str|None)

# Retry Handler
generate_and_execute(db_id, question, evidence, strategy, llm_client, num_candidates=1, thinking=False) -> dict
  Returns: {sql, rows, error, retried, raw_response, reasoning_content, gen_time_ms, candidate_index, all_candidates, ...}

# Preprocessor
preprocess_database(db_id, llm_client) -> dict  # → data/enriched_schemas/{db_id}.json

# Benchmark
sample_questions(count, seed=42) -> list[dict]
run_benchmark(count, strategy, seed, llm_client, ...) -> dict
generate_report(results, output_path) -> str
```

## Dual LLM Architecture

| Config | Model | Default Thinking | Use |
|--------|-------|-----------------|-----|
| governance | deepseek-v4-pro | ON, effort=high | DB preprocessing (one-time) |
| generation | deepseek-v4-flash | OFF | SQL generation (runtime) |

## Thinking Mode Strategy

| Step | Thinking | Effort |
|------|----------|--------|
| Schema compaction (preprocess) | ON | high |
| FK inference (preprocess) | ON | high |
| SQL generation (runtime) | User-configured | User-configured |
| Self-correction (retry) | OFF | — |
| Multi-vote candidates | Same as gen | Same as gen |

## Security

- SQLite: `file:{path}?mode=ro` read-only
- SELECT-only blacklist: INSERT|UPDATE|DELETE|DROP|ALTER|CREATE
- Multi-statement rejected
- API key: password input, scrubbed from errors (200 char truncation)
- SQL execution: 30s timeout, 1000 row limit

## Governance Status

Tracked in `data/enriched_schemas/_status.json`:
```json
{"california_schools": "governed", "card_games": "not_governed", ...}
```

## Known Limitations

- SQLite only (MySQL/PG OUT OF SCOPE)
- SELECT only (no DML/DDL)
- Single-turn chat (no conversation history)
- R-VES simplified (EX pass → 0.8)
- No user auth / multi-tenant
- column_meaning.json gracefully skipped if missing
