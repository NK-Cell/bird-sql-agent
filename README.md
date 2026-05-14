# Bird SQL 问数 Agent

基于 [Bird SQL Mini-Dev](https://bird-bench.github.io/) 数据集的 Text-to-SQL 智能问答系统。双模型架构（治理 + 生成），支持 11 个领域数据库的自然语言查询、Benchmark 评测、LLM 思考链分析、多路投票。

## 功能

- **💬 问数 Chat** — 选数据库 → 自然语言提问 → 自动 SQL → 执行 → 结果
- **📊 Benchmark** — 一键评测（EX/R-VES/Soft F1），生成含思考链的 Markdown 报告
- **⚙️ Settings** — 双模型配置、Thinking Mode 开关、一键数据治理、多路投票

## 快速开始

```bash
cd bird-sql-agent
pip install -r requirements.txt
python data/download.py       # 下载数据（首次，约 5 分钟）
streamlit run app.py          # 启动
```

在 ⚙️ Settings 页面配置两套 LLM（治理用 deepseek-v4-pro + Thinking ON，生成用 deepseek-v4-flash），然后点「一键治理」。

## Prompt 策略

| 策略 | 说明 |
|------|------|
| **zero_shot** | 直接 schema + 问题 |
| **cot** | Chain-of-Thought 6 步推理 |
| **enriched** | 治理后的精炼 schema（值样本 + FK + 精简描述）|

## 安全

- SQLite 只读模式 · SELECT-only 黑名单 · API Key 脱敏

## License

Apache 2.0 — 数据集源自 [Bird-SQL Mini-Dev](https://github.com/bird-bench/mini_dev)
