# CLAUDE.md

## Quick Start

```bash
# Install dependencies (requires Python 3.13+)
poetry install

# Copy env template and fill in your keys
cp .env.example .env

# Run the server
poetry run python server.py

# Or run in CLI mode
poetry run python main.py
```

## Playground (os.agno.com)

1. Start the server: `poetry run python server.py` (runs on port 8080)
2. Go to https://os.agno.com
3. Select the "Local" AgentOS config (endpoint: `http://localhost:8080`)
4. Click REFRESH if the agent doesn't appear
5. Navigate to **Chat** → select `data_analyst_agent` → start querying

## Project Structure

```
agent-base/
├── server.py              # AgentOS server (for os.agno.com playground)
├── main.py                # CLI interactive mode
├── agent/
│   ├── data_analyst.py    # Agent factory (CachedClaude + SQLite sessions)
│   ├── llm/               # CachedClaude with conversation caching
│   ├── prompts/           # System prompts (description, instructions, output format)
│   ├── tools/
│   │   ├── clickhouse_tool.py  # In-memory ClickHouse via chdb (loads parquet on init)
│   │   └── code_executor.py    # subprocess Python executor
│   └── knowledge/schema/  # YAML table schemas (4 tables)
├── data/                  # Parquet data files (LFS-tracked)
└── tmp/                   # Query result CSVs + SQLite session DB (gitignored)
```

## Data Tables

All tables are loaded into in-memory ClickHouse on startup. Use `db.table_name` in SQL.

| Table | Rows | Description |
|---|---|---|
| `db.order_level_metrics` | ~2M | Order-level finance data (sales, fees, commissions) |
| `db.campaign_kpi` | ~220K | Campaign performance metrics (spend, sales, ROI) |
| `db.store_details` | 465 | Store dimension table (chain, brand, address) |
| `db.campaign_order_mapping` | ~397K | Bridge table linking campaigns to orders |

## Agent Tools

- **clickhouse_toolkit**: `run_query`, `get_table_schema`, `search_keyword`, `list_temp_files`
- **code_executor**: `run_python_code` (subprocess, 30s timeout)
- **reasoning_tools**: Extended thinking (`think`, `analyze`)

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Claude API key |
| `AGNO_API_KEY` | Yes | Agno platform key (for os.agno.com) |

## Key Patterns

- **Discovery first**: Always call `get_table_schema` before querying a table
- **Schema-driven**: Column definitions live in `agent/knowledge/schema/*.yaml`
- **Session persistence**: SQLite DB at `tmp/agent.db`, keeps last 3 runs of chat + tool history
- **Query results**: Saved as CSVs in `tmp/`, referenced by `csv_path` in tool output
