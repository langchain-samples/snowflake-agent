# LangChain + Snowflake Examples

End-to-end examples using [`langchain-snowflake`](https://github.com/langchain-ai/langchain-snowflake/tree/main/libs/snowflake) with LangGraph workflows and LangSmith evaluations.

Each example uses a **LangGraph StateGraph** with **ChatSnowflake** (Cortex LLM) for reasoning and Snowflake tools for data access.

## Quick Start (Local — No Snowflake Needed)

Run the text-to-SQL evaluation pipeline locally using OpenAI + SQLite:

```bash
uv sync

cp .env.example .env
# Only need OPENAI_API_KEY and LANGCHAIN_API_KEY for local evals

uv run python text_to_sql/eval_local.py
```

## Snowflake Setup

### Step 1: Create a Snowflake Account

1. Go to https://signup.snowflake.com
2. Sign up for the 30-day free trial ($400 in credits)
3. Pick **Enterprise** edition (required for Cortex Search)
4. Cloud provider: any (e.g., AWS us-east-1)

### Step 2: Find Your Account Identifier

Open a SQL Worksheet and run:
```sql
SELECT CURRENT_ORGANIZATION_NAME() || '-' || CURRENT_ACCOUNT_NAME();
```

That result is your `SNOWFLAKE_ACCOUNT` value.

### Step 3: Find Your Warehouse Name

```sql
SHOW WAREHOUSES;
```

Usually `COMPUTE_WH`.

### Step 4: Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env`:

```bash
# Snowflake connection
SNOWFLAKE_ACCOUNT=ORGNAME-ACCOUNTNAME  # from Step 2
SNOWFLAKE_USER=your_username
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_WAREHOUSE=COMPUTE_WH        # from Step 3
SNOWFLAKE_DATABASE=DEMO_DB
SNOWFLAKE_SCHEMA=PUBLIC

# For evaluations
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=snowflake-examples
OPENAI_API_KEY=sk-...    # for semantic equivalence evaluator
```

### Step 5: Run the Setup Script

```bash
uv sync

# Tables + sample data (for text-to-sql)
uv run python setup_snowflake.py

# Also create Cortex Search service (for cortex_search/)
uv run python setup_snowflake.py --cortex
```

### Troubleshooting

**"Could not connect to Snowflake backend"** — account identifier is wrong. Use the `ORGNAME-ACCOUNTNAME` format from Step 2.

**"Incorrect username or password"** — use the Snowflake username, not your email. Passwords are case-sensitive.

**"No active warehouse"** — set `SNOWFLAKE_WAREHOUSE=COMPUTE_WH` in `.env`.

## Examples

### 1. Text-to-SQL — `text_to_sql/agent.py`

LangGraph workflow: generate SQL → execute against Snowflake → summarize results.

```bash
uv run python text_to_sql/agent.py
```

### 2. Cortex Search (RAG) — `cortex_search/agent.py`

LangGraph workflow: retrieve documents via Cortex Search → generate answer. Demonstrates unfiltered search, filtered search by region, and cross-region comparison.

Requires `--cortex` flag during setup.

```bash
uv run python cortex_search/agent.py
```

### 3. Evaluations

#### Text-to-SQL

| Evaluator | Type | What it checks |
|-----------|------|----------------|
| **SQL Syntax Check** | Deterministic | Parses SQL with `sqlparse` to verify valid syntax |
| **Semantic Equivalence** | LLM-as-judge | GPT-4o-mini checks if generated and reference SQL are semantically equivalent |
| **Execution Match** | Execution-based | Runs both queries and compares actual result values (ignoring column aliases and order) |

```bash
# Local first (OpenAI + SQLite, no Snowflake credits)
uv run python text_to_sql/eval_local.py

# Then against Snowflake
uv run python text_to_sql/eval.py

# Single evaluator
uv run python text_to_sql/eval.py --eval syntax
```

#### Cortex Search

| Evaluator | Type | What it checks |
|-----------|------|----------------|
| **Retrieval Relevance** | LLM-as-judge | Are retrieved docs relevant to the query? |
| **Answer Faithfulness** | LLM-as-judge | Is the answer grounded in the retrieved context? |
| **Document Recall** | Deterministic | Did we retrieve docs containing expected content? |

```bash
uv run python cortex_search/eval.py

# Single evaluator
uv run python cortex_search/eval.py --eval relevance
```

Results are uploaded to LangSmith.

## Files

```
snowflake/
├── setup_snowflake.py              # One-time Snowflake setup
├── text_to_sql/
│   ├── agent.py                    # LangGraph text-to-SQL workflow
│   ├── eval.py                     # Evals against Snowflake (imports agent.py)
│   └── eval_local.py               # Evals with OpenAI + SQLite (no Snowflake)
└── cortex_search/
    ├── agent.py                    # LangGraph Cortex Search RAG workflow
    └── eval.py                     # Evals against Snowflake (imports agent.py)
```

## Key Components

| Component | Import | Purpose |
|-----------|--------|---------|
| `ChatSnowflake` | `langchain_snowflake` | Chat model (Cortex LLM) |
| `SnowflakeCortexSearchRetriever` | `langchain_snowflake` | RAG retriever over Cortex Search |
| `SnowflakeQueryTool` | `langchain_snowflake` | Execute SQL queries |
| `create_session_from_env` | `langchain_snowflake` | Auth via env vars |
| `StateGraph` | `langgraph.graph` | Workflow orchestration |

## Customization

- **Model**: Change `model="llama3.1-70b"` to any Cortex-supported model (`claude-3-5-sonnet`, `mistral-large`, etc.)
- **Auth**: `create_session_from_env` uses password auth. For production, use `create_session_from_pat` or `create_session_from_key_pair`
- **Schema**: Update `SQL_SYSTEM_PROMPT` in `text_to_sql/agent.py` with your actual table schemas
- **Cortex Search**: Update `service_name` in `cortex_search/agent.py` to match your service
