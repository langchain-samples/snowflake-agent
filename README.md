# LangChain + Snowflake Examples

End-to-end examples using [`langchain-snowflake`](https://github.com/langchain-ai/langchain-snowflake/tree/main/libs/snowflake), with LangSmith evaluations.

## Quick Start (Local — No Snowflake Needed)

Run the evaluation pipeline locally using OpenAI + SQLite before touching Snowflake:

```bash
uv sync

cp .env.example .env
# Only need OPENAI_API_KEY and LANGCHAIN_API_KEY for local evals

uv run python eval_text_to_sql_local.py
```

## Snowflake Setup

### Step 1: Create a Snowflake Account

1. Go to https://signup.snowflake.com
2. Sign up for the 30-day free trial ($400 in credits)
3. Pick any cloud provider and region (e.g., AWS us-east-1)
4. Complete the signup — you'll get an email with your account URL

### Step 2: Find Your Account Identifier

After logging in, your account identifier is in the URL:

```
https://app.snowflake.com/abcd123/xy12345
                          ^^^^^^^ ^^^^^^^^
                          org     account
```

Your `SNOWFLAKE_ACCOUNT` value is `xy12345` (just the account part), or
the full locator like `xy12345.us-east-1` depending on your account type.

To check, run this in a Snowflake Worksheet:
```sql
SELECT CURRENT_ACCOUNT();
SELECT CURRENT_ORGANIZATION_NAME() || '-' || CURRENT_ACCOUNT_NAME();
```

Use whichever format works when you test the connection.

### Step 3: Find Your Warehouse Name

The trial comes with a default warehouse. Check it:

1. In Snowsight (the web UI), click **Admin** → **Warehouses** in the left sidebar
2. Note the warehouse name (usually `COMPUTE_WH`)

Or run in a worksheet:
```sql
SHOW WAREHOUSES;
```

### Step 4: Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env`:

```bash
# Snowflake connection
SNOWFLAKE_ACCOUNT=xy12345          # from Step 2
SNOWFLAKE_USER=your_username       # the username you signed up with
SNOWFLAKE_PASSWORD=your_password   # the password you set during signup
SNOWFLAKE_WAREHOUSE=COMPUTE_WH    # from Step 3
SNOWFLAKE_DATABASE=DEMO_DB        # the setup script will create this
SNOWFLAKE_SCHEMA=PUBLIC

# For evaluations
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...     # your LangSmith API key
LANGCHAIN_PROJECT=snowflake-examples
OPENAI_API_KEY=sk-...             # for semantic equivalence evaluator
```

### Step 5: Run the Setup Script

The setup script creates the database, tables, and sample data automatically:

```bash
uv sync

# Tables + sample data only (for text-to-sql examples)
uv run python setup_snowflake.py

# Or also create Cortex Search service (for cortex_search.py)
uv run python setup_snowflake.py --cortex
```

You should see:
```
Connecting to Snowflake...
Connected as YOUR_USER

Creating tables and loading data...
  [1/8] OK: CREATE DATABASE IF NOT EXISTS DEMO_DB
  ...
  [8/8] OK: INSERT INTO CUSTOMERS VALUES

Verifying...
  SALES: 10 rows
  CUSTOMERS: 5 rows

Done.
```

### Troubleshooting Connection Issues

**"250001: Could not connect to Snowflake backend"**
- Your account identifier is wrong. Try the full locator format: `orgname-accountname`
- Run `SELECT CURRENT_ORGANIZATION_NAME() || '-' || CURRENT_ACCOUNT_NAME();` in a worksheet

**"Incorrect username or password"**
- Make sure you're using the Snowflake username, not your email address
- Passwords are case-sensitive

**"No active warehouse"**
- Set `SNOWFLAKE_WAREHOUSE=COMPUTE_WH` in `.env`
- Or check your actual warehouse name: `SHOW WAREHOUSES;`

## Examples

### 1. Text-to-SQL — `text_to_sql.py`

Converts natural language questions into SQL, executes them, and summarizes results.

```
Question → ChatSnowflake generates SQL → SnowflakeQueryTool executes → ChatSnowflake summarizes
```

```bash
uv run python text_to_sql.py
```

### 2. Cortex Search (RAG) — `cortex_search.py`

Retrieves documents from a Cortex Search service and uses them as context for answer generation.

```
Question → Cortex Search retrieval → ChatSnowflake generates answer from context
```

Requires `--cortex` flag during setup. Run:
```bash
uv run python cortex_search.py
```

### 3. Text-to-SQL Evaluations

Three evaluators demonstrating different techniques:

| Evaluator | Type | What it checks |
|-----------|------|----------------|
| **SQL Syntax Check** | Deterministic | Parses SQL with `sqlparse` to verify valid syntax |
| **Semantic Equivalence** | LLM-as-judge | GPT-4o-mini checks if generated and reference SQL are semantically equivalent |
| **Execution Match** | Execution-based | Runs both queries and compares actual result values (ignoring column aliases and order) |

**Two versions — start local, then move to Snowflake:**

| File | LLM | Execution | Requires |
|------|-----|-----------|----------|
| `eval_text_to_sql_local.py` | ChatOpenAI (gpt-4o-mini) | SQLite (in-memory) | `OPENAI_API_KEY`, `LANGCHAIN_API_KEY` |
| `eval_text_to_sql.py` | ChatSnowflake (Cortex) | SnowflakeQueryTool | Snowflake + above |

```bash
# Start here — validate locally, no Snowflake credits burned
uv run python eval_text_to_sql_local.py

# Run a single evaluator
uv run python eval_text_to_sql_local.py --eval syntax
uv run python eval_text_to_sql_local.py --eval semantic
uv run python eval_text_to_sql_local.py --eval execution

# Once satisfied, run against Snowflake
uv run python eval_text_to_sql.py
```

Results are uploaded to LangSmith.

## Files

| File | Description |
|------|-------------|
| `setup_snowflake.py` | One-time Snowflake setup (creates DB, tables, sample data) |
| `text_to_sql.py` | Text-to-SQL example using Snowflake Cortex |
| `cortex_search.py` | Cortex Search RAG example |
| `eval_text_to_sql_local.py` | Evaluations using OpenAI + SQLite (no Snowflake) |
| `eval_text_to_sql.py` | Evaluations using Snowflake Cortex + SnowflakeQueryTool |
| `.env.example` | Environment variable template |

## Key Components

| Component | Import | Purpose |
|-----------|--------|---------|
| `ChatSnowflake` | `langchain_snowflake` | Chat model (Cortex LLM) |
| `SnowflakeCortexSearchRetriever` | `langchain_snowflake` | RAG retriever over Cortex Search |
| `SnowflakeQueryTool` | `langchain_snowflake` | Execute SQL queries |
| `create_session_from_env` | `langchain_snowflake` | Auth via env vars |

## Customization

- **Model**: Change `model="llama3.1-70b"` to any Cortex-supported model (`claude-3-5-sonnet`, `mistral-large`, etc.)
- **Auth**: `create_session_from_env` uses password auth. For production, use `create_session_from_pat` (PAT) or `create_session_from_key_pair` (RSA key pair)
- **Cortex Search**: Update `service_name` and `content_field` in `cortex_search.py` to match your service
- **Text-to-SQL**: Update `SYSTEM_PROMPT` in `text_to_sql.py` with your actual table schemas
