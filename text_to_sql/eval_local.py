"""
Text-to-SQL Evaluation Suite — LOCAL VERSION (no Snowflake needed)

Uses ChatOpenAI for SQL generation and SQLite for execution matching.
Same evaluators and dataset as eval_text_to_sql.py so you can validate
the pipeline locally before burning Snowflake credits.

Requirements:
  - OPENAI_API_KEY (for SQL generation + semantic equivalence evaluator)
  - LANGCHAIN_API_KEY (for LangSmith dataset/results)

Usage:
  uv run python eval_text_to_sql_local.py
  uv run python eval_text_to_sql_local.py --eval syntax
  uv run python eval_text_to_sql_local.py --eval semantic
  uv run python eval_text_to_sql_local.py --eval execution
"""

import argparse
import json
import sqlite3
import sqlparse
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langsmith import Client, evaluate
from langchain_openai import ChatOpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Local SQLite database with sample data
# ---------------------------------------------------------------------------


def create_local_db() -> sqlite3.Connection:
    """Create an in-memory SQLite DB matching the Snowflake schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE SALES (
            sale_id INTEGER PRIMARY KEY,
            product_name TEXT,
            region TEXT,
            amount DECIMAL(10,2),
            sale_date DATE
        )
    """)
    conn.execute("""
        CREATE TABLE CUSTOMERS (
            customer_id INTEGER PRIMARY KEY,
            name TEXT,
            email TEXT,
            region TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Sample data
    conn.executemany(
        "INSERT INTO SALES VALUES (?, ?, ?, ?, ?)",
        [
            (1, "Widget A", "North", 150.00, "2025-03-01"),
            (2, "Widget B", "South", 200.00, "2025-03-05"),
            (3, "Widget A", "North", 175.00, "2025-03-10"),
            (4, "Gadget X", "East", 300.00, "2025-03-12"),
            (5, "Gadget Y", "West", 250.00, "2025-03-15"),
            (6, "Widget B", "South", 180.00, "2025-03-18"),
            (7, "Gadget X", "East", 320.00, "2025-03-20"),
            (8, "Widget A", "North", 160.00, "2025-03-22"),
            (9, "Gadget Z", "West", 400.00, "2025-03-25"),
            (10, "Widget B", "North", 210.00, "2025-03-28"),
        ],
    )
    conn.executemany(
        "INSERT INTO CUSTOMERS VALUES (?, ?, ?, ?, ?)",
        [
            (1, "Alice", "alice@example.com", "North", "2025-03-01"),
            (2, "Bob", "bob@example.com", "South", "2025-03-10"),
            (3, "Carol", "carol@example.com", "East", "2025-03-20"),
            (4, "Dave", "dave@example.com", "West", "2025-04-01"),
            (5, "Eve", "eve@example.com", "North", "2025-04-05"),
        ],
    )
    conn.commit()
    return conn


def execute_sql(conn: sqlite3.Connection, sql: str) -> list[dict]:
    """Execute SQL against SQLite and return results as list of dicts."""
    # Adapt Snowflake-specific syntax to SQLite
    adapted = sql.replace("DATEADD(day, -30, CURRENT_DATE())", "DATE('now', '-30 days')")
    adapted = adapted.replace("CURRENT_DATE()", "DATE('now')")
    cursor = conn.execute(adapted)
    columns = [desc[0] for desc in cursor.description] if cursor.description else []
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

DATASET_NAME = "Text-to-SQL Evaluation (Local)"

EXAMPLES = [
    {
        "inputs": {"question": "How many customers are there?"},
        "outputs": {"reference_sql": "SELECT COUNT(*) FROM CUSTOMERS"},
    },
    {
        "inputs": {"question": "What are the top 5 products by total sales?"},
        "outputs": {
            "reference_sql": (
                "SELECT product_name, SUM(amount) AS total "
                "FROM SALES GROUP BY product_name "
                "ORDER BY total DESC LIMIT 5"
            )
        },
    },
    {
        "inputs": {"question": "Show total sales by region"},
        "outputs": {
            "reference_sql": (
                "SELECT region, SUM(amount) AS total_sales "
                "FROM SALES GROUP BY region ORDER BY total_sales DESC"
            )
        },
    },
    {
        "inputs": {"question": "Which customers signed up in the last 30 days?"},
        "outputs": {
            "reference_sql": (
                "SELECT name, email, created_at FROM CUSTOMERS "
                "WHERE created_at >= DATEADD(day, -30, CURRENT_DATE()) "
                "ORDER BY created_at DESC"
            )
        },
    },
    {
        "inputs": {"question": "What is the average sale amount per region?"},
        "outputs": {
            "reference_sql": (
                "SELECT region, AVG(amount) AS avg_amount "
                "FROM SALES GROUP BY region"
            )
        },
    },
]

# ---------------------------------------------------------------------------
# System prompt — same schema, but note SQLite compatibility
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a SQL expert. Given a natural language question,
generate a valid SQL query to answer it.

Available tables:

  SALES (
    sale_id INT,
    product_name VARCHAR,
    region VARCHAR,
    amount DECIMAL(10,2),
    sale_date DATE
  )

  CUSTOMERS (
    customer_id INT,
    name VARCHAR,
    email VARCHAR,
    region VARCHAR,
    created_at TIMESTAMP
  )

Rules:
- Generate valid SQL (no trailing semicolons)
- Use standard SQL syntax
- Limit results to 20 rows unless asked otherwise
- For date math use: DATE('now', '-30 days') instead of DATEADD
- After getting results, summarize them in plain English
"""

# ---------------------------------------------------------------------------
# Run function — agent generates and executes SQL
# ---------------------------------------------------------------------------


def make_run_fn(llm):
    """Create a run function that generates SQL via ChatOpenAI."""
    def run_fn(inputs: dict) -> dict:
        response = llm.invoke([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": inputs["question"]},
        ])
        sql = response.content.strip().removeprefix("```sql").removeprefix("```").removesuffix("```").strip()
        return {"generated_sql": sql}

    return run_fn


# ---------------------------------------------------------------------------
# Evaluator 1: SQL Syntax Check (deterministic)
# ---------------------------------------------------------------------------


def sql_syntax_check(run, example):
    """Checks if the generated SQL is syntactically valid using sqlparse."""
    outputs = run.outputs if hasattr(run, "outputs") else run.get("outputs", {}) or {}
    sql = outputs.get("generated_sql", "")

    if not sql.strip():
        return {"score": 0, "comment": "Empty SQL"}

    parsed = sqlparse.parse(sql)
    if not parsed or not parsed[0].tokens:
        return {"score": 0, "comment": "Failed to parse SQL"}

    first_token = parsed[0].token_first(skip_cm=True, skip_ws=True)
    valid_starts = {"SELECT", "WITH", "INSERT", "UPDATE", "DELETE", "CREATE", "DROP", "ALTER"}
    if first_token and first_token.ttype is sqlparse.tokens.Keyword.DML:
        return {"score": 1, "comment": f"Valid SQL starting with {first_token.value}"}
    elif first_token and first_token.value.upper() in valid_starts:
        return {"score": 1, "comment": f"Valid SQL starting with {first_token.value}"}

    return {"score": 0, "comment": f"SQL starts with unexpected token: {first_token}"}


# ---------------------------------------------------------------------------
# Evaluator 2: Semantic Equivalence (LLM-as-judge)
# ---------------------------------------------------------------------------


class SemanticGrade(TypedDict):
    reasoning: Annotated[str, ..., "Step-by-step reasoning"]
    equivalent: Annotated[bool, ..., "True if queries are semantically equivalent"]


judge = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(
    SemanticGrade, method="json_schema", strict=True
)

JUDGE_PROMPT = """\
You are a SQL expert. Determine if two SQL queries are semantically equivalent —
meaning they would return the same data (ignoring column aliases, formatting,
and minor syntactic differences like LIMIT when not semantically important).

Reference SQL:
{reference_sql}

Generated SQL:
{generated_sql}

Are these queries semantically equivalent?"""


async def semantic_equivalence(run, example):
    """Uses an LLM to judge whether generated SQL is semantically equivalent to the reference."""
    outputs = run.outputs if hasattr(run, "outputs") else run.get("outputs", {}) or {}
    example_outputs = example.outputs if hasattr(example, "outputs") else example.get("outputs", {}) or {}

    generated = outputs.get("generated_sql", "")
    reference = example_outputs.get("reference_sql", "")

    grade = await judge.ainvoke(
        [
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    reference_sql=reference, generated_sql=generated
                ),
            }
        ]
    )
    return {
        "score": 1 if grade["equivalent"] else 0,
        "comment": grade["reasoning"],
    }


# ---------------------------------------------------------------------------
# Evaluator 3: Execution Match (SQLite — no Snowflake needed)
# ---------------------------------------------------------------------------


def make_execution_match(conn: sqlite3.Connection):
    """Creates an evaluator that executes both queries against local SQLite."""

    def execution_match(run, example):
        outputs = run.outputs if hasattr(run, "outputs") else run.get("outputs", {}) or {}
        example_outputs = example.outputs if hasattr(example, "outputs") else example.get("outputs", {}) or {}

        generated = outputs.get("generated_sql", "")
        reference = example_outputs.get("reference_sql", "")

        try:
            gen_rows = execute_sql(conn, generated)
        except Exception as e:
            return {"score": 0, "comment": f"Generated SQL failed: {e}"}

        try:
            ref_rows = execute_sql(conn, reference)
        except Exception as e:
            return {"score": 0, "comment": f"Reference SQL failed: {e}"}

        # Compare as sets of value-sets per row.
        # Ignores column aliases AND column order, but actual data must match.
        def row_to_comparable(row: dict) -> tuple:
            return tuple(sorted(str(v) for v in row.values()))

        gen_bag = sorted(row_to_comparable(r) for r in gen_rows)
        ref_bag = sorted(row_to_comparable(r) for r in ref_rows)

        if gen_bag == ref_bag:
            return {"score": 1, "comment": f"Match ({len(gen_rows)} rows, ignoring aliases/order)"}

        if len(gen_rows) == len(ref_rows):
            return {
                "score": 0.5,
                "comment": f"Same row count ({len(gen_rows)}) but different values",
            }

        return {
            "score": 0,
            "comment": f"Row count mismatch: generated={len(gen_rows)}, reference={len(ref_rows)}",
        }

    return execution_match


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def ensure_dataset(client: Client):
    datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
    if datasets:
        return datasets[0]

    dataset = client.create_dataset(DATASET_NAME, description="Text-to-SQL evaluation (local, no Snowflake)")
    client.create_examples(
        inputs=[e["inputs"] for e in EXAMPLES],
        outputs=[e["outputs"] for e in EXAMPLES],
        dataset_name=DATASET_NAME,
    )
    print(f"Created dataset '{DATASET_NAME}' with {len(EXAMPLES)} examples")
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval",
        choices=["syntax", "semantic", "execution", "all"],
        default="all",
    )
    args = parser.parse_args()

    client = Client()
    ensure_dataset(client)

    # Local setup — no Snowflake
    conn = create_local_db()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    run_fn = make_run_fn(llm)

    evaluators = []
    if args.eval in ("syntax", "all"):
        evaluators.append(sql_syntax_check)
    if args.eval in ("semantic", "all"):
        evaluators.append(semantic_equivalence)
    if args.eval in ("execution", "all"):
        evaluators.append(make_execution_match(conn))

    print(f"Running {len(evaluators)} evaluator(s) against '{DATASET_NAME}' (local)...")

    results = evaluate(
        run_fn,
        data=DATASET_NAME,
        evaluators=evaluators,
        experiment_prefix="text-to-sql-local",
    )

    print("Done. View results in LangSmith.")


if __name__ == "__main__":
    main()
