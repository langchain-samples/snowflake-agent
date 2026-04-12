"""
Text-to-SQL Evaluation Suite

Three evaluators demonstrating different techniques:
  1. SQL Syntax Check    — deterministic, validates SQL parses correctly
  2. Semantic Equivalence — LLM-as-judge, checks if generated SQL means the same thing
  3. Execution Match      — runs both queries against Snowflake and compares results

Usage:
  # Run all evaluators against the dataset
  uv run python eval_text_to_sql.py

  # Or run a single evaluator
  uv run python eval_text_to_sql.py --eval syntax
  uv run python eval_text_to_sql.py --eval semantic
  uv run python eval_text_to_sql.py --eval execution
"""

import argparse
import json
import sqlparse
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langsmith import Client, evaluate
from langchain_openai import ChatOpenAI
from langchain_snowflake import (
    SnowflakeQueryTool,
    create_session_from_env,
)
from agent import make_graph

load_dotenv()

# ---------------------------------------------------------------------------
# Dataset — question / reference SQL pairs
# ---------------------------------------------------------------------------

DATASET_NAME = "Text-to-SQL Evaluation"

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
        "inputs": {
            "question": "Which customers signed up in the last 30 days?"
        },
        "outputs": {
            "reference_sql": (
                "SELECT name, email, created_at FROM CUSTOMERS "
                "WHERE created_at >= DATEADD(day, -30, CURRENT_DATE()) "
                "ORDER BY created_at DESC"
            )
        },
    },
    {
        "inputs": {
            "question": "What is the average sale amount per region?"
        },
        "outputs": {
            "reference_sql": (
                "SELECT region, AVG(amount) AS avg_amount "
                "FROM SALES GROUP BY region"
            )
        },
    },
]

# ---------------------------------------------------------------------------
# System prompt (same as text_to_sql.py)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Run function — uses the same LangGraph from agent.py
# ---------------------------------------------------------------------------


def make_run_fn(session):
    """Create a run function using the agent graph."""
    app = make_graph(session)

    def run_fn(inputs: dict) -> dict:
        result = app.invoke({"question": inputs["question"]})
        return {"generated_sql": result["sql"]}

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

    # Check it starts with a valid SQL keyword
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
# Evaluator 3: Execution Match (runs both queries against Snowflake)
# ---------------------------------------------------------------------------


def make_execution_match(query_tool):
    """Creates an evaluator that executes both queries and compares results."""

    def execution_match(run, example):
        """Executes generated and reference SQL against Snowflake, compares output."""
        outputs = run.outputs if hasattr(run, "outputs") else run.get("outputs", {}) or {}
        example_outputs = example.outputs if hasattr(example, "outputs") else example.get("outputs", {}) or {}

        generated = outputs.get("generated_sql", "").rstrip(";")
        reference = example_outputs.get("reference_sql", "").rstrip(";")

        try:
            gen_result = query_tool.invoke({"query": generated})
        except Exception as e:
            return {"score": 0, "comment": f"Generated SQL failed to execute: {e}"}

        try:
            ref_result = query_tool.invoke({"query": reference})
        except Exception as e:
            return {"score": 0, "comment": f"Reference SQL failed to execute: {e}"}

        # Parse results for comparison
        try:
            gen_data = json.loads(gen_result) if isinstance(gen_result, str) else gen_result
            ref_data = json.loads(ref_result) if isinstance(ref_result, str) else ref_result
        except (json.JSONDecodeError, TypeError):
            gen_data = gen_result
            ref_data = ref_result

        if gen_data == ref_data:
            return {"score": 1, "comment": "Results match exactly"}

        # Extract rows — SnowflakeQueryTool returns {"results": [...], "row_count": N}
        gen_rows = gen_data.get("results", gen_data.get("rows", gen_data)) if isinstance(gen_data, dict) else gen_data
        ref_rows = ref_data.get("results", ref_data.get("rows", ref_data)) if isinstance(ref_data, dict) else ref_data

        if isinstance(gen_rows, list) and isinstance(ref_rows, list):
            # Compare as sets of value-sets per row.
            # Ignores column aliases AND column order, but actual data must match.
            def row_to_comparable(row) -> tuple:
                vals = row.values() if isinstance(row, dict) else row
                return tuple(sorted(str(v) for v in vals))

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

        return {"score": 0, "comment": "Results differ"}

    return execution_match


# ---------------------------------------------------------------------------
# Main — create dataset and run evaluation
# ---------------------------------------------------------------------------


def ensure_dataset(client: Client):
    """Create or update the evaluation dataset."""
    datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
    if datasets:
        return datasets[0]

    dataset = client.create_dataset(DATASET_NAME, description="Text-to-SQL evaluation pairs")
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
        help="Which evaluator(s) to run",
    )
    args = parser.parse_args()

    client = Client()
    ensure_dataset(client)

    session = create_session_from_env()
    query_tool = SnowflakeQueryTool(session=session, schema="PUBLIC")

    run_fn = make_run_fn(session)

    # Pick evaluators
    evaluators = []
    if args.eval in ("syntax", "all"):
        evaluators.append(sql_syntax_check)
    if args.eval in ("semantic", "all"):
        evaluators.append(semantic_equivalence)
    if args.eval in ("execution", "all"):
        evaluators.append(make_execution_match(query_tool))

    print(f"Running {len(evaluators)} evaluator(s) against '{DATASET_NAME}'...")

    results = evaluate(
        run_fn,
        data=DATASET_NAME,
        evaluators=evaluators,
        experiment_prefix="text-to-sql-eval",
    )

    print("Done. View results in LangSmith.")


if __name__ == "__main__":
    main()
