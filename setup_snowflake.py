"""
One-time Snowflake setup script.

Creates the database, tables, sample data, and (optionally) a Cortex Search
service needed to run the examples.

Prerequisites:
  - Snowflake credentials in .env (copy from .env.example)
  - uv sync

Usage:
  uv run python setup_snowflake.py              # tables only
  uv run python setup_snowflake.py --cortex     # tables + Cortex Search service
"""

import argparse
from dotenv import load_dotenv
from langchain_snowflake import create_session_from_env

load_dotenv()

SETUP_SQL = [
    "CREATE DATABASE IF NOT EXISTS DEMO_DB",
    "CREATE SCHEMA IF NOT EXISTS DEMO_DB.PUBLIC",
    "USE DATABASE DEMO_DB",
    "USE SCHEMA PUBLIC",
    # -- Tables --
    """
    CREATE OR REPLACE TABLE SALES (
        sale_id INT,
        product_name VARCHAR,
        region VARCHAR,
        amount DECIMAL(10,2),
        sale_date DATE
    )
    """,
    """
    CREATE OR REPLACE TABLE CUSTOMERS (
        customer_id INT,
        name VARCHAR,
        email VARCHAR,
        region VARCHAR,
        created_at TIMESTAMP
    )
    """,
    # -- Sample data --
    """
    INSERT INTO SALES VALUES
        (1, 'Widget A', 'North', 150.00, '2025-03-01'),
        (2, 'Widget B', 'South', 200.00, '2025-03-05'),
        (3, 'Widget A', 'North', 175.00, '2025-03-10'),
        (4, 'Gadget X', 'East', 300.00, '2025-03-12'),
        (5, 'Gadget Y', 'West', 250.00, '2025-03-15'),
        (6, 'Widget B', 'South', 180.00, '2025-03-18'),
        (7, 'Gadget X', 'East', 320.00, '2025-03-20'),
        (8, 'Widget A', 'North', 160.00, '2025-03-22'),
        (9, 'Gadget Z', 'West', 400.00, '2025-03-25'),
        (10, 'Widget B', 'North', 210.00, '2025-03-28')
    """,
    """
    INSERT INTO CUSTOMERS VALUES
        (1, 'Alice', 'alice@example.com', 'North', '2025-03-01'),
        (2, 'Bob', 'bob@example.com', 'South', '2025-03-10'),
        (3, 'Carol', 'carol@example.com', 'East', '2025-03-20'),
        (4, 'Dave', 'dave@example.com', 'West', '2025-04-01'),
        (5, 'Eve', 'eve@example.com', 'North', '2025-04-05')
    """,
]

CORTEX_SQL = [
    "USE DATABASE DEMO_DB",
    "USE SCHEMA PUBLIC",
    """
    CREATE OR REPLACE TABLE DOCUMENTS (
        document_id INT,
        transcript_text VARCHAR,
        region VARCHAR
    )
    """,
    """
    INSERT INTO DOCUMENTS VALUES
        (1, 'Q1 sales exceeded targets in the North region by 15%.', 'North'),
        (2, 'Customer satisfaction improved across all regions.', 'All'),
        (3, 'The West region launched two new product lines.', 'West'),
        (4, 'Supply chain issues impacted South region deliveries.', 'South'),
        (5, 'East region saw 20% growth in enterprise accounts.', 'East')
    """,
    """
    CREATE OR REPLACE CORTEX SEARCH SERVICE DEMO_DB.PUBLIC.MY_SEARCH_SERVICE
        ON transcript_text
        ATTRIBUTES region
        WAREHOUSE = COMPUTE_WH
        TARGET_LAG = '1 hour'
        AS (
            SELECT transcript_text, region, document_id
            FROM DOCUMENTS
        )
    """,
]

VERIFY_SQL = [
    ("SALES", "SELECT COUNT(*) AS cnt FROM DEMO_DB.PUBLIC.SALES"),
    ("CUSTOMERS", "SELECT COUNT(*) AS cnt FROM DEMO_DB.PUBLIC.CUSTOMERS"),
]

VERIFY_CORTEX_SQL = [
    ("DOCUMENTS", "SELECT COUNT(*) AS cnt FROM DEMO_DB.PUBLIC.DOCUMENTS"),
]


def run_statements(session, statements, label):
    for i, sql in enumerate(statements):
        first_line = sql.strip().split("\n")[0][:60]
        try:
            session.sql(sql.strip()).collect()
            print(f"  [{i+1}/{len(statements)}] OK: {first_line}")
        except Exception as e:
            print(f"  [{i+1}/{len(statements)}] FAILED: {first_line}")
            print(f"    Error: {e}")
            raise


def verify(session, checks):
    for name, sql in checks:
        result = session.sql(sql).collect()
        count = result[0]["CNT"] if result else 0
        print(f"  {name}: {count} rows")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cortex", action="store_true", help="Also create Cortex Search service")
    args = parser.parse_args()

    print("Connecting to Snowflake...")
    session = create_session_from_env()
    print(f"Connected as {session.get_current_user()}\n")

    print("Creating tables and loading data...")
    run_statements(session, SETUP_SQL, "setup")

    if args.cortex:
        print("\nCreating Cortex Search service...")
        run_statements(session, CORTEX_SQL, "cortex")

    print("\nVerifying...")
    verify(session, VERIFY_SQL)
    if args.cortex:
        verify(session, VERIFY_CORTEX_SQL)

    print("\nDone. You can now run:")
    print("  uv run python text_to_sql.py")
    print("  uv run python eval_text_to_sql.py")
    if args.cortex:
        print("  uv run python cortex_search.py")


if __name__ == "__main__":
    main()
