"""
Example: LangGraph + Snowflake Text-to-SQL

Uses a LangGraph StateGraph with ChatSnowflake for SQL generation and
SnowflakeQueryTool for execution. The graph handles the full flow:
  generate SQL → execute → summarize results

Prerequisites:
  - Run: uv run python setup_snowflake.py
  - Snowflake credentials in .env
"""

from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_snowflake import (
    ChatSnowflake,
    SnowflakeQueryTool,
    create_session_from_env,
)

load_dotenv()

SQL_SYSTEM_PROMPT = """\
You are a SQL expert for Snowflake. Given a natural language question,
generate a valid Snowflake SQL query to answer it.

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
- Return ONLY the SQL query, no explanation
- Use Snowflake SQL syntax
- Do not use trailing semicolons
- Limit results to 20 rows unless asked otherwise
"""


class State(TypedDict):
    question: str
    sql: str
    results: str
    answer: str


def make_graph(session):
    llm = ChatSnowflake(
        session=session,
        model="llama3.1-70b",
        temperature=0.0,
        max_tokens=512,
    )
    query_tool = SnowflakeQueryTool(session=session, schema="PUBLIC")

    def generate_sql(state: State) -> dict:
        response = llm.invoke([
            {"role": "system", "content": SQL_SYSTEM_PROMPT},
            {"role": "user", "content": state["question"]},
        ])
        sql = response.content.strip().removeprefix("```sql").removeprefix("```").removesuffix("```").strip().rstrip(";")
        return {"sql": sql}

    def execute_sql(state: State) -> dict:
        result = query_tool.invoke({"query": state["sql"]})
        return {"results": result}

    def summarize(state: State) -> dict:
        response = llm.invoke([
            {"role": "system", "content": "Summarize the following SQL query results in plain English."},
            {"role": "user", "content": f"Question: {state['question']}\nSQL: {state['sql']}\nResults: {state['results']}"},
        ])
        return {"answer": response.content}

    graph = StateGraph(State)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("execute_sql", execute_sql)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, "generate_sql")
    graph.add_edge("generate_sql", "execute_sql")
    graph.add_edge("execute_sql", "summarize")
    graph.add_edge("summarize", END)

    return graph.compile()


def main():
    session = create_session_from_env()
    app = make_graph(session)

    questions = [
        "What are the top 5 products by total sales amount?",
        "How many customers are in each region?",
    ]

    for question in questions:
        print(f"\n{'=' * 60}")
        print(f"Question: {question}")
        print("=" * 60)

        result = app.invoke({"question": question})
        print(f"SQL: {result['sql']}")
        print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    main()
