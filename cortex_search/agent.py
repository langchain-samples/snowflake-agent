"""
Example: LangGraph + Snowflake Cortex Search (RAG)

Uses a LangGraph StateGraph with ChatSnowflake for answer generation and
SnowflakeCortexSearchRetriever for document retrieval.

Demonstrates:
  1. Basic search — unfiltered retrieval
  2. Filtered search — narrow by region attribute
  3. Regional comparison — same question across different filters

Prerequisites:
  - Run: uv run python setup_snowflake.py --cortex
  - Snowflake credentials in .env
"""

from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_snowflake import (
    ChatSnowflake,
    SnowflakeCortexSearchRetriever,
    create_session_from_env,
)

load_dotenv()

RAG_SYSTEM_PROMPT = """\
Answer the user's question based only on the following context.
If the context doesn't contain the answer, say so.
Always cite which documents your answer is based on.

Context:
{context}"""


class State(TypedDict):
    question: str
    documents: list[str]
    context: str
    answer: str


def make_graph(session, filter_dict=None):
    llm = ChatSnowflake(
        session=session,
        model="llama3.1-70b",
        temperature=0.1,
        max_tokens=1024,
    )

    retriever = SnowflakeCortexSearchRetriever(
        session=session,
        service_name="DEMO_DB.PUBLIC.MY_SEARCH_SERVICE",
        schema="PUBLIC",
        k=5,
        content_field="TRANSCRIPT_TEXT",
        filter_dict=filter_dict,
    )

    def retrieve(state: State) -> dict:
        docs = retriever.invoke(state["question"])
        doc_texts = [doc.page_content for doc in docs]
        context = "\n\n".join(f"[Doc {i}] {t}" for i, t in enumerate(doc_texts, 1))
        return {"documents": doc_texts, "context": context}

    def generate(state: State) -> dict:
        system_msg = RAG_SYSTEM_PROMPT.format(context=state["context"])
        response = llm.invoke([
            {"role": "system", "content": system_msg},
            {"role": "user", "content": state["question"]},
        ])
        return {"answer": response.content}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def main():
    session = create_session_from_env()

    # --- 1. Basic search (all regions) ---
    print("=" * 60)
    print("1. BASIC SEARCH (all regions)")
    print("=" * 60)

    app = make_graph(session)
    result = app.invoke({"question": "What are the key topics discussed in our documents?"})
    print(f"Retrieved {len(result['documents'])} documents")
    print(f"Answer: {result['answer']}\n")

    # --- 2. Filtered search (North region only) ---
    print("=" * 60)
    print("2. FILTERED SEARCH (North region only)")
    print("=" * 60)

    app_north = make_graph(session, filter_dict={"@eq": {"region": "North"}})
    result = app_north.invoke({"question": "What happened in this region?"})
    for doc in result["documents"]:
        print(f"  - {doc[:80]}")
    print(f"Answer: {result['answer']}\n")

    # --- 3. Compare across regions ---
    print("=" * 60)
    print("3. REGIONAL COMPARISON")
    print("=" * 60)

    for region in ["North", "East", "West", "South"]:
        app_region = make_graph(session, filter_dict={"@eq": {"region": region}})
        result = app_region.invoke({"question": "What are the highlights?"})
        print(f"[{region}] {result['answer'][:120]}")


if __name__ == "__main__":
    main()
