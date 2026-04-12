"""
Cortex Search Evaluation Suite

Three evaluators for RAG retrieval quality:
  1. Retrieval Relevance  — LLM-as-judge, are the retrieved docs relevant to the query?
  2. Answer Faithfulness  — LLM-as-judge, is the answer grounded in the retrieved context?
  3. Document Recall      — deterministic, did we retrieve the expected documents?

Usage:
  uv run python eval_cortex_search.py
  uv run python eval_cortex_search.py --eval relevance
  uv run python eval_cortex_search.py --eval faithfulness
  uv run python eval_cortex_search.py --eval recall
"""

import argparse
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langsmith import Client, evaluate
from langchain_openai import ChatOpenAI
from langchain_snowflake import create_session_from_env
from agent import make_graph

load_dotenv()

# ---------------------------------------------------------------------------
# Dataset — query / expected docs / filter pairs
# ---------------------------------------------------------------------------

DATASET_NAME = "Cortex Search Evaluation"

EXAMPLES = [
    {
        "inputs": {
            "question": "What happened with sales targets?",
            "filter_dict": None,
        },
        "outputs": {
            "expected_fragments": ["Q1 sales exceeded targets", "North region"],
        },
    },
    {
        "inputs": {
            "question": "What happened in the North region?",
            "filter_dict": {"@eq": {"region": "North"}},
        },
        "outputs": {
            "expected_fragments": ["Q1 sales exceeded targets", "North region", "15%"],
        },
    },
    {
        "inputs": {
            "question": "Tell me about supply chain problems",
            "filter_dict": None,
        },
        "outputs": {
            "expected_fragments": ["Supply chain issues", "South region"],
        },
    },
    {
        "inputs": {
            "question": "What new products were launched?",
            "filter_dict": {"@eq": {"region": "West"}},
        },
        "outputs": {
            "expected_fragments": ["new product lines", "West region"],
        },
    },
    {
        "inputs": {
            "question": "How did enterprise accounts perform?",
            "filter_dict": None,
        },
        "outputs": {
            "expected_fragments": ["enterprise accounts", "20% growth", "East"],
        },
    },
]

# ---------------------------------------------------------------------------
# Run function — uses the same LangGraph from agent.py
# ---------------------------------------------------------------------------


def make_run_fn(session):
    def run_fn(inputs: dict) -> dict:
        filter_dict = inputs.get("filter_dict")
        app = make_graph(session, filter_dict=filter_dict)

        question = inputs["question"]
        result = app.invoke({"question": question})

        return {
            "answer": result["answer"],
            "retrieved_docs": result["documents"],
            "context": result["context"],
            "num_docs": len(result["documents"]),
        }

    return run_fn


# ---------------------------------------------------------------------------
# Evaluator 1: Retrieval Relevance (LLM-as-judge)
# ---------------------------------------------------------------------------


class RelevanceGrade(TypedDict):
    reasoning: Annotated[str, ..., "Step-by-step reasoning"]
    relevant: Annotated[bool, ..., "True if retrieved docs are relevant to the query"]


relevance_judge = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(
    RelevanceGrade, method="json_schema", strict=True
)

RELEVANCE_PROMPT = """\
You are evaluating a retrieval system. Given a question and the retrieved documents,
determine if the documents are relevant to answering the question.

Documents don't need to fully answer the question, but they should contain
information related to the query topic.

Question: {question}

Retrieved Documents:
{docs}

Are the retrieved documents relevant to the question?"""


async def retrieval_relevance(run, example):
    """Checks if retrieved documents are relevant to the query."""
    outputs = run.outputs if hasattr(run, "outputs") else run.get("outputs", {}) or {}
    inputs = run.inputs if hasattr(run, "inputs") else run.get("inputs", {}) or {}

    docs = outputs.get("retrieved_docs", [])
    question = inputs.get("question", "")

    if not docs:
        return {"score": 0, "comment": "No documents retrieved"}

    docs_text = "\n---\n".join(docs)
    grade = await relevance_judge.ainvoke([{
        "role": "user",
        "content": RELEVANCE_PROMPT.format(question=question, docs=docs_text),
    }])

    return {
        "score": 1 if grade["relevant"] else 0,
        "comment": grade["reasoning"],
    }


# ---------------------------------------------------------------------------
# Evaluator 2: Answer Faithfulness (LLM-as-judge)
# ---------------------------------------------------------------------------


class FaithfulnessGrade(TypedDict):
    reasoning: Annotated[str, ..., "Step-by-step reasoning"]
    faithful: Annotated[bool, ..., "True if the answer is grounded in the context"]


faithfulness_judge = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(
    FaithfulnessGrade, method="json_schema", strict=True
)

FAITHFULNESS_PROMPT = """\
You are evaluating whether an answer is faithful to the provided context.
The answer should only contain information that is supported by the context.
It should not hallucinate or add information not present in the context.

Context:
{context}

Answer:
{answer}

Is the answer faithful to (grounded in) the context?"""


async def answer_faithfulness(run, example):
    """Checks if the generated answer is grounded in the retrieved context."""
    outputs = run.outputs if hasattr(run, "outputs") else run.get("outputs", {}) or {}

    answer = outputs.get("answer", "")
    context = outputs.get("context", "")

    if not answer:
        return {"score": 0, "comment": "No answer generated"}

    grade = await faithfulness_judge.ainvoke([{
        "role": "user",
        "content": FAITHFULNESS_PROMPT.format(context=context, answer=answer),
    }])

    return {
        "score": 1 if grade["faithful"] else 0,
        "comment": grade["reasoning"],
    }


# ---------------------------------------------------------------------------
# Evaluator 3: Document Recall (deterministic)
# ---------------------------------------------------------------------------


def document_recall(run, example):
    """Checks if expected content fragments appear in the retrieved documents."""
    outputs = run.outputs if hasattr(run, "outputs") else run.get("outputs", {}) or {}
    example_outputs = example.outputs if hasattr(example, "outputs") else example.get("outputs", {}) or {}

    retrieved = outputs.get("retrieved_docs", [])
    expected_fragments = example_outputs.get("expected_fragments", [])

    if not expected_fragments:
        return {"score": 1, "comment": "No expected fragments to check"}

    combined = " ".join(retrieved).lower()
    found = [f for f in expected_fragments if f.lower() in combined]
    score = len(found) / len(expected_fragments)

    missing = [f for f in expected_fragments if f.lower() not in combined]
    if missing:
        comment = f"Found {len(found)}/{len(expected_fragments)}. Missing: {missing}"
    else:
        comment = f"All {len(expected_fragments)} expected fragments found"

    return {"score": round(score, 2), "comment": comment}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def ensure_dataset(client: Client):
    datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
    if datasets:
        return datasets[0]

    dataset = client.create_dataset(DATASET_NAME, description="Cortex Search RAG evaluation")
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
        choices=["relevance", "faithfulness", "recall", "all"],
        default="all",
    )
    args = parser.parse_args()

    client = Client()
    ensure_dataset(client)

    session = create_session_from_env()
    run_fn = make_run_fn(session)

    evaluators = []
    if args.eval in ("relevance", "all"):
        evaluators.append(retrieval_relevance)
    if args.eval in ("faithfulness", "all"):
        evaluators.append(answer_faithfulness)
    if args.eval in ("recall", "all"):
        evaluators.append(document_recall)

    print(f"Running {len(evaluators)} evaluator(s) against '{DATASET_NAME}'...")

    results = evaluate(
        run_fn,
        data=DATASET_NAME,
        evaluators=evaluators,
        experiment_prefix="cortex-search-eval",
    )

    print("Done. View results in LangSmith.")


if __name__ == "__main__":
    main()
