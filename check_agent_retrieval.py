
from time import perf_counter

from langgraph.graph import StateGraph, START, END

from app.agents.state import (
    AgentState,
    create_initial_state
)

from app.agents.nodes.intent_node import intent_node
from app.agents.nodes.retrieval_node import retrieval_node
from app.agents.nodes.relevance_node import relevance_node

from app.agents.routing import route_intent

from app.database.supabase_client import get_supabase_client
from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.reranker_model import get_reranker_model

from app.utils.source_formatter import format_citation


WORKSPACE_NAME = "Machine Learning"


def get_workspace_id():

    client = get_supabase_client()

    result = (
        client.table("workspaces")
        .select("id")
        .eq("name", WORKSPACE_NAME)
        .limit(1)
        .execute()
    )

    if not result.data:

        raise ValueError(
            f"Workspace not found: {WORKSPACE_NAME}"
        )

    return result.data[0]["id"]


def unsupported_handler(state: AgentState):

    return {
        "status": "unsupported",

        "answer": (
            "This request is outside the scope "
            "of LearnGraph AI."
        ),

        "execution_trace": [
            *state["execution_trace"],
            "unsupported_handler"
        ]
    }


def route_after_retrieval(state: AgentState):

    if state["status"] == "retrieval_error":
        return "error"

    return "assess"


def build_retrieval_graph():

    workflow = StateGraph(AgentState)

    workflow.add_node(
        "classify_intent",
        intent_node
    )

    workflow.add_node(
        "retrieve",
        retrieval_node
    )

    workflow.add_node(
        "assess_relevance",
        relevance_node
    )

    workflow.add_node(
        "unsupported_handler",
        unsupported_handler
    )

    workflow.add_edge(
        START,
        "classify_intent"
    )

    workflow.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "qa": "retrieve",
            "notes": "retrieve",
            "quiz": "retrieve",
            "unsupported": "unsupported_handler",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "assess": "assess_relevance",
            "error": END
        }
    )

    workflow.add_edge(
        "assess_relevance",
        END
    )

    workflow.add_edge(
        "unsupported_handler",
        END
    )

    return workflow.compile()


def display_result(result, elapsed):

    print("\n" + "=" * 60)
    print("AGENT RETRIEVAL RESULT")
    print("=" * 60)

    print("Question:", result["question"])
    print("Intent:", result["intent"])
    print("Status:", result["status"])
    print("Search query:", result["search_query"])
    print("Retrieval mode:", result["retrieval_mode"])

    print(
        "Retrieved chunks:",
        len(result["retrieved_chunks"])
    )

    print(
        "Context sufficient:",
        result["context_sufficient"]
    )

    print(
        "Relevance reason:",
        result["relevance_reason"]
    )

    if result["answer"]:
        print("Message:", result["answer"])

    print("\nRETRIEVED SOURCES")

    for source in result["sources"]:

        print(format_citation(source))

        score = source.get("reranker_score")

        if score is not None:
            print(f"Reranker score: {score:.4f}")

    print("\nPERFORMANCE")

    print(
        f"Retrieval time: "
        f"{result['retrieval_time']:.4f}s"
    )

    print(f"Total execution time: {elapsed:.4f}s")

    print("\nEXECUTION TRACE")

    for index, node in enumerate(
        result["execution_trace"],
        start=1
    ):

        print(f"{index}. {node}")

    print("=" * 60)


def main():

    print("Loading workspace...")

    workspace_id = get_workspace_id()

    print("Loading embedding model...")
    get_embedding_model()

    print("Loading reranker model...")
    get_reranker_model()

    graph = build_retrieval_graph()

    print("\n" + "=" * 60)
    print("LEARNGRAPH AI - RETRIEVAL AND RELEVANCE")
    print("=" * 60)

    print("Workspace:", WORKSPACE_NAME)
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter request: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        initial_state = create_initial_state(
            question=question,
            workspace_id=workspace_id,
            retrieval_mode="advanced",
            top_k=5
        )

        start = perf_counter()

        result = graph.invoke(initial_state)

        elapsed = perf_counter() - start

        display_result(result, elapsed)


if __name__ == "__main__":
    main()
