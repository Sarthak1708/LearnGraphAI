import logging
from time import perf_counter

from app.agents.state import AgentState
from app.retrieval.retrieval_manager import retrieve_documents
from app.rag.context_builder import build_context


logger = logging.getLogger(__name__)


def retrieval_node(state: AgentState) -> dict:

    start = perf_counter()

    try:

        retrieved_chunks = retrieve_documents(
            query=state["search_query"],
            workspace_id=state["workspace_id"],
            top_k=state["top_k"],
            mode=state["retrieval_mode"]
        )

        if retrieved_chunks:

            context, sources = build_context(
                retrieved_chunks
            )

        else:

            context = ""
            sources = []

    except Exception as e:

        elapsed = perf_counter() - start

        logger.error(
            "Retrieval failed: %s",
            type(e).__name__
        )

        return {
            "retrieved_chunks": [],
            "context": "",
            "sources": [],
            "context_sufficient": False,
            "relevance_reason": "",

            "status": "retrieval_error",

            "answer": (
                "Unable to retrieve information "
                "from the uploaded sources."
            ),

            "retrieval_time": (
                state["retrieval_time"] + elapsed
            ),

            "execution_trace": [
                *state["execution_trace"],
                "retrieve_failed"
            ]
        }

    elapsed = perf_counter() - start

    return {
        "retrieved_chunks": retrieved_chunks,

        "context": context,

        "sources": sources,

        "context_sufficient": False,

        "relevance_reason": "",

        "status": "pending",

        "retrieval_time": (
            state["retrieval_time"] + elapsed
        ),

        "execution_trace": [
            *state["execution_trace"],
            "retrieve"
        ]
    }