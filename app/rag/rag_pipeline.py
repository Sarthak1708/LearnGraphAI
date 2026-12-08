
from time import perf_counter

from app.retrieval.vector_search import database_vector_search

from app.retrieval.retrieval_manager import (
    retrieve_documents,
    SUPPORTED_MODES
)

from app.rag.context_builder import build_context
from app.rag.citation_handler import validate_citations

from app.llm.llm_model import get_llm
from app.llm.prompts import RAG_PROMPT


def generate_rag_answer(
    question: str,
    workspace_id: str,
    top_k: int = 5,
    debug: bool = False,
    retrieval_mode: str = "dense"
) -> dict:

    # -----------------------------------------
    # 1. Validate inputs
    # -----------------------------------------

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if not 1 <= top_k <= 100:
        raise ValueError(
            "top_k must be between 1 and 100."
        )

    if retrieval_mode not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported retrieval mode: {retrieval_mode}"
        )

    total_start = perf_counter()

    # -----------------------------------------
    # 2. Retrieve relevant chunks
    # -----------------------------------------

    retrieval_start = perf_counter()

    if retrieval_mode == "dense":

        retrieved_chunks = database_vector_search(
            query=question,
            workspace_id=workspace_id,
            top_k=top_k
        )

    else:

        retrieved_chunks = retrieve_documents(
            query=question,
            workspace_id=workspace_id,
            top_k=top_k,
            mode=retrieval_mode
        )

    retrieval_time = perf_counter() - retrieval_start

    # -----------------------------------------
    # 3. Initialize response
    # -----------------------------------------

    response = {
        "answer": (
            "I could not find sufficient information "
            "in the provided sources to answer this question."
        ),
        "status": "insufficient_context",
        "retrieval_mode": retrieval_mode,
        "sources": [],
        "retrieved_chunks": len(retrieved_chunks),
        "retrieval_time": retrieval_time,
        "generation_time": 0.0,
        "total_time": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0
    }

    # Return early if no chunks were retrieved

    if not retrieved_chunks:

        response["total_time"] = (
            perf_counter() - total_start
        )

        return response

    # -----------------------------------------
    # 4. Build context and source references
    # -----------------------------------------

    context, sources = build_context(
        retrieved_chunks
    )

    # -----------------------------------------
    # 5. Generate answer using LLM
    # -----------------------------------------

    llm = get_llm()

    chain = RAG_PROMPT | llm

    generation_start = perf_counter()

    llm_response = chain.invoke({
        "context": context,
        "question": question
    })

    generation_time = (
        perf_counter() - generation_start
    )

    answer = str(llm_response.content).strip()

    response["generation_time"] = generation_time

    # -----------------------------------------
    # 6. Track token consumption
    # -----------------------------------------

    usage = getattr(
        llm_response,
        "usage_metadata",
        None
    ) or {}

    response["input_tokens"] = (
        usage.get("input_tokens", 0)
    )

    response["output_tokens"] = (
        usage.get("output_tokens", 0)
    )

    response["total_tokens"] = usage.get(
        "total_tokens",
        response["input_tokens"]
        + response["output_tokens"]
    )

    # -----------------------------------------
    # 7. Handle insufficient context
    # -----------------------------------------

    if not answer or answer == "INSUFFICIENT_CONTEXT":

        response["total_time"] = (
            perf_counter() - total_start
        )

        return response

    # -----------------------------------------
    # 8. Validate citations
    # -----------------------------------------

    citation_result = validate_citations(
        answer,
        sources
    )

    if not citation_result["is_valid"]:

        response["status"] = "invalid_citations"

        response["answer"] = (
            "The generated answer could not be verified "
            "against the retrieved source references."
        )

        if debug:

            print("\n" + "=" * 60)
            print("CITATION VALIDATION FAILED")
            print("=" * 60)

            print("\nRaw LLM answer:")
            print(answer)

            print(
                "\nCited IDs:",
                citation_result.get("cited_ids", [])
            )

            print(
                "Invalid IDs:",
                citation_result.get("invalid_ids", [])
            )

            print(
                "Available source IDs:",
                [
                    source["source_id"]
                    for source in sources
                ]
            )

            print(
                "Finish reason:",
                llm_response.response_metadata.get(
                    "finish_reason",
                    "Unknown"
                )
            )

        response["total_time"] = (
            perf_counter() - total_start
        )

        return response

    # -----------------------------------------
    # 9. Return successful response
    # -----------------------------------------

    response["answer"] = answer

    response["status"] = "success"

    response["sources"] = (
        citation_result["cited_sources"]
    )

    response["total_time"] = (
        perf_counter() - total_start
    )

    return response
