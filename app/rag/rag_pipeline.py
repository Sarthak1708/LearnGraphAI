from time import perf_counter

from app.retrieval.vector_search import (
    database_vector_search
)

from app.llm.llm_model import get_llm
from app.llm.prompts import RAG_PROMPT

from app.rag.context_builder import build_context
from app.rag.citation_handler import validate_citations


ABSTENTION_MESSAGE = (
    "I could not find sufficient information "
    "in the uploaded study materials "
    "to answer this question reliably."
)


def generate_rag_answer(
    question: str,
    workspace_id: str,
    top_k: int = 5,
    debug: bool = False
) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    total_start = perf_counter()

    # STEP 1: Retrieve relevant chunks

    retrieval_start = perf_counter()

    results = database_vector_search(
        query=question,
        workspace_id=workspace_id,
        top_k=top_k
    )

    retrieval_time = perf_counter() - retrieval_start

    # STEP 2: Initialize the response

    response = {
        "question": question,
        "answer": ABSTENTION_MESSAGE,
        "status": "insufficient_context",
        "sources": [],
        "retrieved_chunks": len(results),
        "retrieval_time": retrieval_time,
        "generation_time": 0.0,
        "total_time": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0
    }

    # STEP 3: Handle empty retrieval

    if not results:

        response["total_time"] = (
            perf_counter() - total_start
        )

        return response

    # STEP 4: Construct the context

    context, sources = build_context(results)

    # STEP 5: Create the LangChain pipeline

    llm = get_llm()

    chain = RAG_PROMPT | llm

    # STEP 6: Generate the answer

    generation_start = perf_counter()

    llm_response = chain.invoke({
        "context": context,
        "question": question
    })

    generation_time = (
        perf_counter() - generation_start
    )

    answer = str(llm_response.content).strip()

    usage = llm_response.usage_metadata or {}

    response.update({
        "generation_time": generation_time,
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens")
    })

    # STEP 7: Handle model abstention

    if not answer or answer == "INSUFFICIENT_CONTEXT":

        response["total_time"] = (
            perf_counter() - total_start
        )

        return response

    # STEP 8: Validate citation references

    validation = validate_citations(
        answer,
        sources
    )

    # Temporary citation debugging

    if debug and not validation["is_valid"]:

        print("\n" + "=" * 60)
        print("CITATION DEBUG INFORMATION")
        print("=" * 60)

        print("\nRaw LLM answer:")
        print(answer)

        print("\nAvailable source IDs:")
        print([
            source["source_id"]
            for source in sources
        ])

        print("\nExtracted citation IDs:")
        print(validation["cited_ids"])

        print("\nInvalid citation IDs:")
        print(validation["invalid_ids"])

        print("\nFinish reason:")
        print(
            llm_response.response_metadata.get(
                "finish_reason",
                "Unknown"
            )
        )

        print("=" * 60)

    if not validation["is_valid"]:

        response["status"] = "invalid_citations"

        response["answer"] = (
            "The generated answer could not be "
            "verified against the retrieved "
            "source references."
        )

    else:

        response["status"] = "success"
        response["answer"] = answer

        response["sources"] = (
            validation["cited_sources"]
        )

    # STEP 9: Record total execution time

    response["total_time"] = (
        perf_counter() - total_start
    )

    return response