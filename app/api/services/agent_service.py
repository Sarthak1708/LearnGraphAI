
from functools import lru_cache
from time import perf_counter

from app.agents.graph import (
    build_agent_graph
)

from app.agents.state import (
    create_initial_state
)

from app.api.services.workspace_service import (
    get_workspace
)


class AgentExecutionError(Exception):
    pass


class QuizEndpointRequiredError(Exception):
    pass


@lru_cache(maxsize=1)
def get_agent_graph():

    return build_agent_graph()


def format_sources(
    sources: list[dict]
) -> list[dict]:

    formatted_sources = []

    for source in sources:

        formatted_sources.append({

            "source_id": source["source_id"],

            "source": source["source"],

            "source_type": source["source_type"],

            "location": source["location"],

            "page_number": source.get(
                "page_number"
            ),

            "slide_number": source.get(
                "slide_number"
            ),

            "start_time": source.get(
                "start_time"
            ),

            "end_time": source.get(
                "end_time"
            ),

            "source_url": source.get(
                "source_url"
            )
        })

    return formatted_sources


def build_chat_response(
    state: dict,
    total_time: float
) -> dict:

    sources = []

    if state["status"] == "success":

        sources = format_sources(
            state["sources"]
        )

    return {

        "status": state["status"],

        "intent": state["intent"],

        "question": state["question"],

        "answer": state["answer"],

        "search_query": state["search_query"],

        "retrieval_mode": state["retrieval_mode"],

        "context_sufficient": state[
            "context_sufficient"
        ],

        "sources": sources,

        "metrics": {

            "retrieval_time": round(
                state["retrieval_time"], 4
            ),

            "generation_time": round(
                state["generation_time"], 4
            ),

            "total_time": round(
                total_time, 4
            ),

            "input_tokens": state[
                "input_tokens"
            ],

            "output_tokens": state[
                "output_tokens"
            ],

            "total_tokens": state[
                "total_tokens"
            ],

            "retrieved_chunks": len(
                state["retrieved_chunks"]
            ),

            "retry_count": state[
                "retry_count"
            ]
        },

        "execution_trace": list(
            state["execution_trace"]
        )
    }


def run_agent(
    workspace_id: str,
    question: str,
    retrieval_mode: str = "advanced",
    top_k: int = 5
) -> tuple[dict, float]:

    # Verify that the workspace exists

    get_workspace(workspace_id)

    # Initialize LangGraph state

    initial_state = create_initial_state(
        question=question,
        workspace_id=workspace_id,
        retrieval_mode=retrieval_mode,
        top_k=top_k
    )

    start_time = perf_counter()

    try:

        graph = get_agent_graph()

        result = graph.invoke(
            initial_state
        )

    except Exception as error:

        raise AgentExecutionError(
            "Agent execution failed."
        ) from error

    total_time = (
        perf_counter() - start_time
    )

    return result, total_time


def process_chat(
    workspace_id: str,
    question: str,
    retrieval_mode: str = "advanced",
    top_k: int = 5
) -> dict:

    result, total_time = run_agent(
        workspace_id=workspace_id,
        question=question,
        retrieval_mode=retrieval_mode,
        top_k=top_k
    )

    # Quiz answers must not be exposed through
    # the general chat endpoint.

    if result["intent"] == "quiz":

        raise QuizEndpointRequiredError(
            "Please use the quiz generation endpoint "
            "for MCQ requests."
        )

    # Handle internal graph failures

    allowed_statuses = {
        "success",
        "insufficient_context",
        "unsupported",
        "unsupported_intent"
    }

    if result["status"] not in allowed_statuses:

        raise AgentExecutionError(
            "The agent could not complete the request."
        )

    return build_chat_response(
        state=result,
        total_time=total_time
    )
