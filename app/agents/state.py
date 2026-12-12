
from typing import TypedDict, Literal

IntentType = Literal[
    "qa",
    "notes",
    "quiz",
    "unsupported"
]

RetrievalMode = Literal[
    "dense",
    "hybrid",
    "advanced"
]

class AgentState(TypedDict):

    # User request
    question: str
    workspace_id: str

    # Intent classification
    intent: IntentType | None

    # Retrieval configuration
    search_query: str
    retrieval_mode: RetrievalMode
    top_k: int

    # Retrieved information
    retrieved_chunks: list[dict]
    context: str
    sources: list[dict]

    # Corrective retrieval
    context_sufficient: bool
    relevance_reason: str
    retry_count: int
    max_retries: int

    # Final response
    answer: str
    status: str

    # Performance tracking
    retrieval_time: float
    generation_time: float

    # Token usage
    input_tokens: int
    output_tokens: int
    total_tokens: int

    # Workflow debugging
    execution_trace: list[str]

def create_initial_state(
    question: str,
    workspace_id: str,
    retrieval_mode: RetrievalMode = "advanced",
    top_k: int = 5
) -> AgentState:

    question = question.strip()
    workspace_id = workspace_id.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if not workspace_id:
        raise ValueError("Workspace ID cannot be empty.")

    if retrieval_mode not in {
        "dense",
        "hybrid",
        "advanced"
    }:
        raise ValueError("Invalid retrieval mode.")

    if not 1 <= top_k <= 100:
        raise ValueError(
            "top_k must be between 1 and 100."
        )

    return {
        "question": question,
        "workspace_id": workspace_id,

        "intent": None,

        "search_query": question,
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,

        "retrieved_chunks": [],
        "context": "",
        "sources": [],

        "context_sufficient": False,
        "relevance_reason": "",
        "retry_count": 0,
        "max_retries": 1,

        "answer": "",
        "status": "pending",

        "retrieval_time": 0.0,
        "generation_time": 0.0,

        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,

        "execution_trace": []
    }