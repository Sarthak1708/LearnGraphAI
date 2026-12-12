
import pytest

from app.agents.state import create_initial_state

def test_initial_state_question():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    assert state["question"] == "What is PCA?"

def test_initial_search_query():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    assert state["search_query"] == state["question"]

def test_default_retrieval_mode():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    assert state["retrieval_mode"] == "advanced"

def test_default_top_k():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    assert state["top_k"] == 5

def test_initial_retry_configuration():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    assert state["retry_count"] == 0
    assert state["max_retries"] == 1

def test_initial_status():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    assert state["status"] == "pending"
    assert state["intent"] is None

def test_empty_question():

    with pytest.raises(ValueError):

        create_initial_state(
            "   ",
            "workspace-1"
        )

def test_empty_workspace():

    with pytest.raises(ValueError):

        create_initial_state(
            "What is PCA?",
            ""
        )

def test_invalid_retrieval_mode():

    with pytest.raises(ValueError):

        create_initial_state(
            "What is PCA?",
            "workspace-1",
            retrieval_mode="invalid"
        )

@pytest.mark.parametrize("top_k", [0, -1, 101])
def test_invalid_top_k(top_k):

    with pytest.raises(ValueError):

        create_initial_state(
            "What is PCA?",
            "workspace-1",
            top_k=top_k
        )

def test_custom_configuration():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1",
        retrieval_mode="hybrid",
        top_k=10
    )

    assert state["retrieval_mode"] == "hybrid"
    assert state["top_k"] == 10

def test_question_whitespace_removed():

    state = create_initial_state(
        "  What is PCA?  ",
        "workspace-1"
    )

    assert state["question"] == "What is PCA?"

def test_independent_state_instances():

    state1 = create_initial_state(
        "Question 1",
        "workspace-1"
    )

    state2 = create_initial_state(
        "Question 2",
        "workspace-1"
    )

    state1["execution_trace"].append("retrieve")

    assert state2["execution_trace"] == []

def test_initial_context():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    assert state["retrieved_chunks"] == []
    assert state["sources"] == []
    assert state["context"] == ""
    assert state["context_sufficient"] is False