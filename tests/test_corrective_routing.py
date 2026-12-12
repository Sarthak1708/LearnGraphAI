
import pytest

from app.agents.state import create_initial_state

from app.agents.routing import (
    route_after_retrieval,
    route_after_relevance,
    route_after_rewrite
)


def sample_state():

    return create_initial_state(
        "What is PCA?",
        "workspace-1"
    )


@pytest.mark.parametrize(
    "status, expected",
    [
        ("pending", "assess"),
        ("retrieval_error", "error")
    ]
)
def test_retrieval_routing(status, expected):

    state = sample_state()

    state["status"] = status

    assert route_after_retrieval(state) == expected


@pytest.mark.parametrize(
    "sufficient, retries, maximum, expected",
    [
        (True, 0, 1, "generate"),
        (True, 1, 1, "generate"),
        (False, 0, 1, "rewrite"),
        (False, 1, 1, "abstain"),
        (False, 0, 0, "abstain")
    ]
)
def test_relevance_routing(
    sufficient,
    retries,
    maximum,
    expected
):

    state = sample_state()

    state["context_sufficient"] = sufficient
    state["retry_count"] = retries
    state["max_retries"] = maximum

    assert route_after_relevance(state) == expected


@pytest.mark.parametrize(
    "status",
    [
        "retrieval_error",
        "relevance_error"
    ]
)
def test_relevance_error_priority(status):

    state = sample_state()

    state["status"] = status
    state["context_sufficient"] = True

    assert route_after_relevance(state) == "error"


@pytest.mark.parametrize(
    "status, expected",
    [
        ("pending", "retrieve"),
        ("rewrite_error", "error"),
        ("insufficient_context", "abstain")
    ]
)
def test_rewrite_routing(status, expected):

    state = sample_state()

    state["status"] = status

    assert route_after_rewrite(state) == expected
