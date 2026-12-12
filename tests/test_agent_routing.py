
from unittest.mock import patch

import pytest

from app.agents.state import create_initial_state
from app.agents.routing import route_intent

from check_intent import build_intent_graph


@pytest.mark.parametrize(
    "intent",
    ["qa", "notes", "quiz", "unsupported"]
)
def test_valid_routes(intent):

    state = create_initial_state(
        "Test question",
        "workspace-1"
    )

    state["intent"] = intent

    assert route_intent(state) == intent


def test_missing_intent_route():

    state = create_initial_state(
        "Test question",
        "workspace-1"
    )

    assert route_intent(state) == "error"


def test_invalid_intent_route():

    state = create_initial_state(
        "Test question",
        "workspace-1"
    )

    state["intent"] = "invalid"

    assert route_intent(state) == "error"


def test_error_status_has_priority():

    state = create_initial_state(
        "Test question",
        "workspace-1"
    )

    state["intent"] = "qa"
    state["status"] = "intent_error"

    assert route_intent(state) == "error"


@pytest.mark.parametrize(
    "intent,handler,status",
    [
        ("qa", "qa_handler", "routed"),
        ("notes", "notes_handler", "routed"),
        ("quiz", "quiz_handler", "routed"),
        (
            "unsupported",
            "unsupported_handler",
            "unsupported"
        )
    ]
)
def test_graph_routes(intent, handler, status):

    with patch(
        "app.agents.nodes.intent_node.classify_intent",
        return_value=intent
    ):

        graph = build_intent_graph()

        state = create_initial_state(
            "Test request",
            "workspace-1"
        )

        result = graph.invoke(state)

        assert result["intent"] == intent
        assert result["status"] == status

        assert result["execution_trace"] == [
            "classify_intent",
            handler
        ]


def test_graph_error_route():

    with patch(
        "app.agents.nodes.intent_node.classify_intent",
        side_effect=RuntimeError("API unavailable")
    ):

        graph = build_intent_graph()

        state = create_initial_state(
            "Test request",
            "workspace-1"
        )

        result = graph.invoke(state)

        assert result["status"] == "intent_error"

        assert result["execution_trace"] == [
            "classify_intent_failed",
            "error_handler"
        ]
