from uuid import UUID

import pytest

from app.api.services.quiz_store import (
    QuizStore,
    QuizNotFoundError
)


WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def store():

    return QuizStore(max_quizzes=3)


@pytest.fixture
def sample_quiz():

    return {
        "title": "PCA Quiz",
        "questions": [
            {
                "question": "What is PCA?",
                "correct_answer": 0
            }
        ]
    }


def test_empty_store(store):

    assert store.count() == 0


def test_save_quiz(store, sample_quiz):

    quiz_id = store.save(
        sample_quiz,
        WORKSPACE_ID,
        []
    )

    assert store.count() == 1

    assert str(UUID(quiz_id)) == quiz_id


def test_retrieve_quiz(store, sample_quiz):

    quiz_id = store.save(
        sample_quiz,
        WORKSPACE_ID,
        []
    )

    record = store.get(quiz_id)

    assert record["quiz"] == sample_quiz

    assert record["workspace_id"] == WORKSPACE_ID


def test_unique_quiz_ids(store, sample_quiz):

    first = store.save(
        sample_quiz, WORKSPACE_ID, []
    )

    second = store.save(
        sample_quiz, WORKSPACE_ID, []
    )

    assert first != second


def test_missing_quiz(store):

    with pytest.raises(QuizNotFoundError):

        store.get("missing")


def test_capacity_limit(store, sample_quiz):

    for _ in range(5):

        store.save(
            sample_quiz,
            WORKSPACE_ID,
            []
        )

    assert store.count() == 3


def test_oldest_quiz_evicted(store, sample_quiz):

    first = store.save(
        sample_quiz, WORKSPACE_ID, []
    )

    for _ in range(3):

        store.save(
            sample_quiz, WORKSPACE_ID, []
        )

    with pytest.raises(QuizNotFoundError):

        store.get(first)


def test_latest_quiz_retained(store, sample_quiz):

    for _ in range(5):

        latest = store.save(
            sample_quiz, WORKSPACE_ID, []
        )

    assert store.get(latest)["quiz"] == sample_quiz


def test_save_protects_original_data(
    store,
    sample_quiz
):

    quiz_id = store.save(
        sample_quiz, WORKSPACE_ID, []
    )

    sample_quiz["questions"][0]["correct_answer"] = 3

    record = store.get(quiz_id)

    assert (
        record["quiz"]["questions"][0]["correct_answer"]
        == 0
    )


def test_get_protects_stored_data(
    store,
    sample_quiz
):

    quiz_id = store.save(
        sample_quiz, WORKSPACE_ID, []
    )

    record = store.get(quiz_id)

    record["quiz"]["title"] = "Modified"

    assert (
        store.get(quiz_id)["quiz"]["title"]
        == "PCA Quiz"
    )


def test_clear_store(store, sample_quiz):

    store.save(
        sample_quiz, WORKSPACE_ID, []
    )

    store.clear()

    assert store.count() == 0


@pytest.mark.parametrize(
    "capacity",
    [0, -1]
)
def test_invalid_capacity(capacity):

    with pytest.raises(ValueError):

        QuizStore(max_quizzes=capacity)