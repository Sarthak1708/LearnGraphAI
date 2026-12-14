
from collections import OrderedDict
from copy import deepcopy
from threading import Lock
from uuid import uuid4


MAX_STORED_QUIZZES = 50


class QuizNotFoundError(Exception):
    pass


class QuizStore:

    def __init__(
        self,
        max_quizzes: int = MAX_STORED_QUIZZES
    ):

        if max_quizzes < 1:

            raise ValueError(
                "Quiz storage capacity must be positive."
            )

        self.max_quizzes = max_quizzes

        self._quizzes = OrderedDict()

        self._lock = Lock()

    def save(
        self,
        quiz: dict,
        workspace_id: str,
        sources: list[dict]
    ) -> str:

        quiz_id = str(uuid4())

        record = {
            "quiz": deepcopy(quiz),
            "workspace_id": workspace_id,
            "sources": deepcopy(sources)
        }

        with self._lock:

            self._quizzes[quiz_id] = record

            # Remove the oldest quiz when
            # storage capacity is exceeded.

            while (
                len(self._quizzes)
                > self.max_quizzes
            ):

                self._quizzes.popitem(
                    last=False
                )

        return quiz_id

    def get(
        self,
        quiz_id: str
    ) -> dict:

        with self._lock:

            if quiz_id not in self._quizzes:

                raise QuizNotFoundError(
                    "Quiz not found or expired. "
                    "Please generate a new quiz."
                )

            return deepcopy(
                self._quizzes[quiz_id]
            )

    def count(self) -> int:

        with self._lock:

            return len(
                self._quizzes
            )

    def clear(self) -> None:

        with self._lock:

            self._quizzes.clear()


# Shared quiz store for the API process

quiz_store = QuizStore()
