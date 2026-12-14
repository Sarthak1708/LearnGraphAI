
import httpx


BASE_URL = "http://127.0.0.1:8000"

DEFAULT_TIMEOUT = 30.0

AGENT_TIMEOUT = 180.0

INGESTION_TIMEOUT = 900.0


class APIClientError(Exception):

    def __init__(
        self,
        message: str,
        status_code: int | None = None
    ):

        super().__init__(message)

        self.status_code = status_code


class LearnGraphAPI:

    def __init__(
        self,
        base_url: str = BASE_URL
    ):

        self.base_url = base_url.rstrip("/")

    def _request(
        self,
        method: str,
        endpoint: str,
        timeout: float = DEFAULT_TIMEOUT,
        **kwargs
    ):

        url = f"{self.base_url}{endpoint}"

        try:

            response = httpx.request(
                method=method,
                url=url,
                timeout=timeout,
                **kwargs
            )

        except httpx.TimeoutException as error:

            raise APIClientError(
                "The request timed out. "
                "The backend may still be processing it."
            ) from error

        except httpx.ConnectError as error:

            raise APIClientError(
                "Unable to connect to the backend. "
                "Make sure FastAPI is running."
            ) from error

        except httpx.RequestError as error:

            raise APIClientError(
                "A network error occurred."
            ) from error

        # Parse JSON response

        try:

            payload = response.json()

        except ValueError as error:

            raise APIClientError(
                "The backend returned an invalid response.",
                status_code=response.status_code
            ) from error

        # Handle unsuccessful HTTP responses

        if not response.is_success:

            if isinstance(payload, dict):

                detail = payload.get(
                    "detail",
                    "Request failed."
                )

            else:

                detail = "Request failed."

            # FastAPI validation errors are lists

            if isinstance(detail, list):

                messages = []

                for item in detail:

                    if isinstance(item, dict):

                        location = ".".join(
                            str(part)
                            for part in item.get("loc", [])
                        )

                        message = item.get(
                            "msg",
                            "Invalid input."
                        )

                        messages.append(
                            f"{location}: {message}"
                        )

                detail = "; ".join(messages)

                if not detail:

                    detail = "Invalid request."

            raise APIClientError(
                message=str(detail),
                status_code=response.status_code
            )

        return payload

    # -----------------------------
    # System endpoints
    # -----------------------------

    def health(self):

        return self._request(
            method="GET",
            endpoint="/health",
            timeout=5.0
        )

    def application_info(self):

        return self._request(
            method="GET",
            endpoint="/"
        )

    # -----------------------------
    # Workspace endpoints
    # -----------------------------

    def list_workspaces(self):

        return self._request(
            method="GET",
            endpoint="/api/v1/workspaces"
        )

    def create_workspace(
        self,
        name: str
    ):

        return self._request(
            method="POST",
            endpoint="/api/v1/workspaces",
            json={
                "name": name
            }
        )

    def list_sources(
        self,
        workspace_id: str
    ):

        return self._request(
            method="GET",
            endpoint=(
                f"/api/v1/workspaces/"
                f"{workspace_id}/sources"
            )
        )

    # -----------------------------
    # Source ingestion endpoints
    # -----------------------------

    def upload_source(
        self,
        workspace_id: str,
        filename: str,
        file_content: bytes,
        content_type: str
    ):

        return self._request(
            method="POST",
            endpoint="/api/v1/sources/upload",
            timeout=INGESTION_TIMEOUT,
            data={
                "workspace_id": workspace_id
            },
            files={
                "file": (
                    filename,
                    file_content,
                    content_type
                )
            }
        )

    def ingest_youtube(
        self,
        workspace_id: str,
        url: str
    ):

        return self._request(
            method="POST",
            endpoint="/api/v1/sources/youtube",
            timeout=INGESTION_TIMEOUT,
            json={
                "workspace_id": workspace_id,
                "url": url
            }
        )

    # -----------------------------
    # Chat endpoint
    # -----------------------------

    def chat(
        self,
        workspace_id: str,
        question: str,
        retrieval_mode: str = "advanced",
        top_k: int = 5
    ):

        return self._request(
            method="POST",
            endpoint="/api/v1/chat",
            timeout=AGENT_TIMEOUT,
            json={
                "workspace_id": workspace_id,
                "question": question,
                "retrieval_mode": retrieval_mode,
                "top_k": top_k
            }
        )

    # -----------------------------
    # Quiz endpoints
    # -----------------------------

    def generate_quiz(
        self,
        workspace_id: str,
        topic: str,
        num_questions: int = 5,
        difficulty: str = "moderate"
    ):

        return self._request(
            method="POST",
            endpoint="/api/v1/quizzes/generate",
            timeout=AGENT_TIMEOUT,
            json={
                "workspace_id": workspace_id,
                "topic": topic,
                "num_questions": num_questions,
                "difficulty": difficulty
            }
        )

    def submit_quiz(
        self,
        quiz_id: str,
        answers: dict[int, int]
    ):

        submitted_answers = [

            {
                "question_number": number,
                "selected_answer": answer
            }

            for number, answer in sorted(
                answers.items()
            )
        ]

        return self._request(
            method="POST",
            endpoint=(
                f"/api/v1/quizzes/"
                f"{quiz_id}/submit"
            ),
            json={
                "answers": submitted_answers
            }
        )


api = LearnGraphAPI()
