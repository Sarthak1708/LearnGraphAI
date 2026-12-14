from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator
)


class APIBaseModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )


# Application information

class ApplicationInfo(APIBaseModel):

    name: str
    version: str
    description: str
    documentation: str


# Health check response

class HealthResponse(APIBaseModel):

    status: Literal["healthy"]
    service: str
    version: str


# Workspace creation request

class WorkspaceCreateRequest(APIBaseModel):

    name: str = Field(
        min_length=1,
        max_length=100
    )


# Workspace response

class WorkspaceResponse(APIBaseModel):

    id: UUID
    name: str


# YouTube ingestion request

class YouTubeIngestionRequest(APIBaseModel):

    workspace_id: UUID

    url: str = Field(
        min_length=1,
        max_length=2048
    )


# Chat and study notes request

class ChatRequest(APIBaseModel):

    workspace_id: UUID

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    retrieval_mode: Literal[
        "dense",
        "hybrid",
        "advanced"
    ] = "advanced"

    top_k: StrictInt = Field(
        default=5,
        ge=1,
        le=20
    )


# Quiz generation request

class QuizGenerateRequest(APIBaseModel):

    workspace_id: UUID

    topic: str = Field(
        min_length=1,
        max_length=500
    )

    num_questions: StrictInt = Field(
        default=5,
        ge=1,
        le=10
    )

    difficulty: Literal[
        "easy",
        "moderate",
        "hard"
    ] = "moderate"


# Individual submitted answer

class SubmittedAnswer(APIBaseModel):

    question_number: StrictInt = Field(
        ge=1,
        le=10
    )

    selected_answer: StrictInt = Field(
        ge=0,
        le=3
    )


# Complete quiz submission

class QuizSubmitRequest(APIBaseModel):

    answers: list[SubmittedAnswer] = Field(
        default_factory=list,
        max_length=10
    )

    @field_validator("answers")
    @classmethod
    def validate_unique_questions(
        cls,
        answers: list[SubmittedAnswer]
    ) -> list[SubmittedAnswer]:

        question_numbers = [
            answer.question_number
            for answer in answers
        ]

        if len(question_numbers) != len(
            set(question_numbers)
        ):

            raise ValueError(
                "Duplicate question numbers are not allowed."
            )

        return answers

    def to_answer_dict(self) -> dict[int, int]:

        return {
            answer.question_number: answer.selected_answer
            for answer in self.answers
        }

# Source listing response

class SourceResponse(APIBaseModel):

    id: UUID

    workspace_id: UUID

    file_name: str

    source_type: Literal[
        "pdf",
        "pptx",
        "audio",
        "video",
        "youtube"
    ]


# Source ingestion response

class IngestionResponse(APIBaseModel):

    status: Literal["success"]

    document_id: UUID

    workspace_id: UUID

    file_name: str

    source_type: Literal[
        "pdf",
        "pptx",
        "audio",
        "video",
        "youtube"
    ]

    chunk_count: int = Field(
        ge=1
    )

    processing_time: float = Field(
        ge=0
    )

class CitationResponse(APIBaseModel):

    source_id: str

    source: str

    source_type: str

    location: str

    page_number: int | None = None

    slide_number: int | None = None

    start_time: float | None = None

    end_time: float | None = None

    source_url: str | None = None


class AgentMetricsResponse(APIBaseModel):

    retrieval_time: float = Field(ge=0)

    generation_time: float = Field(ge=0)

    total_time: float = Field(ge=0)

    input_tokens: int = Field(ge=0)

    output_tokens: int = Field(ge=0)

    total_tokens: int = Field(ge=0)

    retrieved_chunks: int = Field(ge=0)

    retry_count: int = Field(ge=0)


class ChatResponse(APIBaseModel):

    status: str

    intent: str

    question: str

    answer: str

    search_query: str

    retrieval_mode: Literal[
        "dense",
        "hybrid",
        "advanced"
    ]

    context_sufficient: bool

    sources: list[CitationResponse] = Field(
        default_factory=list
    )

    metrics: AgentMetricsResponse

    execution_trace: list[str] = Field(
        default_factory=list
    )

class PublicQuizQuestion(APIBaseModel):

    question_number: int = Field(ge=1, le=10)

    question: str

    options: list[str] = Field(
        min_length=4,
        max_length=4
    )


class QuizGenerateResponse(APIBaseModel):

    status: Literal[
        "success",
        "insufficient_context"
    ]

    quiz_id: UUID | None = None

    workspace_id: UUID

    topic: str

    title: str = ""

    difficulty: Literal[
        "easy",
        "moderate",
        "hard"
    ]

    num_questions: int = Field(ge=0, le=10)

    questions: list[PublicQuizQuestion] = Field(
        default_factory=list
    )

    message: str

    metrics: AgentMetricsResponse


class QuizQuestionResult(APIBaseModel):

    question_number: int

    question: str

    options: list[str]

    selected_answer: int | None = None

    correct_answer: int = Field(ge=0, le=3)

    status: Literal[
        "correct",
        "incorrect",
        "unanswered"
    ]

    is_correct: bool

    explanation: str

    source_ids: list[str]


class QuizEvaluationResponse(APIBaseModel):

    status: Literal["success"]

    quiz_id: UUID

    title: str

    total_questions: int

    attempted_questions: int

    correct_answers: int

    incorrect_answers: int

    unanswered_questions: int

    score: int

    max_score: int

    percentage: float = Field(ge=0, le=100)

    question_results: list[QuizQuestionResult]

    sources: list[CitationResponse]

    evaluation_time: float = Field(ge=0)