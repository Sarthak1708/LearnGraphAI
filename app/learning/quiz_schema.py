
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator
)


class QuizQuestion(BaseModel):

    question: str = Field(min_length=1)

    options: list[str] = Field(
        min_length=4,
        max_length=4
    )

    correct_answer: int = Field(
        ge=0,
        le=3,
        strict=True
    )

    explanation: str = Field(min_length=1)

    source_ids: list[str] = Field(min_length=1)

    @field_validator("question", "explanation")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Text cannot be empty.")

        return value

    @field_validator("options")
    @classmethod
    def validate_options(cls, options):

        cleaned_options = [
            option.strip()
            for option in options
        ]

        if any(not option for option in cleaned_options):
            raise ValueError("Options cannot be empty.")

        normalized_options = [
            option.casefold()
            for option in cleaned_options
        ]

        if len(set(normalized_options)) != 4:
            raise ValueError(
                "All four options must be distinct."
            )

        return cleaned_options

    @field_validator("source_ids")
    @classmethod
    def validate_source_ids(cls, source_ids):

        cleaned_ids = [
            source_id.strip()
            for source_id in source_ids
        ]

        for source_id in cleaned_ids:

            if (
                not source_id.startswith("S")
                or not source_id[1:].isascii()
                or not source_id[1:].isdigit()
                or int(source_id[1:]) < 1
            ):

                raise ValueError(
                    "Invalid source identifier."
                )

        return list(dict.fromkeys(cleaned_ids))


class QuizResult(BaseModel):

    status: Literal[
        "success",
        "insufficient_context"
    ]

    title: str

    questions: list[QuizQuestion] = Field(
        max_length=10
    )

    @model_validator(mode="after")
    def validate_quiz(self):

        self.title = self.title.strip()

        if self.status == "insufficient_context":

            if self.questions:
                raise ValueError(
                    "Insufficient context must not "
                    "contain questions."
                )

            return self

        if not self.title:
            raise ValueError(
                "Quiz title cannot be empty."
            )

        if not self.questions:
            raise ValueError(
                "Quiz must contain questions."
            )

        normalized_questions = [
            " ".join(
                question.question.casefold().split()
            )
            for question in self.questions
        ]

        if len(set(normalized_questions)) != len(
            normalized_questions
        ):

            raise ValueError(
                "Duplicate questions are not allowed."
            )

        return self
