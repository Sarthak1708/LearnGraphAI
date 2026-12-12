
from functools import lru_cache

from pydantic import BaseModel, Field

from app.agents.state import AgentState, IntentType
from app.llm.llm_model import get_llm
from app.llm.prompts import INTENT_PROMPT

import traceback

class IntentResult(BaseModel):

    intent: IntentType = Field(
        description="Primary intent of the user request"
    )


@lru_cache(maxsize=1)
def get_intent_chain():

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        IntentResult,
        method="json_mode"
    )

    return INTENT_PROMPT | structured_llm


def classify_intent(question: str) -> IntentType:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    chain = get_intent_chain()

    result = chain.invoke({
        "question": question
    })

    return result.intent


def intent_node(state: AgentState) -> dict:

    try:

        intent = classify_intent(
            state["question"]
        )

    except Exception as e:
        print("\nINTENT CLASSIFICATION ERROR")
        print("Error type:", type(e).__name__)
        print("Error message:", str(e))

        traceback.print_exc()

        return {
            "status": "intent_error",

            "answer": (
                "Unable to classify your request. "
                "Please try again."
            ),

            "execution_trace": [
                *state["execution_trace"],
                "classify_intent_failed"
            ]
        }

    return {
        "intent": intent,

        "execution_trace": [
            *state["execution_trace"],
            "classify_intent"
        ]
    }
