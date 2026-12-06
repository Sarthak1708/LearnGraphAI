from time import perf_counter

from groq import (
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    APIStatusError
)

from langchain_core.output_parsers import StrOutputParser

from app.llm.llm_model import get_llm
from app.llm.prompts import TUTOR_PROMPT


def main():

    print("=" * 60)
    print("LEARNGRAPH AI - LANGCHAIN VERIFICATION")
    print("=" * 60)

    llm = get_llm()

    parser = StrOutputParser()

    chain = TUTOR_PROMPT | llm | parser

    print("LCEL chain created successfully!")

    while True:

        topic = input(
            "\nEnter a topic (or exit): "
        ).strip()

        if topic.lower() == "exit":
            print("Session ended.")
            break

        if not topic:
            print("Please enter a valid topic.")
            continue

        level = input(
            "Enter level (Beginner/Intermediate/Advanced): "
        ).strip()

        if not level:
            level = "Beginner"

        if level.lower() not in {
            "beginner",
            "intermediate",
            "advanced"
        }:
            print("Please enter a valid level.")
            continue

        start_time = perf_counter()

        try:

            answer = chain.invoke({
                "topic": topic,
                "level": level
            })
            
            answer=str(answer)

        except AuthenticationError:
            print("Invalid Groq API credentials.")
            break

        except RateLimitError:
            print("Rate limit reached. Try again later.")
            break

        except (APIConnectionError, APITimeoutError):
            print("Connection failed or request timed out.")
            continue

        except APIStatusError as error:
            print("Groq API error:", error.status_code)
            break

        elapsed_time = perf_counter() - start_time

        print("\n" + "=" * 60)
        print("LEARNGRAPH AI RESPONSE")
        print("=" * 60)

        print(answer)

        print("\nOutput type:", type(answer).__name__)

        print(
            f"Generation time: {elapsed_time:.4f} seconds"
        )


if __name__ == "__main__":
    main()