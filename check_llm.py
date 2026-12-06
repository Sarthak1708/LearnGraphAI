from time import perf_counter

from groq import (
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    APIStatusError
)

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from app.llm.llm_model import get_llm


def main():

    print("=" * 60)
    print("LEARNGRAPH AI - LLM VERIFICATION")
    print("=" * 60)

    llm = get_llm()

    print("LLM initialized successfully!")
    print("Model:", llm.model_name)

    messages = [
        SystemMessage(
            content=(
                "You are an AI tutor. "
                "Explain concepts in simple language. "
                "Use short and accurate examples."
            )
        ),

        HumanMessage(
            content=(
                "What is Principal Component Analysis? "
                "Explain it in approximately 100 words."
            )
        )
    ]

    start_time = perf_counter()

    try:

        response = llm.invoke(messages)

    except AuthenticationError:
        print("Authentication failed. Check GROQ_API_KEY.")
        return

    except RateLimitError:
        print("Rate limit reached. Wait and try again.")
        return

    except (APIConnectionError, APITimeoutError):
        print("Connection failed or request timed out.")
        return

    except APIStatusError as error:
        print("Groq API error:", error.status_code)
        return

    elapsed_time = perf_counter() - start_time

    print("\n" + "=" * 60)
    print("GENERATED RESPONSE")
    print("=" * 60)

    print(response.content)

    print("\n" + "=" * 60)
    print("LLM PERFORMANCE STATISTICS")
    print("=" * 60)

    print(
        f"Response time: {elapsed_time:.4f} seconds"
    )

    usage = response.usage_metadata or {}

    print(
        "Input tokens:",
        usage.get("input_tokens", "Unavailable")
    )

    print(
        "Output tokens:",
        usage.get("output_tokens", "Unavailable")
    )

    print(
        "Total tokens:",
        usage.get("total_tokens", "Unavailable")
    )

    print(
        "Client caching verified:",
        llm is get_llm()
    )

    print("\nLLM verification successful!")


if __name__ == "__main__":
    main()