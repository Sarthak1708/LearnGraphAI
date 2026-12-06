from groq import (
    AuthenticationError,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    APIStatusError
)

from app.database.supabase_client import (
    get_supabase_client
)

from app.embeddings.embedding_model import (
    get_embedding_model
)

from app.llm.llm_model import get_llm

from app.rag.rag_pipeline import generate_rag_answer


def main():

    print("=" * 60)
    print("LEARNGRAPH AI - DOCUMENT RAG SYSTEM")
    print("=" * 60)

    client = get_supabase_client()

    workspace = (
        client.table("workspaces")
        .select("id, name")
        .eq("name", "Machine Learning")
        .limit(1)
        .execute()
    )

    if not workspace.data:
        raise RuntimeError("Workspace not found.")

    workspace_id = workspace.data[0]["id"]

    print("Workspace:", workspace.data[0]["name"])

    print("\nLoading embedding model...")

    get_embedding_model()

    llm = get_llm()

    print("LLM:", llm.model_name)

    print("\nRAG system ready!")

    while True:

        question = input(
            "\nAsk a question (or exit): "
        ).strip()

        if question.lower() == "exit":
            print("Session ended.")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:

            result = generate_rag_answer(
                question=question,
                workspace_id=workspace_id,
                top_k=5
            )

        except AuthenticationError:
            print("Groq authentication failed.")
            break

        except RateLimitError:
            print("Rate limit reached. Try again later.")
            break

        except (APIConnectionError, APITimeoutError):
            print("Groq connection failed or timed out.")
            continue

        except APIStatusError as error:
            print("Groq API error:", error.status_code)
            continue

        except Exception as error:
            print("Error type:", type(error).__name__)
            print("Error:", error)
            continue

        print("\n" + "=" * 60)
        print("GENERATED ANSWER")
        print("=" * 60)

        print(result["answer"])

        print("\nStatus:", result["status"])

        if result["sources"]:

            print("\n" + "=" * 60)
            print("CITED SOURCES")
            print("=" * 60)

            for source in result["sources"]:

                print(
                    f"[{source['source_id']}] "
                    f"{source['source']} | "
                    f"Page {source['page_number']} | "
                    f"Similarity: "
                    f"{source['similarity_score']:.4f}"
                )

        print("\n" + "=" * 60)
        print("RAG PERFORMANCE STATISTICS")
        print("=" * 60)

        print(
            "Retrieved chunks:",
            result["retrieved_chunks"]
        )

        print(
            f"Retrieval time: "
            f"{result['retrieval_time']:.4f} seconds"
        )

        print(
            f"Generation time: "
            f"{result['generation_time']:.4f} seconds"
        )

        print(
            f"Total response time: "
            f"{result['total_time']:.4f} seconds"
        )

        print("Input tokens:", result["input_tokens"])

        print("Output tokens:", result["output_tokens"])

        print("Total tokens:", result["total_tokens"])


if __name__ == "__main__":
    main()