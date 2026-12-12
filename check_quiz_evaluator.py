
from time import perf_counter

from app.agents.graph import build_agent_graph

from app.agents.state import create_initial_state

from app.learning.quiz_evaluator import evaluate_quiz

from app.embeddings.embedding_model import (
    get_embedding_model
)

from app.retrieval.reranker_model import (
    get_reranker_model
)

from app.llm.llm_model import get_llm

from check_agent_retrieval import (
    get_workspace_id,
    WORKSPACE_NAME,
    format_citation
)


def collect_answers(quiz: dict) -> dict:

    answers = {}

    print("\n" + "=" * 60)

    print(quiz["title"])

    print("=" * 60)

    print(
        "\nEnter A, B, C or D."
    )

    print(
        "Press Enter to skip a question."
    )

    for question_number, question in enumerate(
        quiz["questions"],
        start=1
    ):

        print(
            f"\nQ{question_number}. "
            f"{question['question']}"
        )

        for option_index, option in enumerate(
            question["options"]
        ):

            label = chr(65 + option_index)

            print(f"  {label}. {option}")

        while True:

            selected = input(
                "\nYour answer: "
            ).strip().upper()

            if not selected:

                break

            if selected in {"A", "B", "C", "D"}:

                answers[question_number] = (
                    ord(selected) - ord("A")
                )

                break

            print(
                "Invalid option. "
                "Please enter A, B, C or D."
            )

    return answers


def display_evaluation(
    evaluation: dict,
    sources: list[dict]
):

    print("\n" + "=" * 60)

    print("QUIZ EVALUATION RESULT")

    print("=" * 60)

    print("\nQuiz:", evaluation["title"])

    print(
        "Total questions:",
        evaluation["total_questions"]
    )

    print(
        "Attempted questions:",
        evaluation["attempted_questions"]
    )

    print(
        "Correct answers:",
        evaluation["correct_answers"]
    )

    print(
        "Incorrect answers:",
        evaluation["incorrect_answers"]
    )

    print(
        "Unanswered questions:",
        evaluation["unanswered_questions"]
    )

    print(
        f"\nFinal score: "
        f"{evaluation['score']}/"
        f"{evaluation['max_score']}"
    )

    print(
        f"Percentage: "
        f"{evaluation['percentage']:.2f}%"
    )

    print("\nDETAILED ANSWER REVIEW")

    print("-" * 60)

    for result in evaluation["question_results"]:

        print(
            f"\nQ{result['question_number']}. "
            f"{result['question']}"
        )

        print(
            "Status:",
            result["status"].upper()
        )

        selected = result["selected_answer"]

        if selected is None:

            print("Your answer: Not attempted")

        else:

            print(
                f"Your answer: "
                f"{chr(65 + selected)}. "
                f"{result['options'][selected]}"
            )

        correct = result["correct_answer"]

        print(
            f"Correct answer: "
            f"{chr(65 + correct)}. "
            f"{result['options'][correct]}"
        )

        print(
            "Explanation:",
            result["explanation"]
        )

        print(
            "Sources:",
            ", ".join(result["source_ids"])
        )

    print("\nVERIFIED SOURCE REFERENCES")

    print("-" * 60)

    for source in sources:

        print(format_citation(source))


def main():

    print("=" * 60)

    print("LEARNGRAPH AI - INTERACTIVE QUIZ")

    print("=" * 60)

    print("\nWorkspace:", WORKSPACE_NAME)

    workspace_id = get_workspace_id()

    print("\nLoading embedding model...")

    get_embedding_model()

    print("\nLoading reranker model...")

    get_reranker_model()

    print("\nInitializing LLM...")

    get_llm()

    print("\nBuilding agentic graph...")

    graph = build_agent_graph()

    print("\nSystem ready.")

    print(
        "Example: Generate 3 MCQs on PCA"
    )

    print("Type 'exit' to stop.")

    while True:

        question = input(
            "\nEnter quiz request: "
        ).strip()

        if question.lower() == "exit":

            print("\nExiting quiz system.")

            break

        if not question:

            print("Please enter a quiz request.")

            continue

        try:

            state = create_initial_state(
                question=question,

                workspace_id=workspace_id,

                retrieval_mode="advanced",

                top_k=5
            )

            print("\nGenerating quiz...")

            start = perf_counter()

            result = graph.invoke(state)

            generation_time = (
                perf_counter() - start
            )

            if result["status"] != "success":

                print(
                    "\nStatus:",
                    result["status"]
                )

                print(result["answer"])

                continue

            quiz = result.get("quiz")

            if not quiz:

                print(
                    "\nNo quiz was generated. "
                    "Please request MCQs."
                )

                continue

            print(
                f"\nQuiz generated in "
                f"{generation_time:.4f} seconds."
            )

            # Collect answers without revealing answer key

            answers = collect_answers(quiz)

            # Evaluate using deterministic Python logic

            evaluation_start = perf_counter()

            evaluation = evaluate_quiz(
                quiz,
                answers
            )

            evaluation_time = (
                perf_counter() - evaluation_start
            )

            # Reveal answers only after submission

            display_evaluation(
                evaluation,
                result["sources"]
            )

            print(
                f"\nEvaluation time: "
                f"{evaluation_time:.6f} seconds"
            )

            print(
                "Additional LLM calls for scoring: 0"
            )

        except Exception as e:

            print("\nQUIZ EXECUTION ERROR")

            print(
                "Error type:",
                type(e).__name__
            )

            print(
                "Error:",
                str(e)
            )


if __name__ == "__main__":

    main()
