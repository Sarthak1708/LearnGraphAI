
import streamlit as st

from frontend.api_client import api, APIClientError
from frontend.session import clear_quiz
from frontend.components.citations import render_citations
from frontend.components.metrics import render_agent_metrics


OPTION_LABELS = ["A", "B", "C", "D"]


# ----------------------------------------
# Format answer options
# ----------------------------------------

def format_option(index, options):

    if index is None:
        return "Not answered"

    return f"{OPTION_LABELS[index]}. {options[index]}"


# ----------------------------------------
# Generate quiz
# ----------------------------------------

def render_quiz_generator():

    st.subheader("Generate a quiz")

    st.caption(
        "Generate source-grounded MCQs from "
        "your uploaded learning materials."
    )

    workspace_id = st.session_state.workspace_id

    with st.form(f"quiz_form_{workspace_id}"):

        topic = st.text_area(
            "Quiz topic",
            placeholder="e.g. Principal Component Analysis",
            max_chars=500,
            height=100
        )

        col1, col2 = st.columns(2)

        with col1:

            difficulty = st.selectbox(
                "Difficulty",
                ["easy", "moderate", "hard"],
                index=1,
                format_func=str.capitalize
            )

        with col2:

            num_questions = st.slider(
                "Number of questions",
                min_value=1,
                max_value=10,
                value=5
            )

        st.caption(
            "Quizzes use advanced retrieval "
            "with the top 5 relevant chunks."
        )

        submitted = st.form_submit_button(
            "Generate quiz",
            type="primary",
            use_container_width=True
        )

    if not submitted:
        return

    topic = topic.strip()

    if not topic:

        st.warning("Please enter a quiz topic.")
        return

    try:

        with st.spinner("Generating your quiz..."):

            result = api.generate_quiz(
                workspace_id=workspace_id,
                topic=topic,
                num_questions=num_questions,
                difficulty=difficulty
            )

        if result["status"] == "insufficient_context":

            st.warning(result["message"])
            render_agent_metrics(result.get("metrics"))
            return

        if (
            result["status"] != "success"
            or not result.get("quiz_id")
            or not result.get("questions")
        ):

            st.error("The backend returned an invalid quiz.")
            return

        clear_quiz()

        st.session_state.active_quiz = result

        st.rerun()

    except APIClientError as error:

        st.error(str(error))


# ----------------------------------------
# Save selected answer
# ----------------------------------------

def save_answer(question_number, widget_key):

    selected = st.session_state.get(widget_key)

    if selected is None:

        st.session_state.quiz_answers.pop(
            question_number,
            None
        )

    else:

        st.session_state.quiz_answers[
            question_number
        ] = selected


# ----------------------------------------
# Reset all answers
# ----------------------------------------

def reset_answers(quiz):

    for question in quiz["questions"]:

        number = question["question_number"]

        widget_key = (
            f"quiz_{quiz['quiz_id']}_question_{number}"
        )

        st.session_state[widget_key] = None

    st.session_state.quiz_answers = {}


# ----------------------------------------
# Display quiz progress
# ----------------------------------------

def render_quiz_progress(quiz):

    total = len(quiz["questions"])

    answered = len(st.session_state.quiz_answers)

    unanswered = total - answered

    col1, col2, col3 = st.columns(3)

    col1.metric("Total questions", total)
    col2.metric("Answered", answered)
    col3.metric("Unanswered", unanswered)

    st.progress(answered / total if total else 0.0)

    st.caption(
        f"{answered} of {total} questions answered"
    )


# ----------------------------------------
# Render individual question
# ----------------------------------------

def render_question(question, quiz_id):

    number = question["question_number"]

    options = question["options"]

    widget_key = f"quiz_{quiz_id}_question_{number}"

    if widget_key not in st.session_state:

        st.session_state[widget_key] = (
            st.session_state.quiz_answers.get(number)
        )

    with st.container(border=True):

        st.markdown(f"**Question {number}**")

        st.markdown(question["question"])

        st.radio(
            label=f"Answer for question {number}",
            options=[None, 0, 1, 2, 3],
            format_func=lambda index: format_option(
                index,
                options
            ),
            key=widget_key,
            on_change=save_answer,
            args=(number, widget_key),
            label_visibility="collapsed"
        )


# ----------------------------------------
# Submit quiz to backend
# ----------------------------------------

def submit_active_quiz(quiz):

    try:

        with st.spinner("Evaluating your answers..."):

            result = api.submit_quiz(
                quiz_id=quiz["quiz_id"],
                answers=dict(
                    st.session_state.quiz_answers
                )
            )

        if result["status"] != "success":

            st.error("Quiz evaluation failed.")
            return

        st.session_state.quiz_result = result

        st.rerun()

    except APIClientError as error:

        if error.status_code == 404:

            st.error(
                "This quiz is no longer available. "
                "The backend may have restarted "
                "or the quiz may have been removed."
            )

            st.info("Discard this quiz and generate another.")

        else:

            st.error(str(error))


# ----------------------------------------
# Display active quiz
# ----------------------------------------

def render_active_quiz(quiz):

    quiz_id = quiz["quiz_id"]

    st.subheader(quiz["title"] or quiz["topic"])

    st.caption(
        f"Topic: {quiz['topic']} | "
        f"Difficulty: {quiz['difficulty'].capitalize()}"
    )

    render_agent_metrics(quiz.get("metrics"))

    render_quiz_progress(quiz)

    col1, col2 = st.columns(2)

    with col1:

        st.button(
            "Reset answers",
            key=f"reset_{quiz_id}",
            on_click=reset_answers,
            args=(quiz,),
            use_container_width=True
        )

    with col2:

        st.button(
            "Discard quiz",
            key=f"discard_{quiz_id}",
            on_click=clear_quiz,
            use_container_width=True
        )

    st.divider()

    for question in quiz["questions"]:

        render_question(question, quiz_id)

    st.divider()

    unanswered = (
        len(quiz["questions"])
        - len(st.session_state.quiz_answers)
    )

    if unanswered > 0:

        st.warning(
            f"You have {unanswered} unanswered "
            "question(s). You can still submit."
        )

    if st.button(
        "Submit quiz",
        key=f"submit_{quiz_id}",
        type="primary",
        use_container_width=True
    ):

        submit_active_quiz(quiz)


# ----------------------------------------
# Display evaluation summary
# ----------------------------------------

def render_score_summary(result):

    score = result["score"]

    max_score = result["max_score"]

    percentage = result["percentage"]

    st.subheader("Quiz results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Score",
        f"{score}/{max_score}"
    )

    col2.metric(
        "Percentage",
        f"{percentage:.2f}%"
    )

    col3.metric(
        "Attempted",
        f"{result['attempted_questions']}/"
        f"{result['total_questions']}"
    )

    st.progress(
        min(max(percentage / 100, 0.0), 1.0)
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Correct",
        result["correct_answers"]
    )

    col5.metric(
        "Incorrect",
        result["incorrect_answers"]
    )

    col6.metric(
        "Unanswered",
        result["unanswered_questions"]
    )

    st.caption(
        f"Evaluation time: "
        f"{result['evaluation_time'] * 1000:.2f} ms"
    )

    st.caption(
        "Deterministic evaluation — "
        "no additional LLM call required."
    )


# ----------------------------------------
# Review individual question
# ----------------------------------------

def render_question_review(question_result, sources):

    number = question_result["question_number"]

    status = question_result["status"]

    selected = question_result["selected_answer"]

    correct = question_result["correct_answer"]

    options = question_result["options"]

    icons = {
        "correct": "✅",
        "incorrect": "❌",
        "unanswered": "➖"
    }

    icon = icons.get(status, "➖")

    with st.container(border=True):

        st.markdown(f"**{icon} Question {number}**")

        st.markdown(question_result["question"])

        for index, option in enumerate(options):

            text = f"{OPTION_LABELS[index]}. {option}"

            if index == correct:

                st.success(f"{text} — Correct answer")

            elif index == selected:

                st.error(f"{text} — Your answer")

            else:

                st.text(text)

        if status == "correct":

            st.success("You answered correctly.")

        elif status == "incorrect":

            st.error("You answered incorrectly.")

        else:

            st.info("You did not answer this question.")

        st.markdown("**Explanation**")

        st.markdown(question_result["explanation"])

        source_ids = set(question_result["source_ids"])

        question_sources = [
            source
            for source in sources
            if source["source_id"] in source_ids
        ]

        render_citations(question_sources)


# ----------------------------------------
# Display complete quiz results
# ----------------------------------------

def render_quiz_results(result):

    st.caption(result["title"])

    render_score_summary(result)

    st.divider()

    st.subheader("Review your answers")

    review_filter = st.radio(
        "Filter questions",
        ["All", "Correct", "Incorrect", "Unanswered"],
        horizontal=True,
        key=f"review_filter_{result['quiz_id']}"
    )

    sources = result.get("sources", [])

    displayed = 0

    for question_result in result["question_results"]:

        if (
            review_filter != "All"
            and question_result["status"]
            != review_filter.lower()
        ):

            continue

        render_question_review(
            question_result,
            sources
        )

        displayed += 1

    if displayed == 0:

        st.info("No questions match this filter.")

    st.divider()

    st.subheader("Quiz source references")

    render_citations(sources)

    st.divider()

    st.button(
        "Generate another quiz",
        key="generate_another_quiz",
        on_click=clear_quiz,
        type="primary",
        use_container_width=True
    )


# ----------------------------------------
# Main Quiz Studio view
# ----------------------------------------

def render_quiz(sources):

    st.header("Quiz Studio")

    st.caption(
        f"Active workspace: "
        f"{st.session_state.workspace_name}"
    )

    if sources is None:

        st.error("Unable to retrieve workspace sources.")

        if st.button("Retry", key="quiz_retry_sources"):

            st.rerun()

        return

    if not sources:

        st.warning(
            "This workspace has no learning materials. "
            "Add at least one source before "
            "generating a quiz."
        )

        return

    col1, col2, col3 = st.columns(3)

    col1.metric("Available sources", len(sources))

    col2.metric("Retrieval mode", "Advanced")

    col3.metric("Maximum questions", 10)

    st.divider()

    if st.session_state.quiz_result is not None:

        render_quiz_results(
            st.session_state.quiz_result
        )

    elif st.session_state.active_quiz is not None:

        render_active_quiz(
            st.session_state.active_quiz
        )

    else:

        render_quiz_generator()
