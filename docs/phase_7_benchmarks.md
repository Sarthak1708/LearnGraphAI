# Phase 7 - Learning Feature Benchmarks

## 1. Benchmark Environment

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python version | 3.12.4 |
| Processor | Intel Core i7-1260P |
| RAM | 16 GB |
| GPU | Integrated graphics |
| Embedding execution | CPU |
| Reranking execution | CPU |
| LLM provider | Groq |
| Retrieval mode | Advanced |
| Retrieved chunks | Top 5 |
| Workspace | Machine Learning |

Models were initialized before the measured
interactive requests.

The recorded timings represent individual
observed executions, not averaged benchmarks.

## 2. Single-Question Quiz Generation

### Request

Generate 1 MCQ on PCA

### Results

| Metric | Observed Value |
|---|---:|
| Requested questions | 1 |
| Generated questions | 1 |
| Retrieved chunks | 5 |
| Corrective retrieval attempts | 0 |
| Retrieval time | 2.7592 seconds |
| Generation time | 1.6969 seconds |
| Total execution time | 5.6492 seconds |
| Input tokens | 2522 |
| Output tokens | 651 |
| Total tokens | 3173 |
| Status | Success |

Token usage represents the final generation
operation, not every LLM call in the workflow.

### Execution Trace

1. classify_intent
2. retrieve
3. assess_relevance
4. generate_quiz
5. validate_quiz

### Source Reference

- PML_CME_Notes.pdf - Page 14

### Observations

- Quiz intent was correctly classified.
- Advanced retrieval returned sufficient context.
- The requested question count was satisfied.
- Structured output validation succeeded.
- Source identifier validation succeeded.
- No corrective retrieval was required.

## 3. Three-Question Interactive Quiz

### Request

Generate 3 MCQs on PCA

### Results

| Metric | Observed Value |
|---|---:|
| Requested questions | 3 |
| Generated questions | 3 |
| Attempted questions | 3 |
| Correct answers | 0 |
| Incorrect answers | 3 |
| Unanswered questions | 0 |
| Final score | 0/3 |
| Percentage | 0.00% |
| Total quiz generation time | 8.1631 seconds |
| Quiz evaluation time | 0.000286 seconds |
| Additional scoring LLM calls | 0 |
| Status | Success |

The score reflects the submitted answers,
not a measurement of quiz generation accuracy.

### Source References

- PML_CME_Notes.pdf - Page 14
- PML_CME_Notes.pdf - Page 15

### Observations

- The system generated exactly three questions.
- Both conceptual and numerical questions appeared.
- Lowercase option inputs were accepted.
- Correct answers were hidden before submission.
- All submitted answers were evaluated against
  the generated answer key.
- Explanations and references were displayed
  after evaluation.
- No additional LLM call was required for scoring.

## 4. Quiz Generation Issue and Resolution

### Initial Failure

The original quiz generator returned a question
count mismatch during a three-question request.

The validation layer rejected the generated quiz.

### Changes Applied

- Increased the quiz-specific maximum token
  budget from 1024 to 4096.
- Strengthened exact question count instructions.
- Added detailed question count error messages.
- Included finish reason and token usage in
  relevant generation errors.

### Result

Subsequent single-question and three-question
live requests completed successfully.

The exact original cause was not conclusively
isolated because the prompt and token budget
were changed together.

## 5. Deterministic Evaluation Performance

Observed evaluation time:

0.000286 seconds = 0.286 milliseconds

Quiz evaluation uses direct Python comparisons.

No LLM, database or retrieval call is required
during scoring.

The evaluation complexity is linear in the
number of quiz questions.

The observed generation and evaluation timings
represent different workloads and should not
be interpreted as a controlled speed comparison
between two equivalent algorithms.

## 6. Automated Test Results

| Milestone | Passing Tests |
|---|---:|
| Phase 4 - Multi-source RAG | 254 |
| Phase 5 - Advanced Retrieval | 311 |
| Phase 6 - Agentic RAG | 429 |
| Phase 7.1 - Study Notes | 441 |
| Phase 7.2 - Quiz Generation | 485 |
| Phase 7.3 - Quiz Evaluation | 515 |

Final confirmed Phase 7.3 results:

- Total passing tests: 515
- Failed tests: 0
- Pass rate: 100%

The final Phase 7.3 test execution duration
was not recorded in the shared benchmark logs.

Automated tests verify application behavior,
validation, error handling and integration.

They do not establish the factual accuracy
of every possible LLM-generated question.

## 7. Benchmark Limitations

- Measurements are based on individual runs.
- Network latency and LLM response time may vary.
- No repeated-run latency distribution was measured.
- No independent quiz factual accuracy dataset
  was evaluated.
- Larger quiz sizes do not have recorded timings
  in these benchmark logs.
- Skipped-answer behavior is covered by automated
  tests but was not demonstrated in the recorded
  interactive quiz run.
- Source identifier validity does not guarantee
  complete factual grounding.

## 8. Conclusion

Phase 7 demonstrates successful integration of
source-grounded learning content, structured quiz
generation and deterministic evaluation.

The implementation separates generative AI tasks
from deterministic scoring tasks.

This reduces unnecessary LLM usage and provides
consistent quiz evaluation.

The learning modules are ready for integration
into the planned FastAPI and Streamlit application.
