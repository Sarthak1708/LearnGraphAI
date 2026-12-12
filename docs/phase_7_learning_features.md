
@'
# Phase 7 - Learning Features

## 1. Overview

Phase 7 extends LearnGraph AI from a source-grounded
question-answering system into a learning assistant.

The system supports three learning operations:

- Source-grounded question answering
- Structured study notes generation
- Multiple-choice quiz generation and evaluation

All generative operations use information retrieved
from the user's workspace.

## 2. Objectives

- Generate structured notes from uploaded learning sources.
- Generate source-grounded multiple-choice questions.
- Validate generated quizzes using Pydantic.
- Verify question-level source identifiers.
- Evaluate submitted answers using deterministic Python.
- Preserve the existing Agentic RAG architecture.
- Avoid additional LLM calls during quiz evaluation.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| LLM orchestration | LangChain |
| Agent workflow | LangGraph |
| LLM provider | Groq |
| Structured validation | Pydantic |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector database | Supabase PostgreSQL and pgvector |
| Keyword retrieval | PostgreSQL Full Text Search |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking | Cross-encoder MiniLM |
| Quiz evaluation | Deterministic Python |
| Automated testing | Pytest |

## 4. Supported Learning Sources

The learning features operate on the existing
multi-source retrieval pipeline.

Supported sources:

- PDF documents
- PowerPoint presentations
- Audio files
- Video files
- YouTube transcripts

The system retrieves relevant chunks from the
selected workspace before generating content.

## 5. Agentic Learning Workflow

```mermaid
flowchart TD
    A[User Request] --> B[Intent Classification]

    B -->|Unsupported| U[Unsupported Response]
    B -->|QA Notes Quiz| C[Advanced Retrieval]

    C --> D[Context Relevance Assessment]

    D -->|Sufficient| E{Learning Intent}
    D -->|Insufficient| F{Retry Available}

    F -->|Yes| G[Rewrite Query]
    G --> C
    F -->|No| H[Insufficient Context Response]

    E -->|QA| I[Grounded Answer Generation]
    E -->|Notes| J[Study Notes Generation]
    E -->|Quiz| K[Structured Quiz Generation]

    I --> L[Answer Citation Validation]
    J --> L

    K --> M[Pydantic Schema Validation]
    M --> N[Question Count Validation]
    N --> O[Quiz Citation Validation]

    L --> P[Return Learning Content]
    O --> Q[Return Validated Quiz]

    Q --> R[Collect User Answers]
    R --> S[Validate Submission]
    S --> T[Deterministic Quiz Evaluation]
    T --> V[Score and Answer Review]
```

The diagram represents the logical workflow.

QA, notes and quiz generation share the existing
LangGraph generation node.

Quiz evaluation is performed outside LangGraph.

Error-handling branches are omitted from this
diagram for readability.

## 6. Study Notes Generation

Study notes are generated using a dedicated
NOTES_PROMPT.

The notes prompt instructs the LLM to:

- Use only retrieved learning context.
- Organize information into meaningful sections.
- Explain important concepts clearly.
- Include examples when supported by the context.
- Provide source identifiers.
- Abstain when sufficient information is unavailable.

Generated notes pass through the existing
citation validation mechanism.

## 7. Structured Quiz Generation

The quiz generator is implemented in:

app/learning/quiz_generator.py

Quiz schemas are implemented in:

app/learning/quiz_schema.py

### 7.1 Question Count

- Default question count: 5
- Minimum question count: 1
- Maximum question count: 10

Explicit numeric question counts are extracted
from supported user request patterns.

Requests outside the supported range are clamped
to the minimum or maximum.

### 7.2 Question Structure

Every generated question contains:

- Question text
- Exactly four options
- Correct answer index
- Answer explanation
- Source identifiers

Correct answer indices are zero-based:

| Option | Index |
|---|---|
| A | 0 |
| B | 1 |
| C | 2 |
| D | 3 |

### 7.3 Structured Output

The quiz generator uses LangChain structured output
with JSON mode and Pydantic validation.

The validation layer checks:

- Required fields
- Non-empty question text
- Exactly four options
- Distinct options
- Valid correct answer indices
- Non-empty explanations
- Valid source identifier format
- Duplicate question text
- Maximum supported quiz size

The generator additionally validates the exact
requested question count and verifies source
identifiers against retrieved sources.

Invalid generated quizzes are rejected.

### 7.4 Quiz-Specific LLM Configuration

The shared LLM configuration uses a maximum
output token budget of 1024.

Quiz generation uses a separate copied LLM
configuration with a maximum token budget of 4096.

This allows larger structured responses without
changing the shared configuration used by other
learning operations.

The quiz generation chain is cached to avoid
recreating it for every request.

### 7.5 Source Grounding

Every generated question must contain at least
one valid source identifier.

Source identifiers are mapped to retrieved
document metadata.

References may include:

- PDF page numbers
- PowerPoint slide numbers
- Audio timestamps
- Video timestamps
- YouTube timestamp links

Citation validation confirms that identifiers
exist in the retrieved context.

It does not independently guarantee factual
entailment or answer correctness.

## 8. Deterministic Quiz Evaluation

The scoring engine is implemented in:

app/learning/quiz_evaluator.py

It accepts a validated quiz and a dictionary
of submitted answers.

Example submission:

```python
answers = {
    1: 0,
    2: 2,
    3: 1
}
```

Question numbers are one-based.

Answer indices are zero-based.

Missing question numbers are treated as
unanswered questions.

### 8.1 Submission Validation

The evaluator validates:

- Dictionary submission format
- Integer question numbers
- Valid question number ranges
- Integer answer indices
- Valid option index ranges

Boolean values are rejected as question numbers
and answer indices.

### 8.2 Scoring Policy

- Correct answer: 1 mark
- Incorrect answer: 0 marks
- Unanswered question: 0 marks
- Negative marking: None

Percentage calculation:

Percentage = Correct Answers / Total Questions * 100

Percentages are rounded to two decimal places.

### 8.3 Evaluation Output

The evaluator returns:

- Quiz title
- Total questions
- Attempted questions
- Correct answers
- Incorrect answers
- Unanswered questions
- Final score
- Maximum score
- Percentage
- Individual question results
- Correct answer indices
- Answer explanations
- Source identifiers

### 8.4 Complexity

For n quiz questions:

- Time complexity: O(n)
- Result space complexity: O(n)

Dictionary lookups have average O(1) complexity.

### 8.5 Architectural Benefits

The scoring engine:

- Does not require an LLM.
- Does not require database access.
- Does not require LangGraph execution.
- Produces consistent results for identical inputs.
- Does not modify the original quiz.
- Can be reused by the future FastAPI backend.

## 9. Error Handling

The learning workflow handles:

- Unsupported requests
- Insufficient retrieved context
- Retrieval failures
- Relevance assessment failures
- Query rewriting failures
- Invalid structured output
- Incorrect generated question counts
- Invalid source identifiers
- Invalid quiz submissions
- LLM generation failures

The existing corrective retrieval workflow
permits a maximum of one query rewrite.

Quiz generation errors are returned without
introducing an additional corrective loop.

## 10. Testing

The following automated test modules cover
the learning features:

- tests/test_notes_generation.py
- tests/test_quiz_schema.py
- tests/test_quiz_generator.py
- tests/test_quiz_evaluator.py

Existing LangGraph integration and regression
tests also verify the learning workflow.

Confirmed cumulative test results:

| Milestone | Passing Tests |
|---|---:|
| Phase 6 | 429 |
| Phase 7.1 | 441 |
| Phase 7.2 | 485 |
| Phase 7.3 | 515 |

All 515 automated tests passed at the end
of Phase 7.3.

## 11. Terminal Demonstrations

Run the Agentic RAG demonstration:

```powershell
python check_agentic_rag.py
```

Example requests:

- What is PCA?
- Prepare notes on gradient descent
- Generate 3 MCQs on PCA

Run the interactive quiz demonstration:

```powershell
python check_quiz_evaluator.py
```

The interactive demonstration displays questions
without revealing the answer key.

After submission, it displays the score,
correct answers, explanations and references.

## 12. Known Limitations

- Quiz quality depends on retrieved context.
- LLM-generated answers may contain factual errors.
- Citation validation checks identifier validity,
  not complete factual grounding.
- Difficulty is controlled through prompting.
- Exact duplicate questions are rejected, but
  semantic duplicates may still occur.
- LLMs may fail to generate the requested count.
- Larger quizzes may require more output tokens.
- Quiz generation does not include a separate
  generation retry mechanism.
- No historical learning progress is stored.
- No adaptive learning or personalized revision
  is implemented.
- The current demonstrations are local CLI tools.
- Student-facing API answer protection will be
  implemented during Phase 8.

## 13. Phase 7 Deliverables

- Source-grounded study notes
- Structured multiple-choice quizzes
- Pydantic quiz validation
- Question count validation
- Quiz source identifier validation
- Deterministic quiz scoring
- Interactive terminal quiz demonstration
- Automated learning feature tests
- Learning feature documentation
- Recorded performance benchmarks

## 14. Next Phase

Phase 8 will expose the existing learning and
retrieval capabilities through FastAPI and provide
a Streamlit user interface.

No adaptive learning or custom model training
is required for the finalized project scope.
'@ | Set-Content -Path "docs\phase_7_learning_features.md" -Encoding utf8

Write-Host "Phase 7 documentation saved." -ForegroundColor Green
