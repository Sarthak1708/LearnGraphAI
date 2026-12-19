
# LearnGraph AI

### Multi-Source Agentic RAG Learning Assistant

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-purple)
![Supabase](https://img.shields.io/badge/Supabase-Database-3ECF8E)
![Tests](https://img.shields.io/badge/Tests-827_Passed-success)
![Status](https://img.shields.io/badge/Status-Functional_Prototype-success)

## Project Overview

LearnGraph AI is a multi-source, agentic Retrieval-Augmented Generation (RAG) learning assistant that transforms educational resources into an interactive learning experience.

The application allows users to upload documents, presentations, audio recordings, videos and YouTube links into dedicated learning workspaces.

It combines semantic search, keyword-based retrieval, Reciprocal Rank Fusion, cross-encoder reranking and a LangGraph-based corrective retrieval workflow to generate source-grounded answers, structured study notes and interactive quizzes.

The system is designed to reduce unsupported responses by assessing retrieved context, rewriting queries when necessary and abstaining when sufficient information is unavailable.

![Application Dashboard](docs/screenshots/dashboard1.png)

---

## Problem Statement

Students frequently study from multiple disconnected resources, including PDFs, presentations, recorded lectures and online videos.

Traditional learning workflows require manually searching through these resources, preparing notes and creating practice questions.

General-purpose language models may also generate answers that are not grounded in the student's learning material.

LearnGraph AI addresses these challenges through a unified, source-grounded learning platform with intelligent retrieval, automated study material generation and interactive assessment.

---

## Key Features

| Feature | Description |
|---|---|
| Multi-Source Ingestion | Supports PDF, PPTX, audio, video and YouTube transcripts |
| Workspace Management | Organizes learning resources into independent workspaces |
| Semantic Search | Retrieves relevant content using dense vector embeddings |
| Keyword Search | Uses PostgreSQL full-text search for lexical matching |
| Hybrid Retrieval | Combines dense and keyword search using Reciprocal Rank Fusion |
| Cross-Encoder Reranking | Refines candidate rankings using query-document relevance scores |
| Agentic RAG | Uses LangGraph to orchestrate retrieval and response generation |
| Corrective Retrieval | Rewrites queries and retries retrieval when context is insufficient |
| Source Citations | References document pages, slides and media timestamps |
| Study Notes | Generates structured notes grounded in learning resources |
| Quiz Generation | Creates multiple-choice questions with explanations and citations |
| Deterministic Scoring | Evaluates quiz submissions without additional LLM calls |
| Performance Monitoring | Displays execution traces, latency and final-generation token usage |
| REST API | Provides a FastAPI backend with interactive Swagger documentation |

---

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Frontend]
    UI --> API[FastAPI Backend]

    API --> WS[Workspace Management]
    API --> ING[Multi-Source Ingestion]
    API --> AG[LangGraph Agent]
    API --> QE[Deterministic Quiz Evaluation]

    ING --> PRE[Preprocessing and Chunking]
    PRE --> EMB[BGE Embedding Model]
    EMB --> DB[(Supabase PostgreSQL and pgvector)]

    WS --> DB

    AG --> RET[Retrieval Manager]
    RET <--> DB
    RET --> AG

    AG <--> LLM[Groq LLM]
    AG --> OUT[Answers, Notes and Quizzes]
    OUT --> API
    QE --> API
```

### Architecture Components

- **Presentation Layer:** Streamlit-based interactive user interface.
- **Application Layer:** FastAPI routes, validation and service orchestration.
- **Ingestion Layer:** Source-specific extraction, transcription and preprocessing.
- **Retrieval Layer:** Dense search, keyword search, rank fusion and reranking.
- **Agent Layer:** Intent classification, relevance assessment, corrective retrieval and generation.
- **Learning Layer:** Structured quiz generation and deterministic evaluation.
- **Storage Layer:** Supabase PostgreSQL with pgvector and full-text search.

---

## Multi-Source Ingestion Pipeline

LearnGraph AI processes five different learning resource types through a unified ingestion pipeline.

```mermaid
flowchart TD
    PDF[PDF Documents] --> P[PyMuPDF]
    PPT[PPTX Presentations] --> S[python-pptx]
    AUDIO[Audio Recordings] --> W[Faster Whisper]
    VIDEO[Video Recordings] --> W
    YT[YouTube Links] --> Y[YouTube Transcript API]

    P --> CLEAN[Text Cleaning]
    S --> CLEAN
    W --> GROUP[Transcript Grouping]
    Y --> GROUP

    CLEAN --> CH[Text Chunking]
    GROUP --> CH

    CH --> META[Source Metadata]
    META --> EMB[BGE Embedding Generation]
    EMB --> DB[(Supabase Vector Database)]
```

### Supported Sources

| Source | Processing Method | Citation Location |
|---|---|---|
| PDF | PyMuPDF | Page number |
| PPTX | python-pptx | Slide number |
| Audio | Faster Whisper | Timestamp |
| Video | Faster Whisper | Timestamp |
| YouTube | YouTube Transcript API | Timestamp and video link |

### Ingestion Configuration

| Parameter | Configuration |
|---|---|
| Chunk size | 1000 characters |
| Chunk overlap | 150 characters |
| Embedding dimension | 384 |
| Embedding batch size | 8 |
| Maximum sources per workspace | 5 |
| Maximum PDF pages | 100 |
| Maximum presentation slides | 100 |
| Maximum media duration | 30 minutes |

Source metadata is preserved throughout ingestion and retrieval to support traceable citations.

---

## Retrieval Architecture

The application provides three configurable retrieval strategies.

### 1. Dense Retrieval

Dense retrieval converts the user's query into a vector embedding and retrieves semantically similar chunks using pgvector cosine similarity.

Embedding model:

`BAAI/bge-small-en-v1.5`

### 2. Hybrid Retrieval

Hybrid retrieval combines dense vector search with PostgreSQL full-text search.

Reciprocal Rank Fusion combines the rankings from both retrieval methods without requiring their raw scores to share the same scale.

The fusion score is calculated as:

$$
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
$$

The default RRF constant is 60.

### 3. Advanced Retrieval

Advanced retrieval extends hybrid retrieval with cross-encoder reranking.

Reranking model:

`cross-encoder/ms-marco-MiniLM-L6-v2`

The cross-encoder jointly evaluates the query and candidate passage to refine the relevance ranking.

```mermaid
flowchart TD
    Q[User Query] --> D[Dense Vector Search]
    Q --> K[PostgreSQL Full-Text Search]

    D --> DC[Dense Candidates]
    K --> KC[Keyword Candidates]

    DC --> RRF[Reciprocal Rank Fusion]
    KC --> RRF

    RRF --> CE[Cross-Encoder Reranking]
    CE --> TOP[Top-K Relevant Chunks]
    TOP --> CTX[Context Construction]
    CTX --> CITE[Source References]
```

### Retrieval Configuration

| Parameter | Default |
|---|---|
| Dense candidates for hybrid retrieval | 20 |
| Keyword candidates for hybrid retrieval | 20 |
| Fusion candidates for advanced retrieval | 20 |
| Final retrieved chunks | 5 |
| RRF constant | 60 |
| Reranker batch size | 8 |

Candidate counts can increase when a larger supported top-k value is requested.

---

## Agentic RAG Workflow

LearnGraph AI uses LangGraph to implement a stateful, conditional retrieval and generation workflow.

Instead of directly generating an answer after retrieval, the agent first evaluates whether the retrieved context is sufficient.

```mermaid
flowchart TD
    START([User Request]) --> INTENT[Classify Intent]

    INTENT -->|Question, Notes or Quiz| RET[Retrieve Documents]
    INTENT -->|Unsupported Request| UNS[Unsupported Response]

    RET --> REL[Assess Context Relevance]

    REL -->|Sufficient Context| GEN[Generate Response]
    REL -->|Insufficient Context| CHECK{Retry Available?}

    CHECK -->|Yes| RW[Rewrite Query]
    RW --> RET

    CHECK -->|No| ABS[Abstain]

    GEN --> VAL[Validate Citation References]

    VAL -->|Valid| SUCCESS([Final Response])
    VAL -->|Invalid| ERR[Error Handling]

    RET -->|Failure| ERR
    REL -->|Failure| ERR
    RW -->|Failure| ERR

    UNS --> END([End])
    ABS --> END
    ERR --> END
    SUCCESS --> END
```

### Agent Responsibilities

1. Classify the user request into question answering, notes generation, quiz generation or unsupported intent.
2. Retrieve relevant learning material from the selected workspace.
3. Assess the sufficiency of the retrieved context.
4. Rewrite the query when additional retrieval is required.
5. Perform a maximum of one corrective retrieval retry.
6. Generate a response using the available learning material.
7. Validate citation references against the retrieved sources.
8. Abstain when sufficient supporting context cannot be found.

The retry limit prevents uncontrolled retrieval loops and unnecessary LLM usage.

---

## Application Screenshots

### 1. Overview Dashboard

Displays workspace information, learning resources and available application features.

![Dashboard](docs/screenshots/dashboard1.png)

### 2. Learning Sources

Upload and manage learning resources within a selected workspace.

![Learning Sources](docs/screenshots/learning_sources.png)

### 3. AI Assistant

Ask questions about uploaded learning material using configurable retrieval strategies.

![AI Assistant](docs/screenshots/ai_assistant1.png)

<details>
<summary>Additional AI Assistant screenshots</summary>

![AI Assistant Response](docs/screenshots/ai_assistant2.png)

![AI Assistant Details](docs/screenshots/ai_assistant3.png)

</details>

### 4. Agent Execution Trace

Inspect the agent workflow, retrieval latency, generation latency, retry count and final-generation token usage.

![Agent Execution Trace](docs/screenshots/agent_trace.png)

### 5. Study Notes

Generate structured study notes grounded in uploaded learning resources.

![Study Notes](docs/screenshots/study_notes1.png)

<details>
<summary>Additional study notes screenshot</summary>

![Study Notes Details](docs/screenshots/study_notes2.png)

</details>

### 6. Quiz Studio

Generate interactive multiple-choice quizzes with configurable topics, question counts and difficulty levels.

![Quiz Studio](docs/screenshots/quiz1.png)

<details>
<summary>Additional quiz screenshot</summary>

![Quiz Questions](docs/screenshots/quiz2.png)

</details>

### 7. Quiz Evaluation

Submit answers and receive deterministic scoring, explanations and source references.

![Quiz Results](docs/screenshots/quiz_result1.png)

<details>
<summary>Detailed quiz evaluation screenshots</summary>

![Quiz Evaluation](docs/screenshots/quiz_result2.png)

![Quiz Explanations](docs/screenshots/quiz_result3.png)

</details>

### 8. FastAPI Documentation

Explore and test the available backend endpoints using Swagger UI.

![FastAPI Documentation](docs/screenshots/fastapi_docs.png)

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| Agent Orchestration | LangGraph |
| LLM Integration | LangChain, LangChain-Groq |
| LLM Provider | Groq |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Reranking Model | ms-marco-MiniLM-L6-v2 |
| Vector Database | Supabase, PostgreSQL, pgvector |
| Keyword Retrieval | PostgreSQL Full-Text Search |
| Speech Recognition | Faster Whisper |
| PDF Processing | PyMuPDF |
| Presentation Processing | python-pptx |
| YouTube Processing | youtube-transcript-api |
| Data Validation | Pydantic |
| Model Execution | Sentence Transformers, PyTorch |
| Testing | Pytest |
| Version Control | Git |

---

## Repository Structure

```text
LearnGraphAI/
│
├── app/
│   ├── agents/
│   │   ├── nodes/
│   │   ├── graph.py
│   │   ├── routing.py
│   │   └── state.py
│   │
│   ├── api/
│   │   ├── routes/
│   │   ├── services/
│   │   ├── main.py
│   │   └── schemas.py
│   │
│   ├── database/
│   ├── embeddings/
│   ├── evaluation/
│   ├── ingestion/
│   ├── learning/
│   ├── llm/
│   ├── preprocessing/
│   ├── rag/
│   ├── retrieval/
│   ├── transcription/
│   └── utils/
│
├── frontend/
│   ├── components/
│   ├── views/
│   ├── api_client.py
│   ├── app.py
│   ├── session.py
│   └── styles.py
│
├── sql/
│   ├── keyword_search.sql
│   └── match_document_chunks.sql
│
├── tests/
│
├── docs/
│   ├── screenshots/
│   ├── agentic_rag_architecture.md
│   ├── phase_3_benchmarks.md
│   ├── phase_4_benchmarks.md
│   ├── phase_5_benchmarks.md
│   ├── phase_6_agentic_rag.md
│   ├── phase_7_benchmarks.md
│   ├── phase_7_learning_features.md
│   └── phase_8_application_integration.md
│
├── .streamlit/
│   └── config.toml
│
├── benchmark_retrieval.py
├── prepare_evaluation_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

The repository also contains development and diagnostic scripts used during incremental implementation and testing.

---

## Installation and Local Setup

### Prerequisites

- Python 3.12
- Git
- Supabase project
- Groq API key
- Internet connection for initial model downloads and cloud services

A GPU is not required for the current CPU-based configuration.

### Step 1: Obtain the Repository

Clone the repository using the URL provided on its GitHub repository page.

Alternatively, download the repository as a ZIP file and extract it.

Open a terminal inside the project directory.

### Step 2: Create a Virtual Environment

For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project was developed using a CPU-specific PyTorch installation. Depending on the platform and package index, PyTorch may require a separate compatible installation.

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_server_side_key
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

The Groq model is configurable and must be available to the configured account.

Never commit the `.env` file or expose privileged Supabase credentials in frontend code.

### Step 5: Configure Supabase

Create a Supabase project with the following database components:

- pgvector extension
- Workspaces table
- Documents table
- Chunks table with 384-dimensional embeddings
- PostgreSQL full-text search index
- Vector and keyword retrieval functions

The existing retrieval SQL scripts are available in:

```text
sql/match_document_chunks.sql
sql/keyword_search.sql
```

Initialize the required database schema before executing these retrieval functions.

### Step 6: Start the FastAPI Backend

Open a terminal with the virtual environment activated.

```powershell
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Backend:

http://127.0.0.1:8000

Swagger documentation:

http://127.0.0.1:8000/docs

### Step 7: Start the Streamlit Frontend

Open a second terminal with the virtual environment activated.

```powershell
python -m streamlit run frontend/app.py
```

Open:

http://127.0.0.1:8501

The first execution may take additional time while the required machine learning models are downloaded and initialized.

---

## How to Use

1. Create a learning workspace.
2. Upload learning resources or provide a supported YouTube link.
3. Wait for extraction, preprocessing and embedding generation.
4. Open the AI Assistant.
5. Select a retrieval strategy and ask questions about the uploaded resources.
6. Review generated answers and source citations.
7. Generate structured study notes.
8. Open Quiz Studio and generate a quiz.
9. Submit answers and review scores and explanations.

---

## Testing and Validation

The application was developed incrementally with automated unit tests, integration-oriented tests and manual application validation.

### Recorded Testing Results

| Validation Category | Result |
|---|---:|
| Automated tests | 827 passed |
| Multi-source ingestion checks | 12/12 |
| Learning feature checks | 26/26 |
| Workspace integration checks | 18/18 |
| Application smoke tests | 5/5 |
| Dependency and security checks | 14/14 |
| Total recorded passing checks | 902 |

The total includes automated tests and additional manual or operational checks. It does not represent 902 unique automated tests.

### Run the Test Suite

```powershell
python -m pytest tests/ -q
```

Recorded final Phase 8 result:

```text
827 passed in 30.97s
```

Execution time depends on the hardware and environment.

### Test Coverage Areas

- Source ingestion and preprocessing
- Transcript processing
- Embedding generation
- Semantic and hybrid retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Retrieval evaluation metrics
- LangGraph routing and corrective retrieval
- Context construction and citation validation
- Study notes generation
- Quiz generation and scoring
- API validation and error handling
- Frontend session management
- Workspace integration

---

## Performance and Evaluation

Development-stage benchmarks were recorded throughout the implementation.

### Embedding Benchmark

| Parameter | Recorded Result |
|---|---:|
| PDF chunks processed | 323 |
| Embedding dimensions | 384 |
| Embedding generation time | 52.12 seconds |
| Execution device | CPU |

### Multi-Source Processing

| Operation | Recorded Result |
|---|---:|
| Audio duration | 165.92 seconds |
| Audio transcription time | 24.29 seconds |
| Audio transcript segments | 28 |
| YouTube transcript chunks | 37 |
| Observed YouTube ingestion time | Approximately 11 seconds |

These measurements represent individual development runs rather than production-scale averages.

### Retrieval Evaluation

An initial manually judged retrieval benchmark was conducted using Recall@5, MRR@5 and NDCG@5.

| Retrieval Strategy | Recall@5 | MRR@5 | NDCG@5 | Latency |
|---|---:|---:|---:|---:|
| Dense | 0.600 | 0.500 | 0.491 | 0.817s |
| Hybrid | 0.600 | 1.000 | 0.616 | 0.605s |
| Advanced | 0.600 | 0.500 | 0.530 | 1.677s |

The benchmark covers one manually labelled question using pooled relevance judgements.

The results demonstrate the evaluation workflow and illustrate retrieval quality and latency trade-offs. They are not sufficient to establish that any retrieval strategy is universally superior.

### Corrective Retrieval Validation

An empty-workspace test verified that the agent:

- Detected insufficient context.
- Performed one corrective retrieval retry.
- Returned an abstention response.
- Avoided unsupported source citations.

Additional implementation details and historical measurements are available in the `docs/` directory.

---

## Engineering Decisions

| Decision | Rationale |
|---|---|
| BGE-small embeddings | Compact model suitable for CPU-based execution |
| PostgreSQL and pgvector | Unified relational and vector storage |
| Hybrid retrieval | Combines semantic similarity and lexical matching |
| Reciprocal Rank Fusion | Avoids direct comparison of incompatible retrieval scores |
| Cross-encoder reranking | Refines candidate relevance at additional computational cost |
| LangGraph | Supports explicit state management and conditional routing |
| Bounded corrective retrieval | Limits unnecessary retrieval and generation overhead |
| Deterministic quiz scoring | Produces reproducible results without LLM evaluation |
| FastAPI and Streamlit separation | Separates backend services from presentation logic |
| Source metadata preservation | Supports traceable learning responses |

---

## Security and Reliability

The current implementation includes:

- Environment-based credential configuration.
- Workspace-scoped document retrieval.
- File type and file size validation.
- Duplicate source checks.
- Bounded source capacity.
- Input validation using Pydantic.
- Controlled corrective retrieval retries.
- Citation reference validation.
- Generic API error responses.
- Localhost-bound frontend and backend services.

The application is intended as a local, single-user prototype rather than a production multi-tenant service.

---

## Current Limitations

- Authentication and user-level authorization are not implemented.
- Workspace filtering is not a production security boundary.
- Quiz sessions are stored in memory and are lost when the backend restarts.
- Scanned PDFs requiring OCR are not supported.
- YouTube ingestion depends on transcript availability.
- Audio and video transcription quality depends on recording quality.
- Cross-encoder reranking introduces additional CPU latency.
- Citation validation checks reference identifiers, not semantic entailment of every generated claim.
- Retrieved documents may contain misleading instructions; comprehensive prompt-injection protection is not implemented.
- Token metrics represent final-generation usage rather than complete agent-wide token consumption.
- Retrieval benchmarking is limited to a small initial evaluation.
- Production-scale concurrency and load testing have not been performed.

---

## Future Enhancements

Potential extensions include:

- User authentication and persistent learning profiles.
- Persistent quiz history and progress tracking.
- Adaptive learning and personalized revision.
- OCR support for scanned documents.
- Expanded retrieval and answer-quality evaluation.
- Background ingestion and task queues.
- Streaming responses.
- Containerized deployment.
- Production-grade monitoring and access control.

These are potential improvements and are not part of the current implementation.

---

## Project Status

Functional local prototype with completed application development and integration testing.

The project demonstrates practical implementation of:

- Retrieval-Augmented Generation
- Agentic AI workflows
- Multi-source document processing
- Semantic and lexical retrieval
- Vector databases
- LLM orchestration
- Backend API development
- Interactive frontend development
- Automated software testing

---

## Author

**Sarthak Patel**

Developed as an AI engineering portfolio project with a focus on agentic RAG, intelligent retrieval and source-grounded learning applications.
