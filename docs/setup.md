
# LearnGraph AI — Setup Guide

This guide describes how to configure LearnGraph AI
on a fresh local environment.

## 1. Prerequisites

- Python 3.12
- Git
- Supabase project
- Groq API key
- Internet connection

The application was developed on Windows using
CPU-based machine learning models.

## 2. Virtual Environment

From the repository root, execute:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 3. Install Dependencies

The recorded development environment uses a
CPU-specific PyTorch build.

Install dependencies using:

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Verify dependency compatibility:

```powershell
python -m pip check
```

If the pinned PyTorch build is unavailable for your
platform, install a compatible CPU build using the
official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

Adjust the local PyTorch requirement accordingly
before installing the remaining dependencies.

The pinned requirements represent the development
environment. Fresh installation portability across
different platforms has not been fully validated.

## 4. Database Initialization

Create a new Supabase project.

Open the Supabase SQL Editor and execute the
following repository files in this exact order:

1. `sql/schema.sql`
2. `sql/match_document_chunks.sql`
3. `sql/keyword_search.sql`

The first script creates the database tables and
enables pgvector and Row Level Security.

The second script creates the workspace-scoped
vector similarity search function.

The third script creates the generated search_vector
column, GIN index and keyword retrieval function.

These scripts are intended for a fresh database.

## 5. Environment Configuration

Copy the environment template:

```powershell
Copy-Item .env.example .env
```

Configure the following variables:

```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_server_side_key
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Use a privileged server-side Supabase key because
the application performs backend database operations.

The Groq model must be available to your account.

Never commit the populated .env file.

## 6. Start the Backend

```powershell
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Backend documentation:

http://127.0.0.1:8000/docs

## 7. Start the Frontend

Open another terminal, activate the virtual
environment and execute:

```powershell
python -m streamlit run frontend/app.py
```

Application URL:

http://127.0.0.1:8501

The first model initialization may require
additional time for downloading model weights.

## 8. Run Automated Tests

```powershell
python -m pytest tests/ -q
```

The recorded development test suite contains
827 passing automated tests.

## 9. Security Notice

LearnGraph AI is a local, single-user prototype.

Authentication and production-grade user
authorization are not implemented.

Keep the backend and frontend bound to localhost.
Do not expose privileged database credentials or
publish the application directly to the internet
without appropriate security controls.

## 10. Setup Validation Status

The application has been successfully developed
and tested in its original development environment.

The database initialization scripts and dependency
installation instructions are provided to support
reproducibility.

A complete fresh installation on a separate
machine has not yet been independently validated.
