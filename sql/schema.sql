
-- LearnGraph AI
-- Database initialization for a fresh Supabase project

-- =============================================
-- 1. Enable pgvector
-- =============================================

CREATE SCHEMA IF NOT EXISTS extensions;

CREATE EXTENSION IF NOT EXISTS vector
WITH SCHEMA extensions;


-- =============================================
-- 2. Workspaces table
-- =============================================

CREATE TABLE IF NOT EXISTS public.workspaces (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    name TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT unique_workspace_name
        UNIQUE (name)
);


-- =============================================
-- 3. Documents table
-- =============================================

CREATE TABLE IF NOT EXISTS public.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    workspace_id UUID NOT NULL,

    file_name TEXT NOT NULL,

    source_type TEXT NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT documents_workspace_id_fkey
        FOREIGN KEY (workspace_id)
        REFERENCES public.workspaces(id)
        ON DELETE CASCADE,

    CONSTRAINT documents_source_type_check
        CHECK (
            source_type IN (
                'pdf',
                'pptx',
                'audio',
                'video',
                'youtube'
            )
        ),

    CONSTRAINT unique_workspace_document
        UNIQUE (workspace_id, file_name)
);


-- =============================================
-- 4. Document chunks table
-- =============================================

CREATE TABLE IF NOT EXISTS public.document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    document_id UUID NOT NULL,

    content TEXT NOT NULL,

    page_number INTEGER,

    chunk_index INTEGER NOT NULL,

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    embedding extensions.vector(384) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    CONSTRAINT document_chunks_document_id_fkey
        FOREIGN KEY (document_id)
        REFERENCES public.documents(id)
        ON DELETE CASCADE,

    CONSTRAINT document_chunks_document_id_chunk_index_page_number_key
        UNIQUE (document_id, chunk_index, page_number)
);


-- =============================================
-- 5. Enable Row Level Security
-- =============================================

ALTER TABLE public.workspaces
ENABLE ROW LEVEL SECURITY;

ALTER TABLE public.documents
ENABLE ROW LEVEL SECURITY;

ALTER TABLE public.document_chunks
ENABLE ROW LEVEL SECURITY;


-- =============================================
-- 6. Restrict direct table access
-- =============================================

REVOKE ALL ON TABLE
    public.workspaces,
    public.documents,
    public.document_chunks
FROM PUBLIC, anon, authenticated;

GRANT ALL ON TABLE
    public.workspaces,
    public.documents,
    public.document_chunks
TO service_role;


-- =============================================
-- 7. Remaining setup
-- =============================================

-- After executing this file, execute:
--
-- 1. sql/match_document_chunks.sql
-- 2. sql/keyword_search.sql
--
-- keyword_search.sql creates the generated
-- search_vector column and its GIN index.
--
-- The application uses a privileged server-side
-- Supabase key. Never expose this key publicly.
