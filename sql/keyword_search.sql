-- Create a searchable text representation
ALTER TABLE public.document_chunks
ADD COLUMN IF NOT EXISTS search_vector tsvector
GENERATED ALWAYS AS (
    to_tsvector('english', coalesce(content, ''))
) STORED;


-- Create a GIN index for full-text search
CREATE INDEX IF NOT EXISTS idx_document_chunks_search
ON public.document_chunks
USING GIN (search_vector);

CREATE OR REPLACE FUNCTION public.search_document_keywords(
    search_query TEXT,
    target_workspace_id UUID,
    match_count INTEGER DEFAULT 5
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    source TEXT,
    content TEXT,
    page_number INTEGER,
    chunk_index INTEGER,
    metadata JSONB,
    keyword_score DOUBLE PRECISION
)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
    WITH query AS (
        SELECT websearch_to_tsquery(
            'english',
            search_query
        ) AS ts_query
    )
    SELECT
        c.id,
        c.document_id,
        d.file_name,
        c.content,
        c.page_number,
        c.chunk_index,
        c.metadata,
        ts_rank_cd(
            c.search_vector,
            q.ts_query
        )::DOUBLE PRECISION AS keyword_score

    FROM public.document_chunks c

    JOIN public.documents d
        ON c.document_id = d.id

    CROSS JOIN query q

    WHERE d.workspace_id = target_workspace_id
        AND c.search_vector @@ q.ts_query

    ORDER BY keyword_score DESC, c.id

    LIMIT LEAST(GREATEST(match_count, 1), 100);
$$;


REVOKE EXECUTE ON FUNCTION
public.search_document_keywords(TEXT, UUID, INTEGER)
FROM PUBLIC, anon, authenticated;

GRANT EXECUTE ON FUNCTION
public.search_document_keywords(TEXT, UUID, INTEGER)
TO service_role;