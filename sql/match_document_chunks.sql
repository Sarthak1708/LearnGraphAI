CREATE OR REPLACE FUNCTION public.match_document_chunks(
    query_embedding extensions.vector(384),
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
    similarity DOUBLE PRECISION
)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
    SELECT
        c.id AS chunk_id,
        c.document_id,
        d.file_name AS source,
        c.content,
        c.page_number,
        c.chunk_index,
        c.metadata,

        1 - (c.embedding <=> query_embedding)
            AS similarity

    FROM public.document_chunks c

    JOIN public.documents d
        ON c.document_id = d.id

    WHERE d.workspace_id = target_workspace_id

    ORDER BY
        c.embedding <=> query_embedding ASC

    LIMIT LEAST(GREATEST(match_count, 1), 100);
$$;


REVOKE EXECUTE ON FUNCTION
public.match_document_chunks(
    extensions.vector, UUID, INTEGER
)
FROM PUBLIC, anon, authenticated;


GRANT EXECUTE ON FUNCTION
public.match_document_chunks(
    extensions.vector, UUID, INTEGER
)
TO service_role;