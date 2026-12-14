from app.database.supabase_client import (
    get_supabase_client
)


MAX_SOURCES_PER_WORKSPACE = 5


class WorkspaceNotFoundError(Exception):
    pass


class DuplicateWorkspaceError(Exception):
    pass


def list_workspaces() -> list[dict]:

    client = get_supabase_client()

    response = (
        client.table("workspaces")
        .select("id,name")
        .order("name")
        .execute()
    )

    return response.data or []


def get_workspace(workspace_id: str) -> dict:

    client = get_supabase_client()

    response = (
        client.table("workspaces")
        .select("id,name")
        .eq("id", workspace_id)
        .limit(1)
        .execute()
    )

    if not response.data:

        raise WorkspaceNotFoundError(
            "Workspace not found."
        )

    return response.data[0]


def create_workspace(name: str) -> dict:

    name = name.strip()

    if not name or len(name) > 100:

        raise ValueError(
            "Workspace name must contain 1 to 100 characters."
        )

    client = get_supabase_client()

    existing = (
        client.table("workspaces")
        .select("id")
        .eq("name", name)
        .limit(1)
        .execute()
    )

    if existing.data:

        raise DuplicateWorkspaceError(
            "A workspace with this name already exists."
        )

    try:

        response = (
            client.table("workspaces")
            .insert({"name": name})
            .execute()
        )

    except Exception as error:

        if str(getattr(error, "code", "")) == "23505":

            raise DuplicateWorkspaceError(
                "A workspace with this name already exists."
            ) from error

        raise

    if not response.data:

        raise RuntimeError(
            "Workspace creation failed."
        )

    # Return only fields required by WorkspaceResponse

    workspace = response.data[0]

    return {
        "id": workspace["id"],
        "name": workspace["name"]
    }


def list_workspace_sources(
    workspace_id: str
) -> list[dict]:

    get_workspace(workspace_id)

    client = get_supabase_client()

    response = (
        client.table("documents")
        .select("id,workspace_id,file_name,source_type")
        .eq("workspace_id", workspace_id)
        .order("file_name")
        .execute()
    )

    return response.data or []


def count_workspace_sources(
    workspace_id: str
) -> int:

    client = get_supabase_client()

    response = (
        client.table("documents")
        .select("id", count="exact")
        .eq("workspace_id", workspace_id)
        .limit(1)
        .execute()
    )

    return response.count or 0