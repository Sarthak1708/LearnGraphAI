from app.database.supabase_client import get_supabase_client


def main():

    print("=" * 60)
    print("LEARNGRAPH AI - DATABASE VERIFICATION")
    print("=" * 60)

    client = get_supabase_client()

    print("Supabase client initialized!")

    tables = [
        "workspaces",
        "documents",
        "document_chunks"
    ]

    for table in tables:

        response = (
            client.table(table)
            .select("id", count="exact")
            .limit(1)
            .execute()
        )

        print(f"\nTable: {table}")
        print("Connection: Successful")
        print("Total records:", response.count)

    print(
        "\nClient caching verified:",
        client is get_supabase_client()
    )

    print("\nDatabase verification successful!")


if __name__ == "__main__":
    main()