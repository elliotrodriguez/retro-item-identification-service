import json
from pathlib import Path

import chromadb
from rich.console import Console

console = Console()

# ChromaDB runs in-process — no server needed. This is the local equivalent
# of what Bedrock Knowledge Bases does with OpenSearch Serverless on AWS.
# Same concept: store text + metadata as vectors, retrieve by similarity.

DB_PATH = "./game_db"


def get_collection() -> chromadb.Collection:
    """Returns the ChromaDB collection, creating it if needed.

    A 'collection' in ChromaDB is like a table in a traditional database,
    but instead of rows and columns, it stores documents as vectors.
    Each document has:
      - an id (unique key)
      - a document (the text that gets embedded into a vector)
      - metadata (structured fields you can filter on — like a WHERE clause)
    """
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(
        name="games",
        metadata={"hnsw:space": "cosine"},
    )


def add_game(
    upc: str,
    title: str,
    platform: str,
    region: str = "NTSC-U",
    publisher: str = "Unknown",
    year: str = "Unknown",
    notes: str = "",
) -> None:
    """Add a single game to the knowledge base.

    The 'document' field is a human-readable description that ChromaDB
    will embed into a vector. When you search later, your query gets
    embedded the same way, and ChromaDB finds the closest matches.

    The 'metadata' fields are exact-match filterable — useful for
    narrowing results by platform or region before doing semantic search.
    """
    collection = get_collection()

    # Build a rich text description that embeds well for semantic search
    document = f"{title} for {platform}. Published by {publisher}."
    if year != "Unknown":
        document += f" Released {year}."
    if region != "Unknown":
        document += f" Region: {region}."
    if notes:
        document += f" {notes}"

    collection.upsert(
        ids=[upc],
        documents=[document],
        metadatas=[
            {
                "upc": upc,
                "title": title,
                "platform": platform,
                "region": region,
                "publisher": publisher,
                "year": year,
            }
        ],
    )
    console.print(f"[green]Added:[/green] {title} ({platform}) — UPC: {upc}")


def lookup_by_barcode(upc: str) -> dict | None:
    """Exact barcode lookup — fast and deterministic.

    This queries ChromaDB's metadata filter, not semantic search.
    It's the equivalent of a SQL WHERE clause: give me the row
    where upc = '0810023036869'.
    """
    collection = get_collection()

    results = collection.get(
        ids=[upc],
        include=["metadatas", "documents"],
    )

    if results["ids"]:
        metadata = results["metadatas"][0]
        metadata["document"] = results["documents"][0]
        console.print(f"[green]Barcode match:[/green] {metadata['title']} ({metadata['platform']})")
        return metadata

    console.print(f"[dim]No exact barcode match for {upc}[/dim]")
    return None


def search_by_description(query: str, platform: str = None, n_results: int = 3) -> list[dict]:
    """Semantic search — finds games similar to the query text.

    This is the RAG retrieval step. ChromaDB embeds your query into
    the same vector space as the stored documents, then finds the
    nearest neighbors. 'Nearest' means semantically similar — so
    searching 'side-scrolling platformer SNES' would find Super Mario
    World even if those exact words aren't in the document.

    The optional platform filter narrows results before semantic
    search runs — like adding a WHERE clause before a full-text search.
    """
    collection = get_collection()

    if collection.count() == 0:
        console.print("[yellow]Knowledge base is empty — run seed_from_csv or add games manually[/yellow]")
        return []

    where_filter = {"platform": platform} if platform and platform != "Unknown" else None

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        where=where_filter,
        include=["metadatas", "documents", "distances"],
    )

    matches = []
    for i, doc_id in enumerate(results["ids"][0]):
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        metadata["distance"] = distance
        metadata["document"] = results["documents"][0][i]
        matches.append(metadata)

    if matches:
        console.print(f"[cyan]Found {len(matches)} similar items in knowledge base[/cyan]")
    else:
        console.print("[dim]No semantic matches found[/dim]")

    return matches


def seed_from_csv(csv_path: str | Path) -> int:
    """Bulk-load games from a CSV file into the knowledge base.

    Expected CSV columns: upc, title, platform, region, publisher, year, notes
    (notes is optional)

    This is how you'd populate the knowledge base from a data dump —
    retro game community CSVs, PriceCharting exports, or your own spreadsheet.
    """
    import csv

    csv_path = Path(csv_path)
    if not csv_path.exists():
        console.print(f"[red]CSV not found: {csv_path}[/red]")
        return 0

    count = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            add_game(
                upc=row["upc"].strip(),
                title=row["title"].strip(),
                platform=row["platform"].strip(),
                region=row.get("region", "NTSC-U").strip(),
                publisher=row.get("publisher", "Unknown").strip(),
                year=row.get("year", "Unknown").strip(),
                notes=row.get("notes", "").strip(),
            )
            count += 1

    console.print(f"[green]Seeded {count} games into knowledge base[/green]")
    return count


def seed_sample_data() -> None:
    """Loads a handful of well-known retro games for testing.

    Replace this with your actual collection or a CSV import.
    """
    sample_games = [
        {
            "upc": "0045496630034",
            "title": "Super Mario Bros.",
            "platform": "NES",
            "publisher": "Nintendo",
            "year": "1985",
            "notes": "Launch title. 5-screw and 3-screw cart variants exist.",
        },
        {
            "upc": "0045496830076",
            "title": "The Legend of Zelda: A Link to the Past",
            "platform": "SNES",
            "publisher": "Nintendo",
            "year": "1992",
            "notes": "Gold-tinted Player's Choice variant exists.",
        },
        {
            "upc": "0021481100003",
            "title": "Final Fantasy VII",
            "platform": "PS1",
            "publisher": "Square",
            "year": "1997",
            "notes": "Greatest Hits variant has green label. Original is black label.",
        },
        {
            "upc": "0045496741464",
            "title": "GoldenEye 007",
            "platform": "N64",
            "publisher": "Nintendo",
            "year": "1997",
            "notes": "Player's Choice variant exists. One of the best-selling N64 titles.",
        },
        {
            "upc": "0711719462125",
            "title": "Metal Gear Solid",
            "platform": "PS1",
            "publisher": "Konami",
            "year": "1998",
            "notes": "Greatest Hits variant. Original black label commands premium.",
        },
    ]

    for game in sample_games:
        add_game(**game)

    console.print(f"[green]Loaded {len(sample_games)} sample games[/green]")


def get_stats() -> dict:
    """Returns basic stats about the knowledge base."""
    collection = get_collection()
    return {
        "total_games": collection.count(),
        "db_path": DB_PATH,
    }
