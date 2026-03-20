from rich.console import Console

from schemas import GameItemAttributes

console = Console()


# --- Tool Registry ---
# In agent frameworks, tools are functions with a name, description, and parameter schema.
# The model reads the descriptions to decide WHICH tool to call and WITH WHAT arguments.
# This is the same concept whether you're using Bedrock Agents, LangChain, or rolling your own.

TOOLS = [
    {
        "name": "search_game_item",
        "description": (
            "Search for a retro video game, console, or accessory based on its attributes. "
            "Use this when you have extracted visual details from a photo "
            "and want to identify it or find its market value."
        ),
        "parameters": {
            "query": "A search string combining the item's key identifying attributes",
            "platform": "The platform, if known (NES, SNES, PS1, etc.)",
            "region": "The region, if known (NTSC-U, NTSC-J, PAL)",
        },
    },
]


def build_search_query(attrs: GameItemAttributes) -> str:
    """Converts structured attributes into a search query string.

    This is the 'glue' between the vision model's output and the search tool's input.
    A smarter version (Phase 3) lets the agent build its own queries dynamically.
    """
    parts = []

    if attrs.title and attrs.title != "Unknown" and "error" not in attrs.title.lower():
        parts.append(attrs.title)

    if attrs.platform and attrs.platform != "Unknown":
        parts.append(attrs.platform)

    if attrs.region and attrs.region != "Unknown":
        parts.append(attrs.region)

    if attrs.format and attrs.format not in ("Unknown", "unknown"):
        parts.append(attrs.format)

    if attrs.variant_notes:
        parts.append(attrs.variant_notes)

    for marking in attrs.visible_markings[:2]:
        parts.append(marking)

    return " ".join(parts)


def search_game_item(query: str, barcode: str = None, platform: str = None) -> list[dict]:
    """Search the knowledge base for a game item.

    Two paths:
      1. If barcode is provided → exact lookup (fast, deterministic)
      2. Fallback to semantic search using the query text

    This is the Phase 2 upgrade — real retrieval instead of a stub.
    On AWS, this same pattern maps to a Bedrock Knowledge Base
    retrieval action inside a Bedrock Agent.
    """
    from knowledge import lookup_by_barcode, search_by_description

    # Path 1: Exact barcode lookup
    if barcode:
        match = lookup_by_barcode(barcode)
        if match:
            return [{"source": "barcode_lookup", **match}]

    # Path 2: Semantic search fallback
    console.print(f"[cyan]Semantic search:[/cyan] {query}")
    matches = search_by_description(query, platform=platform)
    return [{"source": "semantic_search", **m} for m in matches]
