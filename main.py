import json
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from capture import (
    capture_from_webcam,
    load_image_as_base64,
    load_multiple_as_base64,
    group_images_by_item,
)
from barcode import scan_for_barcodes
from vision import analyze_item
from tools import build_search_query, search_game_item
from schemas import IdentificationResult

console = Console()


def process_item(image_paths: list[Path]) -> IdentificationResult:
    """The updated pipeline: multi-image + barcode → vision → search → result.

    1. Try barcode scan first (fast, deterministic)
    2. Send ALL images to vision model for condition/details
    3. Combine barcode ID + vision assessment
    """
    names = [p.name for p in image_paths]
    console.print(f"\n[bold]Analyzing item:[/bold] {', '.join(names)}")

    # Step 1: Scan all images for barcodes
    barcode = scan_for_barcodes(image_paths)

    # Step 2: Encode all images and send to vision model
    images_b64 = load_multiple_as_base64(image_paths)
    with console.status(f"[cyan]Analyzing {len(images_b64)} image(s)...[/cyan]"):
        attributes = analyze_item(images_b64)
    console.print("[dim]  → Attributes extracted[/dim]")

    # Step 3: Search the knowledge base — barcode for ID, description as fallback
    query = build_search_query(attributes)
    search_results = search_game_item(
        query=query,
        barcode=barcode,
        platform=attributes.platform,
    )

    # If barcode lookup returned a match, enrich the attributes with it
    if search_results and search_results[0].get("source") == "barcode_lookup":
        match = search_results[0]
        if attributes.title == "Unknown":
            attributes.title = match.get("title", attributes.title)
        if attributes.platform == "Unknown":
            attributes.platform = match.get("platform", attributes.platform)
        if attributes.publisher == "Unknown":
            attributes.publisher = match.get("publisher", attributes.publisher)
        if attributes.region == "Unknown":
            attributes.region = match.get("region", attributes.region)

    result = IdentificationResult(
        attributes=attributes,
        search_results=search_results,
        best_match=attributes.title,
        match_confidence=attributes.confidence,
    )

    display_result(result, barcode)
    save_result(result, image_paths[0])
    return result


def display_result(result: IdentificationResult, barcode: str | None = None):
    """Pretty-print the identification result to the terminal."""

    attrs = result.attributes
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Field", style="bold cyan", width=22)
    table.add_column("Value")

    table.add_row("Title", attrs.title)
    table.add_row("Platform", attrs.platform)
    table.add_row("Type", attrs.item_type)
    table.add_row("Region", attrs.region)
    table.add_row("Publisher", attrs.publisher)
    if barcode:
        table.add_row("Barcode", barcode)
    table.add_row("Format", attrs.format)
    table.add_row("Has manual", attrs.has_manual)
    table.add_row("Has box", attrs.has_box)
    table.add_row("Has inserts", attrs.has_inserts)
    table.add_row("Label condition", attrs.label_condition)
    table.add_row("Media condition", attrs.media_condition)
    table.add_row("Box condition", attrs.box_condition)
    table.add_row("Overall grade", attrs.overall_condition_grade)
    table.add_row("Variant", attrs.variant_notes if attrs.variant_notes else "Standard")
    table.add_row("Markings", ", ".join(attrs.visible_markings) if attrs.visible_markings else "None visible")
    table.add_row("Key features", ", ".join(attrs.distinguishing_features) if attrs.distinguishing_features else "None")
    table.add_row("Confidence", attrs.confidence)

    console.print(Panel(table, title="[bold]Game Item Analysis[/bold]", border_style="green"))

    if attrs.raw_description:
        console.print(
            Panel(attrs.raw_description[:400], title="Model's description", border_style="dim")
        )


def save_result(result: IdentificationResult, image_path: Path):
    """Persist the result as JSON alongside the original image."""
    results_dir = Path("./results")
    results_dir.mkdir(exist_ok=True)

    output_file = results_dir / f"{image_path.stem}_result.json"
    output_file.write_text(result.model_dump_json(indent=2))
    console.print(f"[dim]  → Saved to {output_file}[/dim]")


@click.group()
def cli():
    """Retro Game Collection Scanner"""
    pass


@cli.command()
@click.option("--capture", is_flag=True, help="Multi-shot webcam capture")
@click.option("--image", type=click.Path(exists=True), help="Analyze a single image file")
@click.option("--batch", type=click.Path(exists=True), help="Analyze all images in a folder (grouped by item)")
def scan(capture, image, batch):
    """Scan and identify game items."""

    console.print(
        Panel(
            "[bold]Retro Game Collection Scanner[/bold]\n"
            "Barcode scan + Vision model → Knowledge base lookup",
            border_style="blue",
        )
    )

    if capture:
        paths = capture_from_webcam()
        if paths:
            process_item(paths)

    elif image:
        process_item([Path(image)])

    elif batch:
        item_groups = group_images_by_item(batch)
        if not item_groups:
            console.print("[yellow]No images found in folder[/yellow]")
            return
        console.print(f"[cyan]Found {len(item_groups)} item(s) ({sum(len(g) for g in item_groups)} total images)[/cyan]")
        for group in item_groups:
            process_item(group)

    else:
        photos_dir = Path("./photos")
        if photos_dir.exists():
            item_groups = group_images_by_item(photos_dir)
            if item_groups:
                console.print(f"[cyan]Found {len(item_groups)} item(s) in ./photos/[/cyan]")
                for group in item_groups:
                    process_item(group)
                return

        console.print("[yellow]No input specified. Use --capture, --image, or --batch[/yellow]")
        console.print("[dim]Or drop images into ./photos/ and run without arguments[/dim]")


@cli.command()
@click.option("--seed-samples", is_flag=True, help="Load sample retro game data for testing")
@click.option("--seed-csv", type=click.Path(exists=True), help="Load games from a CSV file")
@click.option("--stats", is_flag=True, help="Show knowledge base stats")
@click.option("--lookup", type=str, help="Look up a specific barcode")
@click.option("--search", type=str, help="Semantic search the knowledge base")
def kb(seed_samples, seed_csv, stats, lookup, search):
    """Manage the knowledge base."""
    from knowledge import seed_sample_data, seed_from_csv, get_stats, lookup_by_barcode, search_by_description

    if seed_samples:
        seed_sample_data()

    elif seed_csv:
        seed_from_csv(seed_csv)

    elif stats:
        s = get_stats()
        console.print(f"[cyan]Games in knowledge base:[/cyan] {s['total_games']}")
        console.print(f"[dim]Database path: {s['db_path']}[/dim]")

    elif lookup:
        result = lookup_by_barcode(lookup)
        if result:
            console.print(json.dumps(result, indent=2))

    elif search:
        results = search_by_description(search)
        for r in results:
            console.print(f"  {r['title']} ({r['platform']}) — distance: {r['distance']:.3f}")

    else:
        console.print("[yellow]Specify an action: --seed-samples, --seed-csv, --stats, --lookup, or --search[/yellow]")


if __name__ == "__main__":
    cli()
