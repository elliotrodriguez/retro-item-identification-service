from pathlib import Path

import cv2
from rich.console import Console

console = Console()

# pyzbar is an optional dependency — barcode scanning is a bonus,
# not a requirement. If it's not installed, we skip gracefully.
try:
    from pyzbar.pyzbar import decode as decode_barcodes
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False


def scan_for_barcodes(image_paths: list[Path]) -> str | None:
    """Scans a list of images for UPC/EAN barcodes. Returns the first one found.

    This is a dedicated barcode tool — fast and deterministic, unlike
    asking a vision model to read a barcode (which is slow and unreliable).
    pyzbar uses the zbar C library under the hood for barcode detection.
    """
    if not PYZBAR_AVAILABLE:
        console.print("[dim]pyzbar not installed — skipping barcode scan[/dim]")
        console.print("[dim]Install with: pip install pyzbar[/dim]")
        return None

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        results = decode_barcodes(image)
        for result in results:
            barcode_type = result.type  # EAN13, UPC_A, etc.
            barcode_data = result.data.decode("utf-8")
            console.print(f"[green]Barcode found ({barcode_type}): {barcode_data}[/green]")
            return barcode_data

    console.print("[dim]No barcode detected in any image[/dim]")
    return None
