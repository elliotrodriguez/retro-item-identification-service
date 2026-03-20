import base64
from datetime import datetime
from pathlib import Path

import cv2
from rich.console import Console

console = Console()


def capture_from_webcam(save_dir: str = "./photos") -> list[Path]:
    """Opens a webcam feed for multi-shot capture of a single item.

    Press SPACE to capture each angle (front, back, spine, etc.).
    Press ESC when done with the item. Returns all captured paths.
    """
    Path(save_dir).mkdir(exist_ok=True)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        console.print("[red]Could not open webcam. Is one connected?[/red]")
        return []

    console.print("[cyan]Webcam active — SPACE to capture each angle, ESC when done[/cyan]")

    captured_paths = []
    shot_number = 0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Show shot count in the window title so you know where you are
        label = f"Shot {shot_number + 1} — SPACE=capture, ESC=done ({len(captured_paths)} captured)"
        cv2.imshow(label, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC — done with this item
            break
        elif key == 32:  # SPACE — capture this angle
            shot_number += 1
            filename = f"game_{timestamp}_shot{shot_number}.jpg"
            path = Path(save_dir) / filename
            cv2.imwrite(str(path), frame)
            captured_paths.append(path)
            console.print(f"[green]  Shot {shot_number} captured → {path}[/green]")

    cap.release()
    cv2.destroyAllWindows()

    if captured_paths:
        console.print(f"[cyan]Captured {len(captured_paths)} images for this item[/cyan]")
    return captured_paths


def load_image_as_base64(image_path: str | Path) -> str:
    """Reads an image file and returns its base64-encoded string.

    Vision model APIs (both Ollama and Bedrock) expect images as base64.
    This is the universal format — regardless of which provider we use,
    the image goes over the wire the same way.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def load_multiple_as_base64(image_paths: list[Path]) -> list[str]:
    """Encodes multiple images to base64 for multi-image vision requests."""
    return [load_image_as_base64(p) for p in image_paths]


def get_images_from_folder(folder: str | Path) -> list[Path]:
    """Returns all image files from a directory."""
    folder = Path(folder)
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in extensions)


def group_images_by_item(folder: str | Path) -> list[list[Path]]:
    """Groups images that belong to the same item based on filename prefix.

    Images from capture_from_webcam share a timestamp prefix:
      game_20260320_100024_shot1.jpg
      game_20260320_100024_shot2.jpg

    Images that don't follow this pattern are treated as one-per-item.
    """
    all_images = get_images_from_folder(folder)
    groups: dict[str, list[Path]] = {}

    for img in all_images:
        # Extract the timestamp portion as the group key
        # Expected format: game_YYYYMMDD_HHMMSS_shotN.jpg
        parts = img.stem.split("_shot")
        group_key = parts[0] if len(parts) == 2 else img.stem
        groups.setdefault(group_key, []).append(img)

    return list(groups.values())
