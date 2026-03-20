import json
import requests
from rich.console import Console

from config import PROVIDER, OLLAMA, BEDROCK
from schemas import GameItemAttributes

console = Console()

SYSTEM_PROMPT = """You are an expert retro video game collector, appraiser, and grader.
You specialize in games and hardware from NES through PS4, including imports and rarities.

When shown a photo of a game, console, or accessory, you will:
1. Describe everything you see — cover art, label, spine text, platform cues (cart shape, disc case style)
2. Read any visible text carefully — title, publisher, serial numbers, ESRB/CERO/PEGI ratings, barcodes
3. Determine the region from visual cues: language on label, rating system logo, box art style
4. Assess format: loose (no box), complete in box (CIB), or sealed
5. Grade condition: label wear, disc scratches, cart yellowing, box damage, sticker residue
6. Note any variants: Player's Choice, Greatest Hits, first-print, special/collector's edition, limited run

Every field in the JSON schema below is REQUIRED. If you cannot determine a value, use "Unknown".

Respond ONLY with valid JSON matching this exact schema (no markdown, no backticks):
{
    "title": "string",
    "platform": "string",
    "item_type": "game | console | peripheral | accessory",
    "region": "NTSC-U | NTSC-J | PAL | Unknown",
    "publisher": "string",
    "format": "loose | complete_in_box | sealed | unknown",
    "has_manual": "yes | no | unknown",
    "has_box": "yes | no | unknown",
    "has_inserts": "yes | no | unknown",
    "label_condition": "string describing label/cover condition",
    "media_condition": "string describing cart/disc condition",
    "box_condition": "string describing box condition or N/A if no box",
    "overall_condition_grade": "mint | near_mint | good | fair | poor",
    "variant_notes": "string — Player's Choice, Greatest Hits, special edition, etc. or empty",
    "visible_markings": ["strings — serial numbers, ratings, barcodes, copyright stamps"],
    "distinguishing_features": ["strings — anything unusual: variant art, misprints, promo copy, rental sticker"],
    "confidence": "low | medium | high",
    "raw_description": "string — your full detailed description before structuring"
}"""


def analyze_item(images_base64: list[str]) -> GameItemAttributes:
    """Send one or more images to the active vision provider.

    Multiple images let the model see front, back, spine, disc, etc.
    in a single request — much better identification than a single shot.
    """
    if PROVIDER == "ollama":
        return _analyze_with_ollama(images_base64)
    elif PROVIDER == "bedrock":
        return _analyze_with_bedrock(images_base64)
    else:
        raise ValueError(f"Unknown provider: {PROVIDER}")


def _analyze_with_ollama(images_base64: list[str]) -> GameItemAttributes:
    """Ollama's /api/chat endpoint accepts images as a list of base64 strings.
    Sending multiple images in one request lets the model cross-reference
    front label, back label, spine, disc surface, etc.
    """
    image_count = len(images_base64)
    user_content = (
        f"I'm showing you {image_count} photo(s) of the same game item "
        f"(front, back, spine, etc.). Analyze ALL images together. "
        f"Respond with JSON only."
    )

    response = requests.post(
        f"{OLLAMA.base_url}/api/chat",
        json={
            "model": OLLAMA.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": user_content,
                    "images": images_base64,
                },
            ],
        },
        timeout=180,
    )
    response.raise_for_status()
    raw_text = response.json()["message"]["content"]
    return _parse_response(raw_text)


def _analyze_with_bedrock(images_base64: list[str]) -> GameItemAttributes:
    """Bedrock's converse API accepts multiple image blocks in a single message.

    When you're ready to switch:
    1. pip install boto3
    2. Configure AWS credentials (aws configure)
    3. Swap PROVIDER to 'bedrock' in config.py
    """
    try:
        import boto3
        import base64 as b64

        client = boto3.client("bedrock-runtime", region_name=BEDROCK.region)

        # Build content blocks: one image block per photo, then the text prompt
        content = []
        for img_b64 in images_base64:
            content.append({
                "image": {
                    "format": "jpeg",
                    "source": {"bytes": b64.b64decode(img_b64)},
                }
            })
        content.append({
            "text": (
                f"I'm showing you {len(images_base64)} photo(s) of the same game item. "
                f"Analyze ALL images together. Respond with JSON only."
            )
        })

        response = client.converse(
            modelId=BEDROCK.model_id,
            messages=[{"role": "user", "content": content}],
            system=[{"text": SYSTEM_PROMPT}],
        )
        raw_text = response["output"]["message"]["content"][0]["text"]
        return _parse_response(raw_text)

    except ImportError:
        raise RuntimeError("boto3 not installed. Run: pip install boto3")


def _parse_response(raw_text: str) -> GameItemAttributes:
    """Parse the model's JSON response into a validated Pydantic model.

    Models sometimes wrap JSON in markdown backticks or add preamble text.
    This strips common wrappers before parsing. If parsing fails, we still
    capture the raw text so the user can see what the model said.
    """
    cleaned = raw_text.strip()

    # Strip markdown code fences if present
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Remove first line (```json) and last line (```)
        lines = [l for l in lines[1:] if not l.strip().startswith("```")]
        cleaned = "\n".join(lines)

    try:
        data = json.loads(cleaned)
        return GameItemAttributes(**data)
    except (json.JSONDecodeError, ValueError) as e:
        console.print(f"[yellow]Warning: Could not parse structured response: {e}[/yellow]")
        console.print(f"[dim]Raw response:\n{raw_text[:500]}[/dim]")
        return GameItemAttributes(
            title="Parse error — see raw_description",
            confidence="low",
            raw_description=raw_text,
        )
