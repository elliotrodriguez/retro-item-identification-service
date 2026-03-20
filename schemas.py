from pydantic import BaseModel, Field


class GameItemAttributes(BaseModel):
    """Structured attributes extracted from a vision model's analysis of a retro game item."""

    # --- Identification ---
    title: str = Field(default="Unknown", description="Game title or console/hardware name")
    platform: str = Field(default="Unknown", description="Platform (NES, SNES, Genesis, PS1, PS2, PS3, PS4, N64, GameCube, Wii, Game Boy, DS, etc.)")
    item_type: str = Field(default="game", description="game, console, peripheral, or accessory")
    region: str = Field(default="Unknown", description="NTSC-U, NTSC-J, PAL, or Unknown — based on label language, rating logos, box art style")
    publisher: str = Field(default="Unknown", description="Publisher name if visible on label or box")

    # --- Format and completeness ---
    format: str = Field(default="Unknown", description="loose, complete_in_box, sealed, or unknown")
    has_manual: str = Field(default="Unknown", description="yes, no, or unknown — is a manual visible?")
    has_box: str = Field(default="Unknown", description="yes, no, or unknown — is original box present?")
    has_inserts: str = Field(default="Unknown", description="yes, no, or unknown — maps, posters, registration cards visible?")

    # --- Condition ---
    label_condition: str = Field(default="Unknown", description="Label/cover art condition: tears, fading, sticker residue, peeling, water damage")
    media_condition: str = Field(default="Unknown", description="Cart or disc condition: scratches, yellowing, cracks, marker writing, pin corrosion")
    box_condition: str = Field(default="Unknown", description="Box condition if present: crushed corners, sun fading, shelf wear, price stickers, seam splits")
    overall_condition_grade: str = Field(default="Unknown", description="Rough grade: mint, near_mint, good, fair, poor")

    # --- Distinguishing details ---
    variant_notes: str = Field(default="", description="Player's Choice, Greatest Hits, first-print, special edition, limited run, etc.")
    visible_markings: list[str] = Field(default_factory=list, description="Any visible text: serial numbers, ratings (ESRB/CERO/PEGI), barcodes, copyright stamps")
    distinguishing_features: list[str] = Field(default_factory=list, description="Anything unusual — variant label art, misprint, promo copy, rental sticker, import-only title")

    # --- Model metadata ---
    confidence: str = Field(default="low", description="low, medium, or high")
    raw_description: str = Field(default="", description="The model's full free-text description before structuring")


class IdentificationResult(BaseModel):
    """Final output combining vision analysis with search/valuation results."""

    attributes: GameItemAttributes
    search_results: list[dict] = Field(default_factory=list)
    best_match: str = Field(default="Unknown")
    estimated_value: str = Field(default="Unknown")
    match_confidence: str = Field(default="low")
