"""Supported rulebooks and their citation destinations."""

from src.config import INDEX_DIR, SEMANTIC_INDEX_DIR

DEFAULT_EDITION = "2024/25"
SECOND_EDITION = "2025/26"
OFFICIAL_2025_PDF = "https://downloads.theifab.com/downloads/laws-of-the-game-2025-26-single-pages"
RULEBOOKS = {
    DEFAULT_EDITION: (SEMANTIC_INDEX_DIR, "/api/rulebook.pdf"),
    SECOND_EDITION: (INDEX_DIR / "2025-26", OFFICIAL_2025_PDF),
}
