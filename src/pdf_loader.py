import re
from pathlib import Path

import pdfplumber


_FOOTER = re.compile(r"(?:\d+\s+)?Laws of the Game (?:2024/25|2025/26)\s*\|.*")


def extract_lines(page, number):
    """Use PDF reading order so offset headings aren't interleaved with body text."""
    lines = []
    previous_top = None
    bullet = None
    for line in page.extract_text_lines(use_text_flow=True, y_tolerance=0.5):
        text = line["text"].strip()
        if _FOOTER.fullmatch(text) or text == str(number):
            continue
        if not text:
            continue
        top = line["top"]
        paragraph = previous_top is not None and abs(top - previous_top) > 16
        previous_top = top
        if text == "•":
            bullet = line["x0"]
            continue
        indent = line["x0"] if text.startswith("•") else None
        if bullet is not None and indent is None:
            text = "• " + text
            indent = bullet
        bullet = next((char["x0"] for char in reversed(line["chars"]) if char["text"] == "•"),
                      None) if text.endswith(" •") else None
        if bullet is not None:
            text = text[:-2].rstrip()
        fonts = {char["fontname"] for char in line["chars"] if char["text"].strip()}
        heading = bool(fonts) and all(font.endswith(("Bold", "Black")) for font in fonts)
        lines.append({"text": text, "heading": heading, "paragraph": paragraph, "indent": indent})
    return lines


def load_pdf(pdf_path: str | Path, *, baseline=False) -> list[dict]:
    """Extract each page with its one-based position in the PDF file."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            if baseline:
                pages.append({"page_number": number, "text": page.extract_text() or ""})
            else:
                lines = extract_lines(page, number)
                pages.append({
                    "page_number": number,
                    "text": "\n".join(line["text"] for line in lines),
                    "lines": lines,
                })
            page.close()
    return pages
