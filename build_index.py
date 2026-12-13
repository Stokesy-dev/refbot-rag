import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfileobj
from urllib.request import urlopen

from src.config import PDF_PATH, FIXED_INDEX_DIR, SEMANTIC_INDEX_DIR
from src.editions import DEFAULT_EDITION, SECOND_EDITION, OFFICIAL_2025_PDF, RULEBOOKS
from src.pdf_loader import load_pdf
from src.chunking import chunk_fixed_size, chunk_by_structure
from src.embeddings import build_index, get_embedding_model


def main():
    parser = argparse.ArgumentParser(description="Build RefBot FAISS indexes.")
    parser.add_argument("--baseline-dir", type=Path, help="Write the original structure index here.")
    parser.add_argument("--edition", choices=RULEBOOKS, default=DEFAULT_EDITION)
    parser.add_argument("--pdf", type=Path, help="Use a local English full PDF for 2025/26.")
    args = parser.parse_args()
    if args.edition == SECOND_EDITION:
        if args.baseline_dir:
            parser.error("--baseline-dir applies to 2024/25")
        with TemporaryDirectory() as directory:
            source = args.pdf or Path(directory) / "ifab-2025-26.pdf"
            if not args.pdf:
                with urlopen(OFFICIAL_2025_PDF, timeout=60) as response, source.open("wb") as output:
                    copyfileobj(response, output)
            pages = load_pdf(source)
            cover = "".join(pages[0]["text"].split())
            if len(pages) != 230 or "LawsoftheGame25/26" not in cover:
                raise ValueError("Expected the English IFAB 2025/26 single-page PDF")
            # Laws and VAR only. The later change summary repeats superseded rules.
            chunks = chunk_by_structure(pages[39:155], edition=SECOND_EDITION)
            for chunk in chunks:
                chunk["edition"] = SECOND_EDITION
            build_index(chunks, RULEBOOKS[SECOND_EDITION][0], get_embedding_model())
        return
    if args.pdf:
        parser.error("--pdf applies to 2025/26")

    pages = load_pdf(PDF_PATH, baseline=bool(args.baseline_dir))
    model = get_embedding_model()
    if args.baseline_dir:
        build_index(chunk_by_structure(pages, baseline=True), args.baseline_dir, model)
    else:
        build_index(chunk_fixed_size(pages), FIXED_INDEX_DIR, model)
        build_index(chunk_by_structure(pages), SEMANTIC_INDEX_DIR, model)


if __name__ == "__main__":
    main()
