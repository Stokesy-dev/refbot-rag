import argparse
from pathlib import Path

from src.config import PDF_PATH, FIXED_INDEX_DIR, SEMANTIC_INDEX_DIR
from src.pdf_loader import load_pdf
from src.chunking import chunk_fixed_size, chunk_by_structure
from src.embeddings import build_index, get_embedding_model


def main():
    parser = argparse.ArgumentParser(description="Build RefBot FAISS indexes.")
    parser.add_argument("--baseline-dir", type=Path, help="Write the original structure index here.")
    args = parser.parse_args()

    pages = load_pdf(PDF_PATH, baseline=bool(args.baseline_dir))
    model = get_embedding_model()
    if args.baseline_dir:
        build_index(chunk_by_structure(pages, baseline=True), args.baseline_dir, model)
    else:
        build_index(chunk_fixed_size(pages), FIXED_INDEX_DIR, model)
        build_index(chunk_by_structure(pages), SEMANTIC_INDEX_DIR, model)


if __name__ == "__main__":
    main()
