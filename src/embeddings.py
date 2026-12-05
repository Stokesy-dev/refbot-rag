import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
from typing import TYPE_CHECKING

from src.config import EMBEDDING_MODEL


if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def get_embedding_model() -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def build_index(chunks: list[dict], index_dir: Path, model):
    chunks = list({chunk["id"]: chunk for chunk in chunks}.values())
    if not chunks:
        raise ValueError("No passages found to index")
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    print(f"Encoding {len(chunks)} chunks...")
    vectors = model.encode([chunk["text"] for chunk in chunks],
                           show_progress_bar=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    # Publish complete files. The checksum makes a partially published pair fail closed.
    with TemporaryDirectory(dir=index_dir) as stage:
        index_file = Path(stage) / "index.faiss"
        metadata_file = Path(stage) / "chunks_metadata.json"
        faiss.write_index(index, str(index_file))
        metadata_file.write_text(json.dumps({
            "version": 2,
            "index_sha256": hashlib.sha256(index_file.read_bytes()).hexdigest(),
            "chunks": chunks,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        index_file.replace(index_dir / index_file.name)
        metadata_file.replace(index_dir / metadata_file.name)
    print(f"Index saved to {index_dir}")


def load_index(index_dir: Path):
    index_dir = Path(index_dir)
    metadata = json.loads((index_dir / "chunks_metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("version") != 2:
        raise ValueError("Index uses outdated citation metadata. Run python build_index.py.")
    data = (index_dir / "index.faiss").read_bytes()
    if hashlib.sha256(data).hexdigest() != metadata.get("index_sha256"):
        raise ValueError("FAISS index and metadata do not match. Run python build_index.py.")
    index = faiss.deserialize_index(np.frombuffer(data, dtype="uint8"))
    chunks = metadata["chunks"]
    if index.ntotal != len(chunks):
        raise ValueError("FAISS row count and citation metadata do not match. Run python build_index.py.")
    return index, chunks
