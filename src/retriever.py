import numpy as np

from src.config import TOP_K


class KeywordRanker:
    """Fit a lightweight lexical scorer over the same passages FAISS indexes."""

    def __init__(self, metadata):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.passages = self.vectorizer.fit_transform(chunk["text"] for chunk in metadata)

    def rank(self, query, limit):
        vector = self.vectorizer.transform([query])
        scores = (self.passages @ vector.T).toarray().ravel()
        return [int(idx) for idx in np.argsort(-scores, kind="stable")[:limit] if scores[idx] > 0]


def retrieve(query: str, index, metadata: list, model, k: int = TOP_K, *, keywords=None) -> list[dict]:
    """Retrieve with cosine similarity, optionally fusing a TF-IDF ranking."""
    if k <= 0:
        return []
    candidate_count = max(k, 20) if keywords is not None else k
    vector = np.asarray(model.encode([query], normalize_embeddings=True), dtype="float32")
    scores, indices = index.search(vector, candidate_count)
    dense = {int(idx): float(score) for score, idx in zip(scores[0], indices[0]) if idx >= 0}

    ranked = list(dense)
    if keywords is not None:
        fused = {}
        for ranking in (ranked, keywords.rank(query, candidate_count)):
            for rank, idx in enumerate(ranking, 1):
                fused[idx] = fused.get(idx, 0) + 1 / (20 + rank)
        ranked = sorted(fused, key=fused.get, reverse=True)

    return [
        {**metadata[idx], "score": dense[idx] if idx in dense else float(index.reconstruct(idx) @ vector[0])}
        for idx in ranked[:k]
    ]
