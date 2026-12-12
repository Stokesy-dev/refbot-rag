from functools import lru_cache

import numpy as np

from src.config import RERANK_CANDIDATES, RERANK_MODEL, RERANK_REVISION, TOP_K


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL, revision=RERANK_REVISION, max_length=512, device="cpu")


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


class BM25Ranker:
    """BM25 with positive IDF and binary query terms over the indexed chunks."""

    def __init__(self, metadata):
        from sklearn.feature_extraction.text import CountVectorizer

        self.vectorizer = CountVectorizer(stop_words="english", dtype=np.float64)
        counts = self.vectorizer.fit_transform(chunk["text"] for chunk in metadata)
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        df = counts.getnnz(axis=0)
        idf = np.log1p((len(metadata) - df + 0.5) / (df + 0.5))
        k1, b = 1.2, 0.75
        penalty = k1 * (1 - b + b * lengths / lengths.mean())
        rows = np.repeat(np.arange(len(metadata)), np.diff(counts.indptr))
        tf = counts.data
        counts.data = idf[counts.indices] * tf * (k1 + 1) / (tf + penalty[rows])
        self.weights = counts.tocsc()

    def rank(self, query, limit):
        terms = self.vectorizer.transform([query]).indices
        if not len(terms):
            return []
        scores = np.asarray(self.weights[:, terms].sum(axis=1)).ravel()
        return [int(i) for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]


def retrieve(query: str, index, metadata: list, model, k: int = TOP_K, *, keywords=None, reranker=None) -> list[dict]:
    """Rank by dense similarity, lexical fusion, or cross-encoder relevance."""
    if k <= 0:
        return []
    if keywords is not None and reranker is not None:
        raise ValueError("Enable one alternative ranking at a time.")
    candidate_count = k
    if keywords is not None:
        candidate_count = max(k, 20)
    elif reranker is not None:
        candidate_count = max(k, RERANK_CANDIDATES)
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
    elif reranker is not None and ranked:
        pairs = [(query, metadata[idx]["text"]) for idx in ranked]
        relevance = np.asarray(reranker.predict(pairs, show_progress_bar=False))
        if relevance.shape != (len(ranked),) or not np.isfinite(relevance).all():
            raise ValueError("Expected one finite reranking score per passage.")
        order = np.argsort(-relevance, kind="stable")
        ranked = [ranked[position] for position in order]

    return [
        {**metadata[idx], "score": dense[idx] if idx in dense else float(index.reconstruct(idx) @ vector[0])}
        for idx in ranked[:k]
    ]
