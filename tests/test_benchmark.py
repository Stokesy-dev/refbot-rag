import json
import unittest
from unittest.mock import Mock, patch

import faiss
import numpy as np

from src.config import SEMANTIC_INDEX_DIR
from src.embeddings import load_index
from src.retriever import BM25Ranker, retrieve
from test_questions import QUESTIONS_PATH, check_fixture, evaluate, summarize


class BenchmarkTests(unittest.TestCase):
    def test_bm25_length_normalization_ties_and_unknown_terms(self):
        ranker = BM25Ranker([{"text": text} for text in (
            "corner flag flag flag", "corner", "corner", "penalty spot"
        )])
        self.assertEqual(ranker.rank("corner", 4), [1, 2, 0])
        self.assertEqual(ranker.rank("corner corner", 1), [1])
        self.assertEqual(ranker.rank("unmatched", 3), [])

    def test_holdout_disjoint_and_evidence_indexed(self):
        dev = json.loads(QUESTIONS_PATH.read_text())
        cases = json.loads(QUESTIONS_PATH.with_name("holdout.json").read_text())
        for key in ("question", "id"):
            self.assertTrue({x[key] for x in dev}.isdisjoint(x[key] for x in cases))
        check_fixture(cases, load_index(SEMANTIC_INDEX_DIR)[1], holdout=True)

    def test_diagnostic_evidence_and_split(self):
        cases = json.loads(QUESTIONS_PATH.with_name("diagnostic.json").read_text())
        for path in [QUESTIONS_PATH, QUESTIONS_PATH.with_name("holdout.json")]:
            other = json.loads(path.read_text())
            for key in ("id", "question"):
                self.assertTrue({x[key] for x in other}.isdisjoint(x[key] for x in cases))
        check_fixture(cases, load_index(SEMANTIC_INDEX_DIR)[1], diagnostic=True)

    def test_fused_candidates_are_bounded_before_reranking(self):
        index = faiss.IndexFlatIP(1)
        index.add(np.arange(21, 0, -1, dtype="float32").reshape(-1, 1))
        docs = [{"text": str(i)} for i in range(21)]
        model, lexical, reranker = Mock(), Mock(), Mock()
        model.encode.return_value = [[1]]
        lexical.rank.return_value = [20]
        reranker.predict.return_value = [0, 1]
        with patch("src.retriever.RERANK_CANDIDATES", 2):
            hits = retrieve("test", index, docs, model, k=1, keywords=lexical, reranker=reranker)
        lexical.rank.assert_called_once_with("test", 20)
        pairs = reranker.predict.call_args.args[0]
        self.assertEqual(len(pairs), 2)
        self.assertEqual(hits[0]["text"], "20")

    def test_dropped_context_and_first_request_are_scored_separately(self):
        case = {"question": "Q", "evidence": [{"page": 1, "rule": "R", "excerpts": ["quote"]}]}
        hit = {"id": "x", "spans": [{"page_number": 1, "text": "quote"}]}
        with patch("test_questions.select_context", return_value=[]):
            rows = evaluate([case, case], lambda q: [hit])
        rows[0].update(search_context_ms=500)
        rows[1].update(search_context_ms=10)
        result = summarize(rows)
        self.assertEqual(result["all_evidence_at_5"]["correct"], 2)
        self.assertEqual(result["context_complete"]["correct"], 0)
        self.assertEqual(result["warm_ms"], {"n": 1, "p50": 10, "p95": 10})
