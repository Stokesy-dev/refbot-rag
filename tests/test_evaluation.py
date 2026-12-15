import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import faiss
import numpy as np

from src.generator import Answer, UNVERIFIED
from src.retriever import KeywordRanker, retrieve
from test_questions import evaluate, summarize, write_report


def passage(id_, page, text):
    return {
        "id": id_, "text": text, "law": "Law 1", "section": "1. Example",
        "spans": [{"page_number": page, "text": text}],
    }


class EvaluationTests(unittest.TestCase):
    def test_scoring_keeps_partial_evidence_and_errors_separate(self):
        first = passage("first", 40, "evidence on page one")
        second = passage("second", 41, "evidence on page two")
        wrong_page = passage("other", 99, "evidence on page two")
        evidence = [
            {"rule": "Law 1.1", "page": 40, "excerpts": ["evidence on page one"]},
            {"rule": "Law 1.1", "page": 41, "excerpts": ["evidence on page two"]},
        ]
        cases = [
            {"id": str(i), "question": str(i), "expected": "", "evidence": evidence if i < 3 else []}
            for i in range(6)
        ]
        answerer = Mock(side_effect=[
            Answer("answered", "Correct", (first, second)),
            Answer("answered", "Incomplete", (first,)),
            Answer("parse_error", UNVERIFIED),
            Answer("unsupported", UNVERIFIED),
            Answer("parse_error", UNVERIFIED),
            Answer("api_error", "Service error"),
        ])
        with patch("src.answering.configuration_error", return_value=None), \
                patch("src.answering.generate_answer", answerer):
            rows = evaluate(cases, lambda query: [first, second] if query == "0" else [first, wrong_page], live=True)
        pending = summarize(rows)
        self.assertIsNone(pending["answer_correctness"])
        self.assertEqual(pending["retrieval_hit_at_5"], {"correct": 3, "total": 3})
        self.assertEqual(pending["all_evidence_at_5"], {"correct": 1, "total": 3})
        self.assertEqual(pending["citation_accuracy"], {"correct": 1, "total": 3})
        self.assertEqual(pending["refusal_accuracy"], {"correct": 1, "total": 3})
        self.assertEqual(pending["out_of_scope_answers"], 0)
        self.assertEqual(summarize(rows + [dict(rows[-1], status="answered")])["out_of_scope_answers"], 1)
        self.assertEqual(pending["api_error"], 1)
        self.assertEqual(pending["parse_error"], 2)
        rows[0]["answer_correct"], rows[1]["answer_correct"] = True, False
        self.assertEqual(summarize(rows)["answer_correctness"], {"correct": 1, "total": 3})

    def test_incomplete_checkpoint_has_pending_cases_and_no_score(self):
        cases = [{"id": "01"}, {"id": "02"}]
        row = {"id": "01", "status": "api_error"}
        failures = {"01": ["rate limited"]}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            write_report(path, {"mode": "live"}, cases, {"01": row}, failures)
            result = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsNone(result["summary"])
            self.assertEqual(result["pending_ids"], ["02"])
            self.assertEqual(result["results"], [row])
            self.assertEqual(result["api_error_attempts"], failures)

    def test_hybrid_can_recall_keyword_match_without_changing_k(self):
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1, 0], [.9, 0], [0, 1]], dtype="float32"))
        model = Mock()
        model.encode.return_value = [[1, 0]]
        chunks = [passage("dense", 1, "goal kick"),
                  passage("other", 2, "penalty kick"),
                  passage("lexical", 3, "a corner flagpost")]
        self.assertEqual(retrieve("flagpost", index, chunks, model, k=1)[0]["id"], "dense")
        hybrid = retrieve("flagpost", index, chunks, model, k=1, keywords=KeywordRanker(chunks))
        self.assertEqual([hit["id"] for hit in hybrid], ["lexical"])

    def test_reranking_promotes_a_dense_candidate_and_keeps_citation_metadata(self):
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1, 0], [.9, 0], [.8, 0]], dtype="float32"))
        chunks = [passage("first", 40, "first passage"),
                  passage("second", 41, "second passage"),
                  passage("third", 42, "third passage")]
        model = Mock()
        model.encode.return_value = [[1, 0]]
        reranker = Mock()
        reranker.predict.return_value = [0.1, 0.1, 0.9]

        hits = retrieve("question", index, chunks, model, k=2, reranker=reranker)

        self.assertEqual([hit["id"] for hit in hits], ["third", "first"])
        self.assertEqual(hits[0]["spans"], chunks[2]["spans"])
        self.assertAlmostEqual(hits[0]["score"], .8)
        reranker.predict.assert_called_once_with(
            [("question", chunk["text"]) for chunk in chunks], show_progress_bar=False,
        )

    def test_empty_index_skips_reranking(self):
        index = faiss.IndexFlatIP(2)
        model = Mock()
        model.encode.return_value = [[1, 0]]
        reranker = Mock()

        self.assertEqual(retrieve("question", index, [], model, reranker=reranker), [])
        reranker.predict.assert_not_called()
