import json
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import api
from src import config
from src.chunking import count_tokens
from test_questions import evaluate, main, report_identity, summarize


def passage(key, text):
    return dict(id=key, law="2", section="Ball", text=text,
                spans=[dict(page_number=1, text=text)])


@patch.object(config, "GROQ_API_KEY", "test")
@patch.object(config, "PROVIDER", "groq")
class AnsweringTests(unittest.TestCase):
    def test_web_and_live_evaluation_send_the_same_budgeted_evidence(self):
        for history in ([], ["What is the ball?"]):
            with self.subTest(history=history):
                self.check_model_inputs(history)

    def check_model_inputs(self, history):
        hits = [passage("a", "The ball is round."), passage("b", "ball " * 2000),
                passage("c", "The ball is spherical.")]
        case = dict(question=" What shape? ", evidence=[], history=history)
        complete = Mock(return_value='{"status":"unsupported","claims":[]}')
        with (
            patch("api.rulebook_index", return_value=(None, hits)),
            patch.object(config, "RERANK_ENABLED", False),
            patch("api.embedder"),
            patch("api.retrieve", return_value=hits) as web,
            patch("src.generator.completion_session", return_value=nullcontext(complete)),
            patch("src.generator.count_tokens", wraps=count_tokens) as budget,
        ):
            response = TestClient(api.app).post("/api/ask", json=case)
            search = Mock(return_value=hits)
            row, = evaluate([case], search, live=True)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("diagnostics", response.json())
        self.assertEqual(web.call_args.args[0], search.call_args.args[0])
        self.assertEqual(budget.call_count, 2 * len(hits))
        first, second = complete.call_args_list
        self.assertEqual(first, second)
        sent = json.loads(first.args[0][1]["content"])
        self.assertIn("IFAB 2024/25", sent["question"])
        self.assertEqual(row["retrieved_ids"], ["a", "b", "c"])
        self.assertEqual(row["context_ids"], ["a", "c"])
        self.assertEqual([p["id"] for p in sent["passages"]], row["context_ids"])
        self.assertEqual(row["refusal_reason"], "model")

    def test_skips_do_not_consume_first_search_or_distort_warm_latency(self):
        mismatch = dict(question="Goals in 2017/18?", evidence=[])
        allowed = dict(question="What shape?", evidence=[])
        search = Mock(return_value=[])
        rows = evaluate([mismatch, allowed, mismatch, allowed], search, live=True)
        self.assertEqual(search.call_count, 2)
        self.assertIsNone(rows[0]["search_context_ms"])
        self.assertEqual(rows[0]["refusal_reason"], "edition_mismatch")
        self.assertTrue(rows[1]["first_request"])
        self.assertEqual(rows[1]["refusal_reason"], "empty_context")
        summary = summarize(rows)
        self.assertEqual(summary["warm_ms"]["n"], 1)
        self.assertEqual(summary["refusal_accuracy"], {"correct": 4, "total": 4})
        self.assertEqual(summary["retrieval_skipped"], 2)
        rows[0]["evidence"] = [{"rule": "2"}]
        summary = summarize(rows)
        self.assertEqual(summary["retrieval_hit_at_5"]["total"], 0)
        self.assertEqual(summary["citation_accuracy"]["total"], 1)
        evaluate([mismatch], search)
        self.assertEqual(search.call_count, 3)

    def test_legacy_report_can_be_scored_but_cannot_resume(self):
        identity = report_identity(config.SEMANTIC_INDEX_DIR, "dense", True)
        del identity["answering_version"]
        row = dict(evidence=[], status="unsupported", context_complete=None,
                   search_context_ms=1, first_request=True)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(json.dumps({**identity, "results": [row], "pending_ids": []}))
            with patch("sys.argv", ["eval", "--score-report", str(path)]), redirect_stdout(StringIO()) as out:
                main()
            self.assertEqual(json.loads(out.getvalue())["refusal_accuracy"]["correct"], 1)
            with (
                patch("sys.argv", ["eval", "--live", "--resume", "--output", str(path)]),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as exit_code,
            ):
                main()
            self.assertEqual(exit_code.exception.code, 2)
            self.assertIn("answering version", err.getvalue())

    def test_version_only_applies_to_live_reports(self):
        for live in (True, False):
            identity = report_identity(config.SEMANTIC_INDEX_DIR, "dense", live)
            self.assertEqual("answering_version" in identity, live)
