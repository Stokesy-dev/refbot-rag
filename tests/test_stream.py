import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
from src.generator import Answer


class StreamTests(unittest.TestCase):
    def test_stream_has_progress_before_the_final_cited_answer(self):
        with (
            patch.object(api, "configuration_error", return_value=None),
            patch.object(api.config, "RERANK_ENABLED", False),
            patch.object(api, "embedder"),
            patch.object(api, "retrieve", return_value=[]),
            patch.object(api, "generate_answer", return_value=Answer("answered", "Final ruling")),
        ):
            client = TestClient(api.app)
            payload = {"question": "How long is half-time?"}
            response = client.post("/api/ask/stream", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertIn("application/x-ndjson", response.headers["content-type"])
            events = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual([e["type"] for e in events], ["progress", "progress", "result"])
            self.assertEqual(events[-1]["result"], client.post("/api/ask", json=payload).json())

    def test_edition_mismatch_finishes_without_retrieval(self):
        with patch.object(api, "retrieve") as search:
            response = TestClient(api.app).post("/api/ask/stream", json={"question": "What are the current rules?"})
            events = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["result"]["status"], "unsupported")
            search.assert_not_called()

    def test_invalid_citation_never_reaches_the_stream(self):
        with (
            patch.object(api, "configuration_error", return_value=None),
            patch.object(api.config, "RERANK_ENABLED", False),
            patch.object(api, "embedder"),
            patch.object(api, "retrieve", return_value=[]),
            patch.object(api, "generate_answer", return_value=Answer("parse_error", "unverified draft")),
        ):
            response = TestClient(api.app).post("/api/ask/stream", json={"question": "How long is half-time?"})
            self.assertNotIn("unverified draft", response.text)
            final = json.loads(response.text.splitlines()[-1])["result"]
            self.assertEqual(final["status"], "service_error")
            self.assertEqual(final["sources"], [])
