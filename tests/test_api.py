import importlib
import json
import os
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from groq import GroqError

import api
from src.generator import generate_answer


class RefBotApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = TestClient(api.app)
        _, indexed = api.rulebook_index()
        cls.passage = next(source for source in indexed if source["id"] == "src-88ddb6cae200b40ff297")

    def run_live(self, content=None, *, provider_error=None, reranker=None):
        groq = Mock()
        completion = groq.chat.completions.create
        if provider_error:
            completion.side_effect = provider_error
        else:
            completion.side_effect = [
                Mock(choices=[Mock(message=Mock(content=json.dumps(content)))]),
                Mock(choices=[Mock(message=Mock(content='{"1":true}'))]),
            ]
        with (
            patch.object(api.config, "GROQ_API_KEY", "test-only"),
            patch.object(api.config, "RERANK_ENABLED", reranker is not None),
            patch.object(api, "get_reranker", return_value=reranker) as load_reranker,
            patch.object(api, "embedder"),
            patch.object(api, "retrieve", return_value=[self.passage]) as search,
            patch("src.answering.generate_answer", side_effect=lambda q, hits, **kwargs: generate_answer(q, hits, client=groq)),
        ):
            result = self.http.post("/api/ask", json={"question": "Can trying to play the ball lead to offside?"})
        if reranker is None:
            load_reranker.assert_not_called()
            self.assertEqual(search.call_args.kwargs, {})
        else:
            load_reranker.assert_called_once_with()
            self.assertEqual(search.call_args.kwargs, {"reranker": reranker})
        return result

    def test_live_api_passes_opt_in_reranker_and_validates_citations(self):
        response = self.run_live({"status": "answered", "claims": [{
            "text": "Clearly attempting to play a nearby ball can be an offence if it impacts an opponent.",
            "citations": [{"id": self.passage["id"], "quote": "clearly attempting to play a ball"}],
        }]}, reranker=Mock())

        self.assertEqual(response.status_code, 200)
        self.assertEqual([page["physical_page"] for page in response.json()["sources"][0]["pages"]], [100])

    def test_sample_source_and_cross_page_evidence_without_a_key(self):
        with (
            patch.object(api.config, "GROQ_API_KEY", None),
            patch.object(api, "embedder") as model,
            patch("src.answering.generate_answer") as generator,
        ):
            response = self.http.get("/api/samples")
        self.assertEqual(response.status_code, 200)
        throw_in, offside, unrelated = response.json()
        self.assertEqual({row["mode"] for row in response.json()}, {"sample"})
        self.assertEqual(throw_in["sources"][0]["pages"][0]["physical_page"], 131)
        self.assertEqual([page["physical_page"] for page in offside["sources"][0]["pages"]], [99, 100])
        self.assertEqual(unrelated["status"], "unsupported")
        model.assert_not_called()
        generator.assert_not_called()
        pdf = self.http.get("/api/rulebook.pdf", headers={"Range": "bytes=0-4"})
        self.assertEqual((pdf.status_code, pdf.content), (206, b"%PDF-"))

    def test_live_gives_validated_pages_and_keeps_id_internal(self):
        response = self.run_live({"status": "answered", "claims": [{
            "text": "Clearly attempting to play a nearby ball can be an offence if it impacts an opponent.",
            "citations": [{"id": self.passage["id"], "quote": "clearly attempting to play a ball"}],
        }]})
        self.assertEqual(response.status_code, 200)
        answer = response.json()
        self.assertEqual((answer["mode"], answer["edition"], answer["status"]), ("live", "IFAB 2024/25", "answered"))
        self.assertNotIn(self.passage["id"], response.text)
        pages = answer["sources"][0]["pages"]
        self.assertEqual([p["physical_page"] for p in pages], [100])
        self.assertEqual(pages[0]["pdf_url"], "/api/rulebook.pdf#page=100")

    def test_invalid_citations_and_api_failures_are_service_errors(self):
        for citation in ({ "id": "unknown", "quote": "clearly attempting to play a ball" },
                         { "id": self.passage["id"], "quote": "invented supporting quote" }):
            with self.subTest(citation=citation):
                response = self.run_live({"status": "answered", "claims": [{
                    "text": "Invalid claim.", "citations": [citation],
                }]})
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["status"], "service_error")
                self.assertEqual(response.json()["sources"], [])
        with self.assertLogs("src.generator", level="WARNING") as logs:
            response = self.run_live(provider_error=GroqError("private upstream detail"))
        self.assertIn("Groq completion failed type=GroqError", logs.output[0])
        self.assertNotIn("private upstream detail", logs.output[0])
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "service_error")
        self.assertNotIn("private upstream detail", response.text)

    def test_connection_logs_include_exception_types_without_messages(self):
        error = GroqError("private upstream detail")
        error.__cause__ = ConnectionRefusedError(111, "private transport detail")
        with self.assertLogs("src.generator", level="WARNING") as logs:
            response = self.run_live(provider_error=error)
        self.assertEqual(response.status_code, 503)
        self.assertIn("causes=ConnectionRefusedError(111)", logs.output[0])
        self.assertNotIn("private", logs.output[0])
        self.assertNotIn("private", response.text)

    def test_config_strips_surrounding_key_whitespace(self):
        try:
            with patch.dict(os.environ, {"GROQ_API_KEY": "  test-key\r\n"}):
                self.assertEqual(importlib.reload(api.config).GROQ_API_KEY, "test-key")
        finally:
            importlib.reload(api.config)

    def test_insufficient_evidence_has_a_distinct_status(self):
        response = self.run_live({"status": "unsupported", "claims": []})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "unsupported")
        self.assertEqual(response.json()["sources"], [])

    def test_explicit_other_editions_are_rejected_without_a_model(self):
        with patch.object(api, "embedder") as model:
            for question in ("What are the current handball rules?", "Explain offside in 2025/2026.",
                             "What is the keeper rule this season?"):
                result = self.http.post("/api/ask", json={"question": question}).json()
                self.assertEqual(result["status"], "unsupported")
                self.assertIn("2024/25 only", result["answer"])
        model.assert_not_called()

    @patch.object(api.config, "PROVIDER", "groq")
    def test_no_key_and_bad_input_do_not_start_retrieval(self):
        with patch.object(api.config, "GROQ_API_KEY", None), patch.object(api, "retrieve") as search:
            self.assertEqual(self.http.post("/api/ask", json={"question": "   "}).status_code, 422)
            self.assertEqual(self.http.post("/api/ask", json={"question": "x" * 601}).status_code, 422)
            self.assertEqual(self.http.post("/api/ask", json={"question": "When is a goal scored?"}).status_code, 503)
        search.assert_not_called()
