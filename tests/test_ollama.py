import json
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

import api
from src import config
from src.generator import generate_answer
from test_questions import report_identity


QUOTE = "The half-time interval lasts 15 minutes."
PASSAGE = dict(id="p", law="Law 7", section="Half-time", text=QUOTE,
               spans=[dict(page_number=83, text=QUOTE)])
DRAFT = {"status": "answered", "claims": [
    {"text": QUOTE, "citations": [{"id": "p", "quote": QUOTE}]}
]}


def reply(payload):
    return httpx.Response(200, json={"done": True, "message": {"content": json.dumps(payload)}})


class OllamaTests(unittest.TestCase):
    def apply_patch(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def setUp(self):
        self.apply_patch(patch.multiple(config, PROVIDER="ollama", OLLAMA_MODEL="llama3.1:8b",
                                         GROQ_API_KEY=None))
        self.groq = self.apply_patch(patch("src.inference.Groq", side_effect=AssertionError))

    def run_model(self, *outcomes):
        calls = []

        def respond(request):
            self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/chat")
            self.assertNotIn("authorization", request.headers)
            calls.append(json.loads(request.content))
            response = outcomes[len(calls)-1]
            if isinstance(response, Exception):
                raise response
            return response

        transport = httpx.Client(transport=httpx.MockTransport(respond))
        with patch("src.inference.httpx.Client", return_value=transport):
            answer = generate_answer("How long?", [PASSAGE])
        self.groq.assert_not_called()
        return answer, calls

    def test_generation_and_review_use_local_json(self):
        answer, calls = self.run_model(reply(DRAFT), reply({"1": True}))
        self.assertEqual(answer.status, "answered")
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertEqual(call["model"], "llama3.1:8b")
            self.assertEqual(call["format"], "json")
            self.assertFalse(call["stream"])
        self.assertIn(QUOTE, calls[1]["messages"][1]["content"])

    def test_review_can_reject_or_fail_without_returning_draft(self):
        for review, status in [(reply({"1": False}), "unsupported"),
                               (httpx.ReadTimeout("private"), "api_error")]:
            answer, _ = self.run_model(reply(DRAFT), review)
            self.assertEqual(answer.status, status)
            self.assertEqual(answer.sources, ())
            self.assertNotIn(QUOTE, answer.text)

    def test_ollama_failures_are_sanitized_even_with_groq_configured(self):
        with patch.object(config, "GROQ_API_KEY", "cloud-secret"):
            for response, hint in [
                (httpx.ConnectError("private"), "Start Ollama"),
                (httpx.Response(404, text="private"), "ollama list"),
                (httpx.Response(500, text="private"), "Invalid response"),
                (httpx.Response(200, json={"done": False}), "did not finish"),
                (httpx.Response(200, json={"done": True, "message": {}}), "Invalid response"),
            ]:
                answer, _ = self.run_model(response)
                self.assertEqual(answer.status, "api_error")
                self.assertIn(hint, answer.text)
                self.assertNotIn("private", answer.text)

    def test_misconfiguration_never_starts_retrieval(self):
        with patch.object(api, "embedder") as model:
            for setting, value in [("PROVIDER", "typo"), ("OLLAMA_MODEL", "example:cloud")]:
                with patch.object(config, setting, value):
                    response = TestClient(api.app).post("/api/ask", json={"question": "Why?"})
                    self.assertEqual(response.status_code, 503)
            model.assert_not_called()

    def test_report_records_local_provider_and_model(self):
        report = report_identity(config.SEMANTIC_INDEX_DIR, "dense", True)
        self.assertEqual((report["provider"], report["model"]), ("ollama", "llama3.1:8b"))
