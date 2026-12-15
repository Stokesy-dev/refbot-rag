import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
from src.generator import Answer


class StreamTests(unittest.TestCase):
    def test_stream_has_progress_before_the_final_cited_answer(self):
        with (
            patch("src.answering.configuration_error", return_value=None),
            patch.object(api.config, "RERANK_ENABLED", False),
            patch.object(api, "embedder"),
            patch.object(api, "retrieve", return_value=[]),
            patch("src.answering.generate_answer", return_value=Answer("answered", "Final ruling")),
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
            patch("src.answering.configuration_error", return_value=None),
            patch.object(api.config, "RERANK_ENABLED", False),
            patch.object(api, "embedder"),
            patch.object(api, "retrieve", return_value=[]),
            patch("src.answering.generate_answer", return_value=Answer("parse_error", "unverified draft")),
        ):
            response = TestClient(api.app).post("/api/ask/stream", json={"question": "How long is half-time?"})
            self.assertNotIn("unverified draft", response.text)
            final = json.loads(response.text.splitlines()[-1])["result"]
            self.assertEqual(final["status"], "service_error")
            self.assertEqual(final["sources"], [])

    def test_disconnected_request_skips_review_after_generation(self):
        import threading
        from contextlib import nullcontext

        import anyio

        for version, provider_fails in (("2.3", False), ("2.4", False), ("2.4", True)):
            with self.subTest(asgi_version=version, provider_fails=provider_fails):
                calls = []
                received_disconnect = threading.Event()
                quote = "The interval lasts 15 minutes"
                passage = {"id": "p", "law": "Law 7", "section": "Interval", "text": quote,
                           "spans": [{"page_number": 83, "text": quote}]}

                async def request():
                    started = anyio.Event()
                    sent = []

                    def complete(messages):
                        calls.append(messages)
                        if len(calls) == 1:
                            anyio.from_thread.run_sync(started.set)
                            received_disconnect.wait(timeout=1)
                            anyio.from_thread.run_sync(lambda: None)
                            if provider_fails:
                                raise RuntimeError("Generation failed after disconnect")
                            return json.dumps({"status": "answered", "claims": [
                                {"text": quote, "citations": [{"id": "p", "quote": quote}]}
                            ]})
                        return '{"1":true}'

                    async def receive():
                        await started.wait()
                        received_disconnect.set()
                        return {"type": "http.disconnect"}

                    async def send(message):
                        sent.append(message)

                    with (
                        patch("src.answering.configuration_error", return_value=None),
                        patch.object(api.config, "RERANK_ENABLED", False),
                        patch.object(api, "embedder"),
                        patch.object(api, "retrieve", return_value=[passage]),
                        patch("src.generator.completion_session", return_value=nullcontext(complete)),
                    ):
                        response = api.ask_stream(api.Question(question="How long is the interval?"))
                        await response({"type": "http", "asgi": {"spec_version": version}}, receive, send)
                    self.assertTrue(received_disconnect.is_set())
                    self.assertEqual(len(calls), 1)
                    self.assertFalse(any(b'"result"' in event.get("body", b"") for event in sent))

                anyio.run(request)

    def test_task_cancellation_marks_worker_as_stopped(self):
        import asyncio

        import anyio

        async def request():
            response = api.ask_stream(api.Question(question="How long is half-time?"))
            streaming = anyio.Event()

            async def send(_message):
                streaming.set()
                await anyio.sleep_forever()

            task = asyncio.create_task(response(
                {"type": "http", "asgi": {"spec_version": "2.4"}}, anyio.sleep_forever, send
            ))
            await streaming.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(response.stopped.is_set())

        anyio.run(request)
