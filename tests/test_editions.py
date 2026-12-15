import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
from src.answering import other_edition
from src.comparisons import COMPARISONS
from src.editions import OFFICIAL_2025_PDF
from src.generator import Answer


class EditionTests(unittest.TestCase):
    def test_selected_edition_controls_search_prompt_and_pdf(self):
        source = {"id": "p", "text": "Example quotation", "law": "Law 12", "section": "Corner kick",
                  "spans": [{"page_number": 113, "text": "Example quotation"}]}
        with (
            patch.object(api, "rulebook_index", return_value=("2025-index", [source])) as load,
            patch("src.answering.configuration_error", return_value=None),
            patch.object(api.config, "RERANK_ENABLED", False),
            patch.object(api, "embedder"),
            patch.object(api, "retrieve", return_value=[source]) as search,
            patch("src.answering.generate_answer", return_value=Answer("answered", "Corner kick", (source,))) as answer,
        ):
            result = TestClient(api.app).post("/api/ask", json={"question": "What is the time limit?", "edition": "2025/26"}).json()
        load.assert_called_once_with("2025/26")
        self.assertEqual(search.call_args.args[1], "2025-index")
        self.assertIn("IFAB 2025/26", answer.call_args.args[0])
        self.assertEqual(result["sources"][0]["pages"][0]["pdf_url"], OFFICIAL_2025_PDF + "#page=113")

    def test_unavailable_and_ambiguous_seasons_do_not_search(self):
        payloads = [
            {"question": "What's the current goalkeeper time limit?"},
            {"question": "What are the latest rules?", "edition": "2025/26"},
            {"question": "Compare 2024/25 and 2025/26.", "edition": "2025/26"},
            {"question": "What happened in 2018/2019?", "edition": "2025/26"},
            {"question": "What happened in 24/25?", "edition": "2025/26"},
            {"question": "Why?", "edition": "2025/26", "history": ["What about 2024/25?"]},
            {"question": "What is the time limit?", "edition": "2026/27"},
        ]
        with patch.object(api, "retrieve") as search:
            for payload in payloads:
                result = TestClient(api.app).post("/api/ask", json=payload).json()
                self.assertEqual(result["status"], "unsupported")
                self.assertEqual(result["sources"], [])
            search.assert_not_called()

    def test_curated_rulings_use_only_their_own_edition_index(self):
        def index(edition):
            column = int(edition == "2025/26")
            cases = [entries[column] for _, _, entries in COMPARISONS]
            return None, [
                {"law": "Example law", "section": "", "spans": [{"page_number": page, "text": quote}]}
                for _, page, quote in cases
            ]

        with patch.object(api, "rulebook_index", side_effect=index), patch("src.answering.generate_answer") as model:
            cards = TestClient(api.app).get("/api/comparisons").json()
            model.assert_not_called()
        sides = cards[0]["rulings"]
        self.assertEqual([r["edition"] for r in sides], ["IFAB 2024/25", "IFAB 2025/26"])
        self.assertEqual([r["sources"][0]["pages"][0]["physical_page"] for r in sides], [108, 113])

    def test_distance_range_is_not_an_edition(self):
        self.assertFalse(other_edition("Can the pitch be 40–50 metres wide?", "2025/26"))

    def test_explicit_mismatched_passage_is_rejected(self):
        api.rulebook_index.cache_clear()
        with patch.object(api, "load_index", return_value=(None, [{"edition": "2025/26"}])):
            with self.assertRaisesRegex(ValueError, "does not match"):
                api.rulebook_index("2024/25")
