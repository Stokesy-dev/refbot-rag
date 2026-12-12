import json
import unittest
from unittest.mock import Mock

from groq import GroqError

from src.chunking import chunk_by_structure, chunk_fixed_size
from src.generator import UNVERIFIED, generate_answer, parse_answer


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.pages = [
            {"page_number": 96, "text": "Law\n12"},
            {"page_number": 97, "text": "1. Direct free kick\nThe rule applies if:"},
            {"page_number": 98, "text": "• a named exception occurs."},
        ]
        self.passage = chunk_by_structure(self.pages)[-1]
        self.citation = {"id": self.passage["id"], "quote": "a named exception"}

    def test_cross_page_spans_and_stable_ids(self):
        for chunker in (chunk_by_structure, chunk_fixed_size):
            with self.subTest(chunker=chunker.__name__):
                chunks = chunker(self.pages)
                self.assertEqual(chunks, chunker(self.pages))
                spans = {span["page_number"]: span["text"] for span in chunks[-1]["spans"]}
                self.assertIn("The rule applies if:", spans[97])
                self.assertIn("a named exception", spans[98])
                self.assertNotIn("exception", spans[97])

    def test_long_bullet_list_keeps_heading_and_lead_in(self):
        heading = "Sending-off offences"
        lead = "The following offences require a sending-off:"
        pages = [
            {"page_number": 104, "text": "Law\n12"},
            {"page_number": 112, "text": f"3. Disciplinary action\n{heading}\n{lead}",
             "lines": [{"text": "3. Disciplinary action"}, {"text": heading, "heading": True},
                       {"text": lead}]},
            {"page_number": 113, "text": "\n".join(
                f"• offence number {i} " + "with additional conditions " * 6 for i in range(25)
            )},
        ]
        chunks = [chunk for chunk in chunk_by_structure(pages) if "offence number" in chunk["text"]]
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertIn("3. Disciplinary action", chunk["text"])
            self.assertIn(heading, chunk["text"])
            self.assertIn(lead, chunk["text"])
            self.assertEqual([span["page_number"] for span in chunk["spans"]], [112, 113])

    def test_resolves_only_cited_sources(self):
        client = Mock()
        content = json.dumps({
            "status": "answered", "claims": [
                {"text": "A named exception applies.", "citations": [self.citation]},
            ],
        })
        client.chat.completions.create.side_effect = [
            Mock(choices=[Mock(message=Mock(content=content))]),
            Mock(choices=[Mock(message=Mock(content='{"1":true}'))]),
        ]
        unused = {**self.passage, "id": "unused"}
        answer = generate_answer("When does it apply?", [self.passage, unused], client=client)
        self.assertEqual(answer.status, "answered")
        self.assertEqual(len(answer.sources), 1)
        self.assertEqual(answer.sources[0]["spans"], self.passage["spans"][-1:])
        self.assertEqual(answer.sources[0]["text"], self.passage["spans"][-1]["text"])
        self.assertIn("physical PDF page 98", answer.text)

        sent = client.chat.completions.create.call_args_list[0].kwargs["messages"][1]["content"]
        self.assertIn(self.passage["id"], sent)

    def test_quote_crossing_page_boundary(self):
        answer = self.parse_quotes("applies if: • a named")
        self.assertIn("physical PDF pages 97, 98", answer.text)

    def parse_quotes(self, *quotes):
        claims = [{"text": "Claim", "citations": [dict(self.citation, quote=q)]} for q in quotes]
        return parse_answer(json.dumps({"status": "answered", "claims": claims}), [self.passage])

    def test_distinct_claims_share_a_source_but_have_individual_pages(self):
        answer = self.parse_quotes("a named exception", "The rule applies")
        self.assertEqual(answer.text.splitlines()[::2], [
            "Claim (Source 1, physical PDF page 98)",
            "Claim (Source 1, physical PDF page 97)",
        ])
        self.assertEqual(len(answer.sources), 1)
        self.assertEqual(answer.sources[0]["spans"], self.passage["spans"])

    def test_ambiguous_page_is_rejected(self):
        self.passage["text"] += " a named exception"
        self.passage["spans"].append({"page_number": 99, "text": "a named exception"})
        self.assertEqual(self.parse_quotes("a named exception").status, "parse_error")

    def test_rejects_entire_answer_if_any_citation_is_invalid(self):
        for bad in ([], [{"id": "unknown", "quote": "a named exception"}],
                    [self.citation, {"id": self.passage["id"], "quote": "made up quote"}],
                    [None], [{}]):
            with self.subTest(bad=bad):
                raw = json.dumps({"status": "answered", "claims": [
                    {"text": "Supported claim.", "citations": [self.citation]},
                    {"text": "Invalid claim.", "citations": bad},
                ]})
                answer = parse_answer(raw, [self.passage])
                self.assertEqual((answer.status, answer.text, answer.sources),
                                 ("parse_error", UNVERIFIED, ()))

    def test_malformed_and_api_errors_are_distinct_from_refusal(self):
        self.assertEqual(parse_answer("bad JSON", [self.passage]).status, "parse_error")
        self.assertEqual(parse_answer('{"status":"unsupported","claims":[]}', [self.passage]).status,
                         "unsupported")
        client = Mock()
        client.chat.completions.create.side_effect = GroqError("secret")
        answer = generate_answer("Question?", [self.passage], client=client)
        self.assertEqual(answer.status, "api_error")
        self.assertNotIn("secret", answer.text)
