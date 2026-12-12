import json
import unittest
from unittest.mock import Mock

from groq import GroqError

from src.generator import generate_answer


def completion(data):
    return Mock(choices=[Mock(message=Mock(content=json.dumps(data)))])


class SupportTests(unittest.TestCase):
    def run_review(self, texts, review):
        quote = "the authorised manufacturer’s logo"
        passage = dict(id="logo", law="Law 2", section="Ball", text=quote,
                       spans=[dict(page_number=47, text=quote)])
        claims = [dict(text=t, citations=[dict(id="logo", quote=quote)]) for t in texts]
        client = Mock()
        client.chat.completions.create.side_effect = [
            completion(dict(status="answered", claims=claims)), review
        ]
        answer = generate_answer("Who supplied the match ball?", [passage], client=client)
        self.assertEqual(answer.sources, ())
        return answer, client.chat.completions.create

    def test_unsupported_date_stops_before_second_call(self):
        answer, calls = self.run_review(["Adidas supplied the 2014 World Cup ball."], None)
        self.assertEqual(answer.status, "unsupported")
        self.assertEqual(calls.call_count, 1)

    def test_one_rejected_claim_withholds_the_whole_answer(self):
        answer, calls = self.run_review(["The logo is authorised.", "Adidas supplied the ball."],
                                        completion({"1": True, "2": False}))
        self.assertEqual(answer.status, "unsupported")
        self.assertNotIn("Adidas", answer.text)
        payload = json.loads(calls.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["2"]["quotes"], ["the authorised manufacturer’s logo"])

    def test_bad_reviews_are_service_failures(self):
        for result in [completion({}), completion({"1": 1}), completion({"2": True}), GroqError("offline")]:
            with self.subTest(result=result):
                answer, _ = self.run_review(["The logo is authorised."], result)
                self.assertEqual(answer.status, "api_error")
