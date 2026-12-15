import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
from src.generator import Answer


class FollowUpTests(unittest.TestCase):
    http = TestClient(api.app)

    def test_only_questions_inform_new_search(self):
        old, new = [dict(id=key, text=key, law="1", section="A") for key in ("old", "new")]
        with (
            patch.object(api.config, 'GROQ_API_KEY', 'test'),
            patch.object(api.config, 'RERANK_ENABLED', False),
            patch.object(api, 'rulebook_index', return_value=(None, [])),
            patch.object(api, 'embedder'),
            patch.object(api, 'retrieve', side_effect=[[old], [new]]) as search,
            patch("src.answering.generate_answer", return_value=Answer('answered', 'prior guess')) as generate,
        ):
            first = 'Can a goalkeeper pick up a backpass?'
            self.http.post('/api/ask', json={'question': first})
            result = self.http.post('/api/ask', json={'question': 'What about a throw-in?', 'history': [first]})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(search.call_count, 2)
            self.assertIn(first, search.call_args.args[0])
            self.assertIn('throw-in', search.call_args.args[0])
            prompt, evidence = generate.call_args.args
            self.assertNotIn('prior guess', prompt)
            self.assertEqual(evidence, (new,))

    def test_invalid_history_and_other_editions_skip_search(self):
        with patch.object(api, 'retrieve') as search:
            for items in [['Q']*3, [' '], ['x'*601], [{'answer':'guess'}]]:
                result = self.http.post('/api/ask', json={'question':'Why?', 'history':items})
                self.assertEqual(result.status_code, 422)
            result = self.http.post('/api/ask', json={'question':'Why?', 'history':['Under 2023/24?']})
            self.assertEqual(result.json()['status'], 'unsupported')
            search.assert_not_called()
