import json
import tempfile
import unittest
from pathlib import Path

from evaluate import egde


class BudgetTest(unittest.TestCase):
    def test_http_failure_marks_token_usage_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / '1'
            folder.mkdir()
            (folder / 'trajectory.json').write_text(json.dumps({
                'trace': [{'step': 1, 'error': "HTTPError('400')"}],
                'status': 'invalid_decision'}), encoding='utf-8')
            (folder / 'step_01_plan.json').write_text(json.dumps({
                'raw_response': {'usage': {'total_tokens': 5}}}), encoding='utf-8')
            self.assertIsNone(egde({'id': 1}, Path(tmp))['tokens'])
            self.assertIsNone(egde({'id': 1}, Path(tmp), token_cap=10)['tokens'])

    def test_tool_and_token_caps_stop_before_unexecuted_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / '1'
            folder.mkdir()
            trace = [
                {'step': 1, 'decision': {'action': {'tool': 'search_in_graph'}},
                 'observation': 'Found [7] Candidate'},
                {'step': 2, 'decision': {'action': {'tool': 'add_to_answer'}},
                 'observation': 'Added [7] Candidate'},
            ]
            (folder / 'trajectory.json').write_text(
                json.dumps({'trace': trace, 'status': 'budget_exhausted'}), encoding='utf-8')
            for step in (1, 2):
                for phase in ('plan', 'model'):
                    (folder / f'step_{step:02d}_{phase}.json').write_text(
                        json.dumps({'raw_response': {'usage': {'total_tokens': 5}}}),
                        encoding='utf-8')
            self.assertEqual(egde({'id': 1}, Path(tmp), tool_cap=1)['tokens'], 10)
            self.assertEqual(egde({'id': 1}, Path(tmp), token_cap=10)['pred'], [])
            self.assertEqual(egde({'id': 1}, Path(tmp), token_cap=20)['pred'], [7])


if __name__ == '__main__':
    unittest.main()
