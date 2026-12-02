import copy
import unittest
from types import SimpleNamespace

from egde import CONTEXT_LIMIT, Explorer, validate
from refinement_core import ExplorationState, TokenBudget


GRAPH = SimpleNamespace(node_types=['disease'], edge_types=['associated with'])


def decision():
    return {
        'new_gaps': [{'id': 'g1', 'kind': 'candidate_discovery',
                      'subject': '?disease', 'claim': 'Identify diseases'}],
        'updates': [], 'selected_gap_id': 'g1',
        'selection_reason': 'disambiguates candidates', 'decision_value': 'high',
        'discrimination': 'high', 'solvability': 'high', 'query_cost': 'low',
        'repetition_risk': 'low',
        'expected_evidence': 'disease IDs',
        'action': {'tool': 'search_in_graph', 'arguments': {'query': 'disease', 'size': 5}},
    }


class ValidationTest(unittest.TestCase):
    def test_observation_creates_child_gap_and_resolves_parent(self):
        explorer = Explorer.__new__(Explorer)
        explorer.graph = GRAPH
        explorer.features = set(); explorer.schema = None; explorer.max_tool_calls = None
        explorer.budget = TokenBudget(); explorer.exploration = ExplorationState()
        explorer.gaps = {}; explorer.observations = {}; explorer.trace = []; explorer.calls = []
        explorer.selected_nodes = []; explorer.final_stop_reason = ''
        explorer.tools = {'search_in_graph': lambda args: 'Found [7] Candidate',
                          'finish': lambda args: 'Exploration finished'}
        first = decision()
        second = decision()
        second['new_gaps'] = [{'id': 'g2', 'kind': 'relation_connection',
                               'subject': 'candidate 7', 'claim': 'Check its relation',
                               'parent_id': 'g1'}]
        second['updates'] = [{'id': 'g1', 'state': 'S', 'evidence_ids': ['o1'],
                              'reason': 'Candidate 7 was observed'}]
        second['selected_gap_id'] = 'g2'
        explorer.plan = lambda question, feedback, step: copy.deepcopy((first, second)[step - 1])
        explorer.choose_action = lambda question, plan, step, feedback: (
            {'tool': 'search_in_graph', 'arguments': {'query': 'Candidate', 'size': 5}}
            if step == 1 else {'tool': 'finish', 'arguments': {'comment': 'done'}})
        self.assertEqual(explorer.run('Find the related candidate', max_steps=2), 'agent_finish')
        self.assertEqual(explorer.gaps['g1']['state'], 'S')
        self.assertEqual(explorer.gaps['g1']['evidence_ids'], ['o1'])
        self.assertEqual(explorer.gaps['g2']['parent_id'], 'g1')
        self.assertEqual(explorer.trace[1]['decision']['selected_gap_id'], 'g2')

    def test_long_history_has_bounded_working_view(self):
        explorer = Explorer.__new__(Explorer)
        explorer.features = set(); explorer.exploration = ExplorationState()
        explorer.gaps = {f'g{i}': {'id': f'g{i}', 'kind': 'condition_verification',
                                  'subject': '?node', 'claim': 'check relation ' * 50,
                                  'state': 'U', 'active': True, 'evidence_ids': []}
                         for i in range(40)}
        explorer.observations = {f'o{i}': {'tool': 'search_in_graph',
                                          'arguments': {'query': 'node'},
                                          'result': 'Found nodes\n' + '[1] Candidate\n' * 500}
                                 for i in range(40)}
        explorer.calls = [{'name': 'search_in_graph', 'arguments': {'query': 'node'}}] * 40
        view = explorer.context('Find a candidate', '')
        self.assertLessEqual(len(view), CONTEXT_LIMIT)
        self.assertIn('"id": "o39"', view)
        self.assertIn('"id": "g39"', view)
        self.assertNotIn('"id": "o0"', view)

    def test_initial_gap_drives_original_tool(self):
        validate(decision(), {}, {}, GRAPH)

    def test_support_needs_observation(self):
        d = decision(); d['updates'] = [{'id': 'g1', 'state': 'S',
                                         'evidence_ids': [], 'reason': 'guess'}]
        validate(d, {}, {}, GRAPH)
        self.assertEqual(d['updates'][0]['state'], 'U')

    def test_unobserved_reference_rejected(self):
        d = decision(); d['updates'] = [{'id': 'g1', 'state': 'S',
                                         'evidence_ids': ['o9'], 'reason': 'seen'}]
        validate(d, {}, {}, GRAPH)
        self.assertEqual(d['updates'][0]['state'], 'U')
        self.assertEqual(d['updates'][0]['evidence_ids'], [])

    def test_empty_result_is_not_contradiction(self):
        d = decision(); d['updates'] = [{'id': 'g1', 'state': 'C',
            'evidence_ids': ['o1'], 'reason': 'No candidate appeared'}]
        observed = {'o1': {'result': "No nodes found for query: 'disease'"}}
        validate(d, {}, observed, GRAPH)
        self.assertEqual(d['updates'][0]['state'], 'U')

    def test_unknown_gap_update_is_ignored(self):
        d = decision(); d['updates'] = [{'id': 'g99', 'state': 'U',
                                         'evidence_ids': [], 'reason': 'stale reference'}]
        validate(d, {}, {}, GRAPH)
        self.assertEqual(d['updates'], [])
        self.assertIn('unknown gap', d['normalizations'][0])

    def test_explicit_contradiction_has_provenance(self):
        d = decision(); d['updates'] = [{'id': 'g1', 'state': 'C',
            'evidence_ids': ['o1'], 'reason': 'The description rules it out',
            'contradiction_quote': 'not compatible with yellow box'}]
        observed = {'o1': {'result': 'Product is not compatible with yellow box.'}}
        validate(d, {}, observed, GRAPH)

    def test_retiring_duplicate_is_not_negative_evidence(self):
        d = decision(); d['new_gaps'] = []
        d['selected_gap_id'] = 'g2'
        d['updates'] = [{'id': 'g1', 'state': 'U', 'evidence_ids': [],
                         'lifecycle': 'retired', 'reason': 'duplicate'}]
        existing = {'g1': {'active': True}, 'g2': {'active': True}}
        validate(d, existing, {}, GRAPH)

    def test_repeated_gap_id_is_idempotent(self):
        d = decision()
        existing = {'g1': {'kind': 'candidate_discovery', 'subject': '?disease',
                           'claim': 'Identify diseases', 'active': True}}
        validate(d, existing, {}, GRAPH)
        self.assertEqual(d['new_gaps'], [])

    def test_original_neighborhood_parameters(self):
        d = decision(); d['action'] = {'tool': 'search_in_neighborhood',
                                      'arguments': {'node_index': '4815',
                                                    'edge_type': 'associated with'}}
        validate(d, {}, {}, GRAPH)
        self.assertEqual(d['action']['arguments']['node_index'], 4815)
        bad = copy.deepcopy(d); bad['action']['arguments']['edge_type'] = 'a,b'
        with self.assertRaises(ValueError): validate(bad, {}, {}, GRAPH)


if __name__ == '__main__': unittest.main()
