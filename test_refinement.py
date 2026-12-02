import unittest
from types import SimpleNamespace

import polars as pl

from refinement_core import (ExplorationState, GraphSchema, TokenBudget,
                             TokenBudgetExhausted, stop_blocker)
from egde import Explorer, planner_tool, validate_extensions


class SmallGraph:
    nodes_df = pl.DataFrame({'index': [1, 2, 3, 4],
                             'type': ['product', 'brand', 'category', 'product']})
    edges_df = pl.DataFrame({'start_node_index': [1, 1],
                             'end_node_index': [2, 3],
                             'type': ['has_brand', 'has_category']})
    node_types = ['product', 'brand', 'category']
    edge_types = ['has_brand', 'has_category']


class RefinementTest(unittest.TestCase):
    def setUp(self):
        self.schema = GraphSchema(SmallGraph())

    def test_schema_checks_relation_endpoint_without_choosing_query(self):
        good = {'tool': 'search_in_neighborhood',
                'arguments': {'node_index': 1, 'edge_type': 'has_brand',
                              'node_type': 'brand', 'query': 'Acme'}}
        self.schema.check(good)
        bad = {'tool': 'search_in_neighborhood',
               'arguments': dict(good['arguments'], node_type='product')}
        with self.assertRaisesRegex(ValueError, 'possible neighbor types'):
            self.schema.check(bad)

    def test_duplicate_search_and_information_gain_are_separate_from_suc(self):
        state = ExplorationState()
        action = {'tool': 'search_in_neighborhood',
                  'arguments': {'node_index': 1, 'edge_type': 'has_brand'}}
        state.check_new(action)
        state.record('g1', action, 'o1',
                     'Search around [1] X found 1 result:\n0. -has_brand-> [2] Acme (brand)')
        self.assertEqual(state.attempts[0]['new_node_ids'], 1)
        self.assertEqual(state.attempts[0]['new_relation_lines'], 1)
        with self.assertRaisesRegex(ValueError, 'already tried'):
            state.check_new(action)

    def test_stop_requires_known_valid_untried_probe(self):
        probe = {'tool': 'search_in_neighborhood',
                 'arguments': {'node_index': 1, 'edge_type': 'has_brand',
                               'node_type': 'brand'}}
        gap = {'id': 'g1', 'active': True, 'state': 'U', 'required': True,
               'required_for': [4], 'probe': probe}
        selected = [SimpleNamespace(index=4)]
        self.assertEqual(stop_blocker({'g1': gap}, selected, {}, self.schema)[0], 'g1')
        self.assertEqual(stop_blocker({'g1': gap}, [], {}, self.schema)[0], 'g1')
        state = ExplorationState()
        state.record('g1', probe, 'o1', 'Search around [1] X found no results')
        self.assertIsNone(stop_blocker({'g1': gap}, selected,
                                       state.seen_searches, self.schema))
        gap['required'] = False
        self.assertIsNone(stop_blocker({'g1': gap}, selected, {}, self.schema))
        gap['required'] = True
        gap['probe'] = {'tool': 'search_products', 'arguments': {'brand': 'Acme'}}
        self.assertIn('original ARK search tool',
                      stop_blocker({'g1': gap}, selected, {}, self.schema)[2])

    def test_budget_reserves_before_call_and_keeps_unknown_usage(self):
        budget = TokenBudget(100)
        upper = budget.reserve(30, 40)
        budget.settle(upper, {'total_tokens': 50})
        self.assertEqual(budget.spent, 50)
        upper = budget.reserve(20, 20)
        budget.settle(upper, None)
        self.assertEqual(budget.spent, 90)
        with self.assertRaises(TokenBudgetExhausted):
            budget.reserve(5, 10)

    def test_representation_fields_and_provenance(self):
        fields = planner_tool({'representation', 'stop_gate'})['function']['parameters']['properties']
        self.assertIn('bindings', fields['new_gaps']['items']['properties'])
        decision = {'new_gaps': [{'id': 'g1', 'bindings': [
            {'role': 'candidate', 'node_index': 1, 'evidence_id': 'o1'}],
            'depends_on': [], 'logic': 'atomic'}], 'updates': []}
        observations = {'o1': {'tool': 'search_in_graph', 'result': 'Found [1] X'}}
        validate_extensions(decision, {}, observations, self.schema, {'representation'})
        self.assertEqual(decision['new_gaps'][0]['bindings'][0]['evidence_id'], 'o1')
        observations['o1']['tool'] = 'add_to_answer'
        validate_extensions(decision, {}, observations, self.schema, {'representation'})
        self.assertNotIn('evidence_id', decision['new_gaps'][0]['bindings'][0])
        decision['new_gaps'][0]['bindings'][0]['node_index'] = 4
        validate_extensions(decision, {}, observations, self.schema, {'representation'})
        self.assertNotIn('evidence_id', decision['new_gaps'][0]['bindings'][0])
        self.assertIn('tentative', decision['normalizations'][0])

    def test_grounding_retries_action_with_same_selected_gap(self):
        agent = Explorer.__new__(Explorer)
        agent.features = {'grounding'}
        agent.schema = self.schema
        agent.graph = SmallGraph()
        agent.max_tool_calls = 2
        agent.budget = TokenBudget(None)
        agent.exploration = ExplorationState()
        agent.selected_nodes = []
        agent.gaps, agent.observations, agent.trace, agent.calls = {}, {}, [], []
        agent.final_stop_reason = ''
        agent.tools = {'search_in_neighborhood': lambda _: 'Found [2] Acme (brand)'}
        planned, attempted = [], []
        def plan(question, feedback, step):
            planned.append(step)
            return {'new_gaps': [{'id': 'g1', 'kind': 'condition_verification',
                                  'subject': 'item', 'claim': 'has brand Acme'}],
                    'updates': [], 'selected_gap_id': 'g1',
                    'selection_reason': 'check brand', 'expected_evidence': 'brand edge',
                    'decision_value': 'high', 'discrimination': 'high',
                    'solvability': 'high', 'query_cost': 'low', 'repetition_risk': 'low'}
        def action(question, decision, step, feedback):
            attempted.append((step, decision['selected_gap_id']))
            return {'tool': 'search_in_neighborhood',
                    'arguments': {'node_index': 1, 'edge_type': 'has_brand',
                                  'node_type': 'product' if step == 1 else 'brand'}}
        agent.plan, agent.choose_action = plan, action
        agent.run('brand?', max_steps=2)
        self.assertEqual(planned, [1])
        self.assertEqual(attempted, [(1, 'g1'), (2, 'g1')])
        self.assertEqual(len(agent.calls), 1)
        self.assertIn('cannot reach', agent.trace[0]['error'])


if __name__ == '__main__':
    unittest.main()
