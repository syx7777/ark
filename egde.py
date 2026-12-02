#!/usr/bin/env python3
"""Evidence-gap-driven ARK exploration with the original graph tools."""

import argparse
import json
import os
import re
import sys
import time
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ARK = Path('/graph/suyongxin/ark-egde')
E13 = Path('/graph/suyongxin/GraphWit-method-eval/experiments/E13_ark_training_free/scripts')
sys.path[:0] = [str(ARK), str(E13)]
os.chdir(ARK)

from run_full_thinking_agent import ThinkingModel  # noqa: E402
from src.agents.graph_explorer.tools.search_in_graph import SearchInGraphTool  # noqa: E402
from src.agents.graph_explorer.tools.search_in_neighborhood import SearchInNeighborhoodTool  # noqa: E402
from src.agents.graph_explorer.tools.add_to_answers import AddToAnswer  # noqa: E402
from src.agents.graph_explorer.tools.finish import FinishTool  # noqa: E402
from src.core.graph import Graph  # noqa: E402
from refinement_core import (SEARCH, ExplorationState, GraphSchema, TokenBudget,
                             TokenBudgetExhausted, search_key, stop_blocker)

TOOLS = (SearchInGraphTool, SearchInNeighborhoodTool, AddToAnswer, FinishTool)
KINDS = {'candidate_discovery', 'relation_connection', 'condition_verification'}
STATES = {'S', 'U', 'C'}

PLAN_TOOL = {'type': 'function', 'function': {
    'name': 'update_and_select_gap',
    'description': 'Evolve the evidence gaps and select the next one to investigate.',
    'parameters': {'type': 'object', 'properties': {
        'new_gaps': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'id': {'type': 'string'}, 'kind': {'type': 'string', 'enum': sorted(KINDS)},
            'subject': {'type': 'string'}, 'claim': {'type': 'string'},
            'parent_id': {'type': 'string'},
        }, 'required': ['id', 'kind', 'subject', 'claim']}},
        'updates': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'id': {'type': 'string'}, 'state': {'type': 'string', 'enum': ['S', 'U', 'C']},
            'evidence_ids': {'type': 'array', 'items': {'type': 'string'}},
            'reason': {'type': 'string'}, 'revision': {'type': 'string'},
            'lifecycle': {'type': 'string', 'enum': ['active', 'retired']},
            'contradiction_quote': {'type': 'string'},
        }, 'required': ['id', 'state', 'evidence_ids', 'reason']}},
        'selected_gap_id': {'type': 'string'}, 'selection_reason': {'type': 'string'},
        'decision_value': {'type': 'string'}, 'discrimination': {'type': 'string'},
        'solvability': {'type': 'string'}, 'query_cost': {'type': 'string'},
        'repetition_risk': {'type': 'string'}, 'expected_evidence': {'type': 'string'},
        'stop_reason': {'type': 'string'},
    }, 'required': ['new_gaps', 'updates', 'selected_gap_id', 'selection_reason',
                   'decision_value', 'discrimination', 'solvability', 'query_cost',
                   'repetition_risk', 'expected_evidence']},
}}

PLAN_SYSTEM = """You manage evidence gaps for an ARK graph explorer.
Node types: {node_types}. Edge types: {edge_types}.
Use the required update_and_select_gap function once. Gaps are the units of
exploration; graph nodes and edges are means to obtain evidence. Initially parse
the question into atomic candidate_discovery, relation_connection, and/or
condition_verification gaps. Subjects may be candidate IDs, sets or unknown variables.
For "X related to A and satisfying B", separate discovery of A, the A-X relation,
and verification of B. You choose their order. new_gaps contains only NEW IDs;
use updates for existing gaps, never restate them in new_gaps.
As observations arrive, create, refine, revise, resolve, or retire gaps. S means
supported, U unknown, C explicitly contradicted. S/C must cite observation IDs.
Missing or filtered results remain U. For C, quote exact negative text in
contradiction_quote. Retire redundant gaps with lifecycle=retired and state=U.
Choose the next ACTIVE gap using decision value, discrimination, solvability,
query cost and repetition risk. Describe the evidence needed for that gap.
Do not use a fixed constraint order. Do not use gold answers.
"""

ACTION_SUFFIX = """\nEGDE action rule: the evidence gap below has just been selected.
Use exactly ONE of the original four ARK tools to investigate that gap, add a
verified answer, or finish if sufficient. Choose parameters yourself. Do not
investigate an unrelated gap. Use one exact known edge type, or omit edge_type.
An answer is scored only after add_to_answer; do not finish with an identified
answer that has not been submitted. Missing evidence is unknown, not negative.
"""

CONTEXT_LIMIT = 9000  # Bound the working view under the model context window.
FEATURES = {'grounding', 'representation', 'state', 'stop_gate', 'lite'}


def planner_tool(features):
    tool = deepcopy(PLAN_TOOL)
    props = tool['function']['parameters']['properties']
    gap = props['new_gaps']['items']['properties']
    update = props['updates']['items']['properties']
    if 'representation' in features:
        gap.update({
            'bindings': {'type': 'array', 'items': {'type': 'object', 'properties': {
                'role': {'type': 'string'}, 'node_index': {'type': 'integer'},
                'evidence_id': {'type': 'string'}}, 'required': ['role', 'node_index']}},
            'depends_on': {'type': 'array', 'items': {'type': 'string'}},
            'logic': {'type': 'string', 'enum': ['atomic', 'and', 'or', 'not']},
        })
        update.update({key: gap[key] for key in ('bindings', 'depends_on', 'logic')})
    if 'stop_gate' in features:
        fields = {'required': {'type': 'boolean'},
                  'required_for': {'type': 'array', 'items': {'type': 'integer'}},
                  'probe': {'type': 'object', 'properties': {
                      'tool': {'type': 'string'}, 'arguments': {'type': 'object'}},
                      'required': ['tool', 'arguments']}}
        gap.update(fields)
        update.update(fields)
    if 'lite' in features:
        slim = {'decision_value', 'discrimination', 'solvability',
                'query_cost', 'repetition_risk'}
        for key in slim:
            props.pop(key)
        tool['function']['parameters']['required'] = [
            key for key in tool['function']['parameters']['required'] if key not in slim]
    return tool


def validate_extensions(decision, gaps, observations, schema, features):
    ids = set(gaps) | {item['id'] for item in decision['new_gaps']}
    for item in decision['new_gaps'] + decision['updates']:
        if 'representation' in features:
            deps = item.get('depends_on', [])
            if not isinstance(deps, list) or any(str(ref) not in ids or str(ref) == item['id']
                                                  for ref in deps):
                raise ValueError('depends_on must cite other existing or new gaps')
            if item.get('logic', 'atomic') not in ('atomic', 'and', 'or', 'not'):
                raise ValueError('invalid gap logic')
            grounded = []
            for binding in item.get('bindings', []):
                node = binding.get('node_index')
                source = binding.get('evidence_id')
                if not isinstance(node, int) or node not in schema.node_type:
                    decision.setdefault('normalizations', []).append(
                        f'ignored nonexistent binding {node}')
                    continue
                if source and (source not in observations
                               or observations[source].get('tool') not in SEARCH
                               or f'[{node}]' not in observations[source]['result']):
                    binding.pop('evidence_id')
                    decision.setdefault('normalizations', []).append(
                        f'binding {node} has no observed source; kept tentative')
                grounded.append(binding)
            if 'bindings' in item:
                item['bindings'] = grounded
        if 'stop_gate' in features:
            if 'required' in item and not isinstance(item['required'], bool):
                raise ValueError('required must be boolean')
            if any(not isinstance(node, int) for node in item.get('required_for', [])):
                raise ValueError('required_for must contain node IDs')


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def validate(decision, gaps, observations, graph, require_action=True, lite=False):
    fields = ['new_gaps', 'updates', 'selected_gap_id', 'selection_reason',
              'expected_evidence']
    if not lite:
        fields += ['decision_value', 'discrimination', 'solvability',
                   'query_cost', 'repetition_risk']
    if require_action:
        fields.append('action')
    for field in fields:
        if field not in decision:
            raise ValueError(f'missing decision field: {field}')
    new = decision['new_gaps']
    ids = set(gaps)
    unique = []
    for item in new:
        item['id'] = str(item['id'])
        if item.get('parent_id') is not None:
            item['parent_id'] = str(item['parent_id'])
        if item['id'] in gaps:
            old = gaps[item['id']]
            if all(old[k] == item[k] for k in ('kind', 'subject', 'claim')):
                continue  # Idempotent restatement, not a new gap.
            raise ValueError('existing gap ID has a different claim')
        if item['id'] in ids or item['kind'] not in KINDS or not item['claim']:
            raise ValueError('invalid or duplicate gap')
        if item.get('parent_id') and item['parent_id'] not in ids:
            raise ValueError('missing parent gap')
        ids.add(item['id'])
        unique.append(item)
    decision['new_gaps'] = unique
    decision['selected_gap_id'] = str(decision['selected_gap_id'])
    if not ids or decision['selected_gap_id'] not in ids:
        raise ValueError('action must select an existing or new gap')
    normalized = []
    kept_updates = []
    for update in decision['updates']:
        update['id'] = str(update['id'])
        update['evidence_ids'] = [str(ref) for ref in update['evidence_ids']]
        update.setdefault('reason', '')
        if update['id'] not in ids:
            normalized.append(f"ignored update for unknown gap {update['id']}")
            continue
        if update['state'] == 'retired' and update.get('lifecycle') == 'retired':
            update['state'] = 'U'
        update['state'] = {'supported': 'S', 'unknown': 'U',
                           'contradicted': 'C'}.get(update['state'], update['state'])
        if update['state'] not in STATES:
            raise ValueError('invalid gap update')
        if update.get('lifecycle', 'active') not in ('active', 'retired'):
            raise ValueError('invalid gap lifecycle')
        update['evidence_ids'] = [ref for ref in update['evidence_ids'] if ref in observations]
        if update['state'] != 'U' and not update['evidence_ids']:
            normalized.append(f"{update['id']}: unsupported {update['state']} changed to U")
            update['state'] = 'U'
        if update['state'] == 'C':
            quote = update.get('contradiction_quote', '').strip()
            sources = [observations[ref]['result'] for ref in update['evidence_ids']]
            if (not quote or not any(quote in source for source in sources)
                    or quote.lower().startswith(('no nodes found', 'search around'))
                    or 'found no results' in quote.lower()
                    or not re.search(r'\b(no|not|without|lacks|absent|incompatible|different)\b',
                                     quote, flags=re.IGNORECASE)):
                normalized.append(f"{update['id']}: unverified C changed to U")
                update['state'] = 'U'
                update['evidence_ids'] = []
        kept_updates.append(update)
    decision['updates'] = kept_updates
    if normalized:
        decision.setdefault('normalizations', []).extend(normalized)
    if not require_action:
        return
    action = decision['action']
    selected = decision['selected_gap_id']
    if selected in gaps and not gaps[selected].get('active', True) and not any(
            u['id'] == selected and u.get('lifecycle') == 'active' for u in decision['updates']):
        raise ValueError('selected gap is retired')
    if any(u['id'] == selected and u.get('lifecycle') == 'retired' for u in decision['updates']):
        raise ValueError('select an active gap after retiring duplicates')
    name, args = action['tool'], action['arguments']
    if name not in {tool.name() for tool in TOOLS} or not isinstance(args, dict):
        raise ValueError('not an original ARK tool')
    required = {'search_in_graph': 'query', 'search_in_neighborhood': 'node_index',
                'add_to_answer': 'answer_nodes'}
    if name in required and required[name] not in args:
        raise ValueError('missing original tool argument')
    allowed = {'search_in_graph': {'query', 'size'},
               'search_in_neighborhood': {'node_index', 'query', 'node_type', 'edge_type'},
               'add_to_answer': {'answer_nodes'}, 'finish': {'comment'}}
    if set(args) - allowed[name]:
        raise ValueError(f'{name} has unsupported arguments: {sorted(set(args) - allowed[name])}')
    if name == 'search_in_graph':
        if isinstance(args.get('size'), str) and args['size'].isdigit():
            args['size'] = int(args['size'])
        if not 1 <= args.get('size', 5) <= 30:
            raise ValueError('invalid search size')
    if name == 'search_in_neighborhood':
        if isinstance(args['node_index'], str) and args['node_index'].isdigit():
            args['node_index'] = int(args['node_index'])
        if not isinstance(args['node_index'], int):
            raise ValueError('node_index must be integer')
        if args.get('edge_type') and args['edge_type'] not in graph.edge_types:
            raise ValueError('edge_type must be one exact known relation')
        if args.get('node_type') and args['node_type'] not in graph.node_types:
            raise ValueError('node_type must be one exact known type')
    if name in {'search_in_graph', 'search_in_neighborhood'} and not decision['expected_evidence']:
        raise ValueError('search needs expected evidence')


class Explorer:
    def __init__(self, graph, run_dir, features=(), schema=None,
                 max_tool_calls=None, max_total_tokens=None):
        self.graph = graph
        self.run_dir = run_dir
        self.features = set(features)
        self.schema = schema
        self.max_tool_calls = max_tool_calls
        self.budget = TokenBudget(max_total_tokens)
        self.exploration = ExplorationState()
        self.plan_tool = planner_tool(self.features)
        self.model = ThinkingModel('qwen', run_dir)
        self.plan_usage = {}
        self.tools = {cls.name(): cls(graph) for cls in TOOLS}
        self.selected_nodes = []
        self.selected_nodes_reasoning = []
        self.gaps = {}
        self.observations = {}
        self.trace = []
        self.calls = []
        self.final_stop_reason = ''
        self.plan_system = PLAN_SYSTEM.format(node_types=graph.node_types,
                                              edge_types=graph.edge_types)
        if 'representation' in self.features:
            self.plan_system += ('\nBind known entity IDs with roles and observation sources; '
                                 'use depends_on and logic for intermediate evidence. '
                                 'Revise bindings and dependencies when observations change.\n')
        if 'stop_gate' in self.features:
            self.plan_system += ('\nMark only necessary active gaps required=true. '
                                 'Attach required_for candidate IDs where applicable, '
                                 'and a feasible untried original-tool probe when known. '
                                 'Do not retire a necessary gap just to finish.\n')
        if 'lite' in self.features:
            self.plan_system += ('\nKeep updates sparse: report only changed gaps. '
                                 'Give one concise selection reason and expected evidence.\n')
        self.action_system = (ARK / 'prompts/system_prompt.md').read_text(encoding='utf-8').format(
            node_types=graph.node_types, edge_types=graph.edge_types) + ACTION_SUFFIX

    def context(self, question, feedback):
        # Full observations remain in trajectory.json. Only the working view is
        # shortened, so long graph outputs cannot overflow the model window.
        head = ('Question: ' + question + ('\nPrevious invalid decision: ' + feedback if feedback else ''))[:1800]
        gaps = []
        for gap in reversed(list(self.gaps.values())):
            if gap['active']:
                view = {'id': gap['id'], 'kind': gap['kind'],
                        'subject': gap['subject'][:80], 'claim': gap['claim'][:140],
                        'state': gap['state'], 'evidence_ids': gap['evidence_ids'][-3:]}
                if 'representation' in self.features:
                    view.update(bindings=gap.get('bindings', []),
                                depends_on=gap.get('depends_on', []),
                                logic=gap.get('logic', 'atomic'))
                if 'stop_gate' in self.features:
                    view.update(required=gap.get('required', False),
                                required_for=gap.get('required_for', []),
                                probe=gap.get('probe'))
                gaps.append(view)
            if len(gaps) == (10 if 'lite' in self.features else 20):
                break
        observations = []
        for obs_id, obs in list(self.observations.items())[-(1 if 'lite' in self.features else 2):]:
            lines = obs['result'].splitlines()
            useful = [line for line in lines if re.match(r'^\s*(?:\d+\. )?\[\d+\]', line)
                      or line.lstrip().startswith(('Context:', '1 match:', '2 matches:'))]
            excerpt = '\n'.join((lines[:1] + useful) if useful else lines)
            observations.append({'id': obs_id, 'tool': obs['tool'],
                                 'arguments': str(obs['arguments'])[:180],
                                 'result': excerpt[:2800 if obs_id == list(self.observations)[-1] else 900]})
        calls = [{'name': c['name'], 'arguments': str(c['arguments'])[:180]}
                 for c in self.calls[-(2 if 'lite' in self.features else 4):]]
        def render():
            parts = [head, 'Active gaps (newest first): ' + json.dumps(gaps, ensure_ascii=False),
                     'Recent tool calls: ' + json.dumps(calls, ensure_ascii=False),
                     'Recent real observations: ' + json.dumps(observations, ensure_ascii=False)]
            if 'state' in self.features:
                parts.append('Exploration attempts: ' + json.dumps(
                    self.exploration.recent(), ensure_ascii=False))
            return '\n'.join(parts)
        while len(render()) > CONTEXT_LIMIT and gaps:
            gaps.pop()
        return render()

    def plan(self, question, feedback, step):
        request = {'model': 'qwen3-8b', 'messages': [
            {'role': 'system', 'content': self.plan_system},
            {'role': 'user', 'content': self.context(question, feedback)}],
            'tools': [self.plan_tool], 'tool_choice': 'required',
            'chat_template_kwargs': {'enable_thinking': False},
            'temperature': 0.6, 'top_p': 0.95, 'top_k': 20,
            'seed': 0, 'max_tokens': 2048}
        upper = self.reserve_model_call(request, 2048)
        raw = None
        try:
            response = requests.post('http://127.0.0.1:8001/v1/chat/completions',
                                     json=request, timeout=360)
            response.raise_for_status()
            raw = response.json()
        finally:
            if upper is not None:
                self.budget.settle(upper, raw.get('usage') if raw else None)
        dump(self.run_dir / f'step_{step:02d}_plan.json',
             {'request': request, 'raw_response': raw})
        self.plan_usage[step] = raw.get('usage', {})
        calls = raw['choices'][0]['message'].get('tool_calls') or []
        if len(calls) != 1 or calls[0]['function']['name'] != 'update_and_select_gap':
            raise ValueError('planner did not select exactly one evidence gap')
        return json.loads(calls[0]['function']['arguments'])

    def reserve_model_call(self, request, max_output):
        if self.budget.limit is None:
            return None
        tokenize = {key: request[key] for key in ('model', 'messages', 'tools',
                                                   'chat_template_kwargs')}
        response = requests.post('http://127.0.0.1:8001/tokenize',
                                 json=tokenize, timeout=60)
        response.raise_for_status()
        prompt_tokens = max(len(response.json()['tokens']),
                            len(json.dumps(request, ensure_ascii=False).encode('utf-8')))
        return self.budget.reserve(prompt_tokens, max_output)

    def choose_action(self, question, decision, step, feedback):
        gap_id = decision['selected_gap_id']
        selected = next((g for g in decision['new_gaps'] if g['id'] == gap_id),
                        self.gaps.get(gap_id))
        details = {'id': gap_id, 'gap': selected,
                   'selection_reason': decision['selection_reason'],
                   'expected_evidence': decision['expected_evidence']}
        messages = [{'role': 'system', 'content': self.action_system},
                    {'role': 'user', 'content': self.context(question, feedback) +
                     '\nSELECTED EVIDENCE GAP FOR THIS ACTION: ' +
                     json.dumps(details, ensure_ascii=False)}]
        schemas = [tool.schema() for tool in self.tools.values()]
        upper = self.reserve_model_call({
            'model': 'qwen3-8b', 'messages': messages, 'tools': schemas,
            'chat_template_kwargs': {'enable_thinking': True}}, 4096)
        self.model.calls = step - 1  # Match raw action files to trajectory step IDs.
        try:
            response = self.model.forward(messages, schemas, tool_choice='required')
        finally:
            if upper is not None:
                path = self.run_dir / f'step_{step:02d}_model.json'
                usage = (json.loads(path.read_text(encoding='utf-8'))
                         ['raw_response'].get('usage') if path.exists() else None)
                self.budget.settle(upper, usage)
        if len(response.tool_calls) != 1:
            raise ValueError('one selected gap requires exactly one ARK tool action')
        call = response.tool_calls[0].function
        return {'tool': call.name, 'arguments': json.loads(call.arguments)}

    def evolved_gaps(self, decision, step):
        evolved = deepcopy(self.gaps)
        for item in decision['new_gaps']:
            evolved[item['id']] = dict(item, state='U', active=True, evidence_ids=[],
                                       history=[{'event': 'created', 'step': step}])
        for item in decision['updates']:
            gap = evolved[item['id']]
            gap.update(state=item['state'], evidence_ids=item['evidence_ids'])
            if 'lifecycle' in item:
                gap['active'] = item['lifecycle'] == 'active'
            if isinstance(item.get('revision'), str) and len(item['revision']) >= 10:
                gap['claim'] = item['revision']
            for field in ('bindings', 'depends_on', 'logic', 'required',
                          'required_for', 'probe'):
                if field in item:
                    gap[field] = item[field]
            gap['history'].append({'event': item.get('lifecycle', 'updated'),
                                   'step': step, 'reason': item['reason'],
                                   'state': item['state'],
                                   'evidence_ids': item['evidence_ids']})
        return evolved

    def run(self, question, max_steps=30):
        stop = 'budget_exhausted_round'
        feedback = ''
        invalid_streak = 0
        gate_streak = 0
        pending_plan = None
        for step in range(1, max_steps + 1):
            if self.max_tool_calls is not None and len(self.calls) >= self.max_tool_calls:
                stop = 'budget_exhausted_tool'; break
            before = json.loads(json.dumps(self.gaps))
            plan_valid = pending_plan is not None
            try:
                decision = pending_plan or self.plan(question, feedback, step)
                validate(decision, self.gaps, self.observations, self.graph,
                         require_action=False, lite='lite' in self.features)
                if self.features & {'representation', 'stop_gate'}:
                    validate_extensions(decision, self.gaps, self.observations,
                                        self.schema, self.features)
                plan_valid = True
                decision['action'] = self.choose_action(question, decision, step, feedback)
                validate(decision, self.gaps, self.observations, self.graph,
                         lite='lite' in self.features)
                if 'grounding' in self.features:
                    self.schema.check(decision['action'])
                if 'state' in self.features:
                    self.exploration.check_new(decision['action'])
                evolved = self.evolved_gaps(decision, step)
                if 'stop_gate' in self.features and decision['action']['tool'] == 'finish':
                    blocker = stop_blocker(evolved, self.selected_nodes,
                                           self.exploration.seen_searches, self.schema)
                    if blocker:
                        if blocker[2]:
                            raise StopBlocked(f'gap {blocker[0]} has an invalid probe '
                                              f'{blocker[1]}: {blocker[2]}; revise it')
                        raise StopBlocked(f'gap {blocker[0]} has an untried valid probe '
                                          f'{blocker[1]}; investigate or revise the gap')
            except TokenBudgetExhausted as exc:
                stop = 'budget_exhausted_token'
                self.trace.append({'step': step, 'budget_stop': str(exc),
                                   'gaps_before': before})
                break
            except StopBlocked as exc:
                self.trace.append({'step': step, 'stop_gate_block': str(exc),
                                   'gaps_before': before})
                pending_plan = None
                feedback = str(exc)
                gate_streak += 1
                if gate_streak >= 2:
                    stop = 'stop_gate_retry_exhausted'; break
                continue
            except Exception as exc:
                self.trace.append({'step': step, 'error': repr(exc), 'gaps_before': before})
                pending_plan = (decision if plan_valid and 'grounding' in self.features
                                else None)
                feedback = str(exc) + '. Keep the selected evidence gap; correct the action.'
                invalid_streak += 1
                if invalid_streak >= 4:
                    stop = 'invalid_decision'; break
                continue
            feedback = ''; invalid_streak = 0; gate_streak = 0
            pending_plan = None
            self.gaps = evolved
            action = decision['action']; name = action['tool']; args = action['arguments']
            observation_id = f'o{step}'
            try:
                result = self.tools[name](dict(args, agent=self))
            except Exception as exc:
                result = f'Tool error: {type(exc).__name__}: {exc}'
            self.calls.append({'name': name, 'arguments': args})
            self.observations[observation_id] = {'tool': name, 'arguments': args, 'result': result}
            self.exploration.record(decision['selected_gap_id'], action, observation_id, result)
            self.trace.append({'step': step, 'gaps_before': before, 'decision': decision,
                               'gaps_after': json.loads(json.dumps(self.gaps)),
                               'observation_id': observation_id, 'observation': result,
                               'exploration_state': self.exploration.recent(1)})
            if name == 'finish':
                pending = any(g.get('active') and g['state'] == 'U'
                              and g.get('required') for g in self.gaps.values())
                stop = ('no_known_feasible_query' if 'stop_gate' in self.features and pending
                        else 'agent_finish_sufficient' if 'stop_gate' in self.features
                        else 'agent_finish')
                reason = decision.get('stop_reason')
                if not reason or str(reason).strip().lower() in {'none', 'null', 'n/a'}:
                    reason = args.get('comment') or 'agent_finish'
                self.final_stop_reason = reason
                break
        if not self.final_stop_reason:
            self.final_stop_reason = stop
        return stop


class StopBlocked(Exception):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['prime', 'amazon'], required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=30)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--features', default='',
                        help='Comma-separated independent modules: grounding,representation,state,stop_gate,lite')
    parser.add_argument('--max-tool-calls', type=int, default=0)
    parser.add_argument('--max-total-tokens', type=int, default=0)
    args = parser.parse_args()
    features = {item for item in args.features.split(',') if item}
    if features - FEATURES:
        parser.error(f'unknown features: {sorted(features - FEATURES)}')
    args.run.mkdir(parents=True, exist_ok=False)
    rows = json.loads(args.sample.read_text(encoding='utf-8'))
    if args.limit: rows = rows[:args.limit]
    graph = Graph(args.dataset, args.graph)
    schema = GraphSchema(graph) if features & {'grounding', 'representation', 'stop_gate'} else None
    dump(args.run / 'config.json', {'dataset': args.dataset, 'sample': str(args.sample),
         'graph': str(args.graph), 'limit': args.limit, 'workers': args.workers,
         'max_steps': args.max_steps, 'features': sorted(features),
         'max_tool_calls': args.max_tool_calls or None,
         'max_total_tokens': args.max_total_tokens or None,
         'model': 'qwen3-8b', 'temperature': 0.6, 'top_p': 0.95, 'top_k': 20,
         'action_max_tokens': 4096, 'planner_max_tokens': 2048,
         'planner_thinking': False, 'action_thinking': True,
         'seed': 0, 'search_mode': 'bm25'})
    def one(row):
        qdir = args.run / str(row['id']); qdir.mkdir()
        agent = Explorer(graph, qdir, features=features, schema=schema,
                         max_tool_calls=args.max_tool_calls or None,
                         max_total_tokens=args.max_total_tokens or None)
        started = time.time()
        error = None
        try:
            stop = agent.run(row['question'], max_steps=args.max_steps)
        except Exception as exc:
            stop = 'runner_error'; error = repr(exc)
            agent.final_stop_reason = error
        prediction = [int(node.index) for node in agent.selected_nodes]
        usage = {'planner': agent.plan_usage,
                 'action': [r['raw_response'].get('usage', {}) for r in agent.model.raw_records]}
        item = {'id': row['id'], 'question': row['question'], 'gold': row['gold'],
                'stratum': row['stratum'], 'partition': row['partition'],
                'pred': prediction, 'hit1': int(bool(prediction) and prediction[0] in row['gold']),
                'status': stop, 'stop_reason': agent.final_stop_reason, 'error': error,
                'unresolved_gaps': [g['id'] for g in agent.gaps.values()
                                    if g['state'] == 'U' and g['active']],
                'steps': len(agent.trace), 'seconds': time.time() - started,
                'calls': agent.calls, 'usage': usage, 'gaps': agent.gaps,
                'token_budget': {'limit': agent.budget.limit, 'charged': agent.budget.spent,
                                 'records': agent.budget.records},
                'exploration_attempts': agent.exploration.attempts,
                'observations': agent.observations, 'trace': agent.trace}
        dump(qdir / 'trajectory.json', item)
        print(json.dumps({'id': row['id'], 'status': stop, 'hit1': item['hit1'],
                          'steps': item['steps']}, ensure_ascii=False), flush=True)
        return {k: v for k, v in item.items() if k not in ('observations', 'trace')}

    compact = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, row) for row in rows]
        for future in as_completed(futures):
            compact.append(future.result())
            dump(args.run / 'metrics.json', compact)
            dump(args.run / 'progress.json', {'done': len(compact), 'total': len(rows)})
    dump(args.run / 'completion.json', {'done': len(compact), 'total': len(rows)})


if __name__ == '__main__': main()
