#!/usr/bin/env python3
"""Evidence-gap-driven ARK exploration with the original graph tools."""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ARK = Path('/graph/suyongxin/ark-egde')
E13 = Path('/graph/suyongxin/GraphWit-method-eval/experiments/E13_ark_training_free/scripts')
sys.path[:0] = [str(ARK), str(E13)]
os.chdir(ARK)

from run_full_thinking_agent import ThinkingModel, ModelNoToolCall  # noqa: E402
from src.agents.graph_explorer.tools.search_in_graph import SearchInGraphTool  # noqa: E402
from src.agents.graph_explorer.tools.search_in_neighborhood import SearchInNeighborhoodTool  # noqa: E402
from src.agents.graph_explorer.tools.add_to_answers import AddToAnswer  # noqa: E402
from src.agents.graph_explorer.tools.finish import FinishTool  # noqa: E402
from src.core.graph import Graph  # noqa: E402

TOOLS = (SearchInGraphTool, SearchInNeighborhoodTool, AddToAnswer, FinishTool)
KINDS = {'candidate_discovery', 'relation_connection', 'condition_verification'}
STATES = {'S', 'U', 'C'}

SYSTEM = """You are the ARK graph explorer. Find graph nodes answering the question.
Node types: {node_types}
Edge types: {edge_types}
Use edge_type only as ONE exact string from this list, or omit it. node_index
must be an integer. Gap state must be exactly S, U, or C (not an English word).
search_in_graph accepts ONLY query and integer size; do not pass node_type there.
The original tools are search_in_graph(query, size<=30),
search_in_neighborhood(node_index, query?, node_type?, edge_type?) (returns at most 20),
add_to_answer(answer_nodes=[{{node_index, reasoning}}]), finish(comment?).
At EVERY turn output ONE plain JSON object, without markdown or tool_call tags.
Do not directly call any tool. The object must have these fields:
new_gaps: array of {{id,kind,subject,claim,parent_id?}};
updates: array of {{id,state,evidence_ids,reason,revision?,lifecycle?,contradiction_quote?}};
selected_gap_id, selection_reason, decision_value, discrimination,
solvability, query_cost, repetition_risk, expected_evidence;
action: {{tool,arguments}}; stop_reason (when finishing).
The runner validates the JSON and executes the ONE original tool in action.
Evidence gaps are your units of decision; nodes/relations are means to obtain evidence.
Initially parse the question into candidate_discovery, relation_connection and/or
condition_verification gaps as needed. A subject may be a candidate ID, candidate set,
or unbound variable. Add, refine, revise or invalidate gaps as observations arrive.
To invalidate a redundant or superseded gap, update it with lifecycle="retired",
state="U" and a reason. Retiring is distinct from a factual contradiction C.
Keep each gap atomic: one candidate discovery, relation, or condition. For a question
with several constraints, create separate gaps; do not mark a combined claim S when
only one part has been observed.
Use S=supported, U=unknown, C=contradicted. Cite observation IDs for S/C. An empty
or filtered result is U, never proof of absence. Only mark C for an explicit observed
conflict. Do not infer an edge merely because both endpoint nodes were returned.
For C, provide contradiction_quote copied exactly from an observation; it must
state an explicit conflict. Missing results or missing attributes remain U.
Select the next gap yourself using decision value, discrimination, solvability,
query cost, and repetition risk. Ground it in a specific query and say what evidence
would resolve it. Do not use a fixed order. Do not repeat identical calls without a
reason. For add_to_answer and finish, select the decisive gap and explain sufficiency
or remaining unknowns. Submit candidate nodes only after considering all question
constraints. A candidate is not in the scored answer until add_to_answer is called;
do not finish with an identified answer that has not been submitted. If evidence
remains incomplete at budget exhaustion, the runner retains
the submitted answer under the original evaluation protocol and records open gaps.
Never use gold answers; only the observations below are available.
"""


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def validate(decision, gaps, observations, graph):
    for field in ('new_gaps', 'updates', 'selected_gap_id', 'selection_reason',
                  'decision_value', 'discrimination', 'solvability', 'query_cost',
                  'repetition_risk', 'expected_evidence', 'action'):
        if field not in decision:
            raise ValueError(f'missing decision field: {field}')
    new = decision['new_gaps']
    ids = set(gaps)
    for item in new:
        item['id'] = str(item['id'])
        if item.get('parent_id') is not None:
            item['parent_id'] = str(item['parent_id'])
        if item['id'] in ids or item['kind'] not in KINDS or not item['claim']:
            raise ValueError('invalid or duplicate gap')
        if item.get('parent_id') and item['parent_id'] not in ids:
            raise ValueError('missing parent gap')
        ids.add(item['id'])
    decision['selected_gap_id'] = str(decision['selected_gap_id'])
    if not ids or decision['selected_gap_id'] not in ids:
        raise ValueError('action must select an existing or new gap')
    for update in decision['updates']:
        update['id'] = str(update['id'])
        update['evidence_ids'] = [str(ref) for ref in update['evidence_ids']]
        update.setdefault('reason', '')
        if update['state'] == 'retired' and update.get('lifecycle') == 'retired':
            update['state'] = 'U'
        update['state'] = {'supported': 'S', 'unknown': 'U',
                           'contradicted': 'C'}.get(update['state'], update['state'])
        if update['id'] not in ids or update['state'] not in STATES:
            raise ValueError('invalid gap update')
        if update.get('lifecycle', 'active') not in ('active', 'retired'):
            raise ValueError('invalid gap lifecycle')
        if not set(update['evidence_ids']).issubset(observations):
            raise ValueError('unknown evidence reference')
        if update['state'] != 'U' and not update['evidence_ids']:
            raise ValueError('S/C require observation provenance')
        if update['state'] == 'C' and not update['reason']:
            raise ValueError('contradiction requires an explicit reason')
        if update['state'] == 'C':
            quote = update.get('contradiction_quote', '').strip()
            sources = [observations[ref]['result'] for ref in update['evidence_ids']]
            if (not quote or not any(quote in source for source in sources)
                    or quote.lower().startswith(('no nodes found', 'search around'))
                    or 'found no results' in quote.lower()
                    or not re.search(r'\b(no|not|without|lacks|absent|incompatible|different)\b',
                                     quote, flags=re.IGNORECASE)):
                raise ValueError('C requires an exact explicit contradiction quote; absence stays U')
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
    def __init__(self, graph, run_dir):
        self.graph = graph
        self.model = ThinkingModel('qwen', run_dir)
        self.tools = {cls.name(): cls(graph) for cls in TOOLS}
        self.selected_nodes = []
        self.selected_nodes_reasoning = []
        self.gaps = {}
        self.observations = {}
        self.trace = []
        self.calls = []
        self.final_stop_reason = ''
        self.system = SYSTEM.format(node_types=graph.node_types, edge_types=graph.edge_types)

    def context(self, question, feedback):
        gaps = [{k: v[k] for k in ('id', 'kind', 'subject', 'claim', 'state', 'active', 'evidence_ids')}
                for v in self.gaps.values()]
        return [
            {'role': 'system', 'content': self.system},
            {'role': 'user', 'content': 'Question: ' + question + '\nCurrent gaps: ' +
             json.dumps(gaps, ensure_ascii=False) + '\nExecuted tool calls: ' +
             json.dumps(self.calls, ensure_ascii=False) + '\nReal observations: ' +
             json.dumps(self.observations, ensure_ascii=False) +
             ('\nCorrect the previous invalid decision: ' + feedback if feedback else '')},
        ]

    def run(self, question, max_steps=30):
        stop = 'budget_exhausted'
        feedback = ''
        invalid_streak = 0
        for step in range(1, max_steps + 1):
            before = json.loads(json.dumps(self.gaps))
            try:
                messages = self.context(question, feedback)
                try:
                    response = self.model.forward(messages, [])
                    if len(response.tool_calls) != 1 or response.tool_calls[0].function.name != 'decide_evidence_gap':
                        raise ValueError('expected exactly one gap decision')
                    decision = json.loads(response.tool_calls[0].function.arguments)
                except ModelNoToolCall:
                    raw = self.model.raw_records[-1]['raw_generated_text']
                    plain = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
                    plain = re.sub(r'^```(?:json)?\s*|\s*```$', '', plain).strip()
                    decision = json.loads(plain)
                validate(decision, self.gaps, self.observations, self.graph)
            except Exception as exc:
                self.trace.append({'step': step, 'error': repr(exc), 'gaps_before': before})
                feedback = (str(exc) + '. Keep the same evidence state. Output ONE '
                            'plain JSON object with action inside; do not directly call a tool.')
                invalid_streak += 1
                if invalid_streak >= 4:
                    stop = 'invalid_decision'; break
                continue
            feedback = ''; invalid_streak = 0
            for item in decision['new_gaps']:
                self.gaps[item['id']] = dict(item, state='U', active=True, evidence_ids=[],
                                             history=[{'event': 'created', 'step': step}])
            for item in decision['updates']:
                gap = self.gaps[item['id']]
                gap.update(state=item['state'], evidence_ids=item['evidence_ids'],
                           active=(item['lifecycle'] == 'active') if 'lifecycle' in item
                           else gap['active'])
                revision = item.get('revision')
                if isinstance(revision, str) and len(revision) >= 10:
                    gap['claim'] = revision
                gap['history'].append({'event': item.get('lifecycle', 'updated'), 'step': step,
                                       'reason': item['reason'],
                                       'state': item['state'], 'evidence_ids': item['evidence_ids']})
            action = decision['action']; name = action['tool']; args = action['arguments']
            observation_id = f'o{step}'
            try:
                result = self.tools[name](dict(args, agent=self))
            except Exception as exc:
                result = f'Tool error: {type(exc).__name__}: {exc}'
            self.calls.append({'name': name, 'arguments': args})
            self.observations[observation_id] = {'tool': name, 'arguments': args, 'result': result}
            self.trace.append({'step': step, 'gaps_before': before, 'decision': decision,
                               'gaps_after': json.loads(json.dumps(self.gaps)),
                               'observation_id': observation_id, 'observation': result})
            if name == 'finish':
                stop = 'agent_finish'
                self.final_stop_reason = decision.get('stop_reason') or args.get('comment', '')
                break
        if not self.final_stop_reason:
            self.final_stop_reason = stop
        return stop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['prime', 'amazon'], required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    rows = json.loads(args.sample.read_text(encoding='utf-8'))
    if args.limit: rows = rows[:args.limit]
    graph = Graph(args.dataset, args.graph)
    dump(args.run / 'config.json', {'dataset': args.dataset, 'sample': str(args.sample),
         'graph': str(args.graph), 'limit': args.limit, 'workers': args.workers,
         'max_steps': 30,
         'model': 'qwen3-8b', 'temperature': 0.6, 'top_p': 0.95, 'top_k': 20,
         'max_tokens': 4096, 'seed': 0, 'search_mode': 'bm25'})
    def one(row):
        qdir = args.run / str(row['id']); qdir.mkdir()
        agent = Explorer(graph, qdir); started = time.time()
        error = None
        try:
            stop = agent.run(row['question'])
        except Exception as exc:
            stop = 'runner_error'; error = repr(exc)
            agent.final_stop_reason = error
        prediction = [int(node.index) for node in agent.selected_nodes]
        usage = [r['raw_response'].get('usage', {}) for r in agent.model.raw_records]
        item = {'id': row['id'], 'question': row['question'], 'gold': row['gold'],
                'stratum': row['stratum'], 'partition': row['partition'],
                'pred': prediction, 'hit1': int(bool(prediction) and prediction[0] in row['gold']),
                'status': stop, 'stop_reason': agent.final_stop_reason, 'error': error,
                'unresolved_gaps': [g['id'] for g in agent.gaps.values()
                                    if g['state'] == 'U' and g['active']],
                'steps': len(agent.trace), 'seconds': time.time() - started,
                'calls': agent.calls, 'usage': usage, 'gaps': agent.gaps,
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
