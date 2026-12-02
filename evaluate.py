#!/usr/bin/env python3
"""Paired ARK/EGDE scoring from immutable per-question trajectories."""

import argparse
import json
import re
from pathlib import Path

ID = re.compile(r'\[(\d+)\]')
SEARCH = {'search_in_graph', 'search_in_neighborhood'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def usage(directory):
    records = sorted(directory.glob('step_*_model.json'))
    values = [read(path)['raw_response'].get('usage', {}).get('total_tokens') for path in records]
    return sum(values) if values and all(isinstance(x, int) for x in values) else None


def baseline(row, directory):
    data = read(directory / str(row['id']) / 'trajectory.json')
    calls = {item['id']: item['function']['name']
             for message in data['message_history']
             for item in message.get('tool_calls', [])}
    exposed = {int(x) for message in data['message_history'] if message['role'] == 'tool'
               and calls.get(message.get('tool_call_id')) in SEARCH
               for x in ID.findall(message['content'])}
    return {'pred': data['pred'], 'exposed': exposed, 'tools': len(data['calls']),
            'tokens': usage(directory / str(row['id'])), 'status': data['status']}


def egde(row, directory, tool_cap=None, token_cap=None):
    data = read(directory / str(row['id']) / 'trajectory.json')
    tokens = 0; missing_usage = False; tools = 0; pred = []; exposed = set()
    for event in data['trace']:
        if tool_cap is not None and tools >= tool_cap:
            break
        step = event['step']
        plan = directory / str(row['id']) / f'step_{step:02d}_plan.json'
        action = directory / str(row['id']) / f'step_{step:02d}_model.json'
        parts = [read(path)['raw_response'].get('usage', {}).get('total_tokens')
                 for path in (plan, action) if path.exists()]
        api_failure = 'HTTPError' in event.get('error', '')
        turn_tokens = (sum(parts) if plan.exists() and not api_failure
                       and all(isinstance(x, int) for x in parts) else None)
        if turn_tokens is None:
            missing_usage = True
        if token_cap is not None and (turn_tokens is None or tokens + turn_tokens > token_cap):
            break
        if turn_tokens is not None: tokens += turn_tokens
        if 'observation' not in event:
            continue
        tools += 1
        name = event['decision']['action']['tool']
        if name in SEARCH:
            exposed.update(map(int, ID.findall(event['observation'])))
        elif name == 'add_to_answer':
            for node in map(int, ID.findall(event['observation'])):
                if node not in pred: pred.append(node)
    return {'pred': pred, 'exposed': exposed, 'tools': tools,
            'tokens': None if missing_usage else tokens, 'status': data['status']}


def score(items, rows):
    weights = {r['id']: r['population_n'] / r['sample_n'] for r in rows}
    total = sum(weights[r['id']] for r in rows)
    known = [r for r in rows if items[r['id']]['tokens'] is not None]
    known_weight = sum(weights[r['id']] for r in known)
    def mean(fn):
        return sum(weights[r['id']] * fn(items[r['id']], r) for r in rows) / total
    return {'n': len(rows),
            'hit_at_1': mean(lambda x, r: int(bool(x['pred']) and x['pred'][0] in r['gold'])),
            'gold_exposure_any': mean(lambda x, r: int(bool(x['exposed'] & set(r['gold'])))),
            'gold_exposure_recall': mean(lambda x, r: len(x['exposed'] & set(r['gold'])) / len(r['gold'])),
            'mean_tool_calls': mean(lambda x, r: x['tools']),
            'mean_tokens': (sum(weights[r['id']] * items[r['id']]['tokens'] for r in known)
                            / known_weight if known_weight else None),
            'token_usage_n': len(known), 'missing_usage': len(rows) - len(known)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sample', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--egde', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    rows = read(a.sample)
    b = {r['id']: baseline(r, a.baseline) for r in rows}
    e = {r['id']: egde(r, a.egde) for r in rows}
    tool = {r['id']: egde(r, a.egde, tool_cap=b[r['id']]['tools']) for r in rows}
    token_rows = [r for r in rows if b[r['id']]['tokens'] is not None
                  and e[r['id']]['tokens'] is not None]
    token = {r['id']: egde(r, a.egde, token_cap=b[r['id']]['tokens']) for r in token_rows}
    report = {'baseline': score(b, rows), 'egde_full': score(e, rows),
              'egde_same_tool_calls': score(tool, rows),
              'baseline_token_comparable': score(b, token_rows),
              'egde_same_tokens': score(token, token_rows),
              'pairwise': [{'id': r['id'], 'partition': r['partition'],
                            'baseline_hit': int(bool(b[r['id']]['pred']) and b[r['id']]['pred'][0] in r['gold']),
                            'egde_hit': int(bool(e[r['id']]['pred']) and e[r['id']]['pred'][0] in r['gold']),
                            'egde_tool_hit': int(bool(tool[r['id']]['pred']) and tool[r['id']]['pred'][0] in r['gold']),
                            'egde_token_hit': int(bool(token.get(r['id'], {}).get('pred'))
                                                  and token[r['id']]['pred'][0] in r['gold'])
                                                  if r['id'] in token else None,
                            'baseline_tools': b[r['id']]['tools'], 'egde_tools': e[r['id']]['tools'],
                            'baseline_tokens': b[r['id']]['tokens'], 'egde_tokens': e[r['id']]['tokens'],
                            'egde_status': e[r['id']]['status']} for r in rows]}
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'pairwise'}, indent=2))


if __name__ == '__main__': main()
