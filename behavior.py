#!/usr/bin/env python3
"""Paired observable action changes and gap-state diagnostics."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evaluate import baseline, egde, read


def signature(call):
    args = call['arguments']
    if isinstance(args, str):
        args = json.loads(args)
    return call['name'], json.dumps(args, sort_keys=True, ensure_ascii=False)


def duplicates(calls):
    searches = [signature(x) for x in calls
                if x['name'] in {'search_in_graph', 'search_in_neighborhood'}]
    return len(searches) - len(set(searches))


def summarize(sample, baseline_dir, egde_dir):
    rows = read(sample); pairs = []
    for row in rows:
        number = str(row['id'])
        b = read(baseline_dir / number / 'trajectory.json')
        e = read(egde_dir / number / 'trajectory.json')
        bs = [signature(x) for x in b['calls']]
        es = [signature(x) for x in e['calls']]
        same_prefix = next((i for i, (x, y) in enumerate(zip(bs, es)) if x != y),
                           min(len(bs), len(es)))
        bm = baseline(row, baseline_dir); em = egde(row, egde_dir)
        pairs.append({'id': row['id'], 'partition': row['partition'],
                      'same_action_prefix': same_prefix,
                      'action_sequence_changed': bs != es,
                      'baseline_search_duplicates': duplicates(b['calls']),
                      'egde_search_duplicates': duplicates(e['calls']),
                      'baseline_gold_exposed': bool(bm['exposed'] & set(row['gold'])),
                      'egde_gold_exposed': bool(em['exposed'] & set(row['gold'])),
                      'baseline_hit': b['hit1'], 'egde_hit': e['hit1'],
                      'created_gaps': len(e['gaps']),
                      'retired_gaps': sum(not x['active'] for x in e['gaps'].values()),
                      'invalid_decisions': sum('error' in x for x in e['trace']),
                      'finish_with_unknown': bool(e['status'] == 'agent_finish'
                                                  and e['unresolved_gaps'])})
    counts = Counter((x['baseline_hit'], x['egde_hit']) for x in pairs)
    exposure = Counter((x['baseline_gold_exposed'], x['egde_gold_exposed']) for x in pairs)
    return {'n': len(pairs), 'action_sequence_changed': sum(x['action_sequence_changed'] for x in pairs),
            'same_first_action': sum(x['same_action_prefix'] > 0 for x in pairs),
            'baseline_repeated_searches': sum(x['baseline_search_duplicates'] for x in pairs),
            'egde_repeated_searches': sum(x['egde_search_duplicates'] for x in pairs),
            'hit_pair_counts': {f'{a}->{b}': n for (a, b), n in counts.items()},
            'gold_exposure_pair_counts': {f'{a}->{b}': n for (a, b), n in exposure.items()},
            'finish_with_agent_unknown': sum(x['finish_with_unknown'] for x in pairs),
            'mean_created_gaps': sum(x['created_gaps'] for x in pairs) / len(pairs),
            'mean_retired_gaps': sum(x['retired_gaps'] for x in pairs) / len(pairs),
            'invalid_decisions': sum(x['invalid_decisions'] for x in pairs),
            'pairs': pairs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--egde', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.sample, args.baseline, args.egde)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'pairs'}, indent=2))


if __name__ == '__main__': main()
