#!/usr/bin/env python3
"""Check structural provenance and action binding in saved EGDE trajectories."""

import argparse
import json
from pathlib import Path

NAMES = {'search_in_graph', 'search_in_neighborhood', 'add_to_answer', 'finish'}


def audit(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    seen = set(); actions = 0; updates = 0
    for turn in data['trace']:
        if 'decision' not in turn:
            continue
        decision = turn['decision']
        gap_id = decision['selected_gap_id']
        gaps = turn['gaps_after']
        assert gap_id in gaps and gaps[gap_id]['active'], (path, 'unbound selected gap')
        assert decision['action']['tool'] in NAMES, (path, 'non-ARK tool')
        assert decision['expected_evidence'] or decision['action']['tool'] in {'add_to_answer', 'finish'}
        for update in decision['updates']:
            assert set(update['evidence_ids']) <= seen, (path, 'future evidence citation')
            if update['state'] in {'S', 'C'}:
                assert update['evidence_ids'], (path, 'unsupported status')
            updates += 1
        assert turn['observation_id'] not in seen
        seen.add(turn['observation_id']); actions += 1
    assert actions == len(data['calls']) == len(data['observations']), (path, 'action mismatch')
    assert set(data['unresolved_gaps']) == {key for key, gap in data['gaps'].items()
                                             if gap['active'] and gap['state'] == 'U'}
    return {'actions': actions, 'updates': updates, 'created_gaps': len(data['gaps']),
            'status': data['status']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    paths = sorted(args.run.glob('*/trajectory.json'))
    results = [audit(path) for path in paths]
    print(json.dumps({'trajectories': len(results), 'actions': sum(x['actions'] for x in results),
                      'updates': sum(x['updates'] for x in results),
                      'status_counts': {status: sum(x['status'] == status for x in results)
                                        for status in sorted({x['status'] for x in results})}},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
