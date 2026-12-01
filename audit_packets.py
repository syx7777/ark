#!/usr/bin/env python3
"""Render paired, observable tool evidence for independent manual review."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def baseline(path):
    data = read(path)
    calls = {call['id']: call['function']
             for message in data['message_history']
             for call in message.get('tool_calls', [])}
    lines = [f"Baseline final: {data['pred']} ({data['status']})"]
    for message in data['message_history']:
        if message['role'] != 'tool':
            continue
        call = calls.get(message.get('tool_call_id'), {})
        lines.append(f"### {call.get('name', '?')} {call.get('arguments', '')}\n\n"
                     f"```text\n{message['content']}\n```")
    return '\n\n'.join(lines)


def egde(path):
    data = read(path)
    lines = [f"EGDE final: {data['pred']} ({data['status']})"]
    for turn in data['trace']:
        if 'decision' not in turn:
            lines.append(f"### Round {turn['step']}: invalid decision\n\n{turn['error']}")
            continue
        d = turn['decision']; a = d['action']
        lines.append(f"### Round {turn['step']}: gap {d['selected_gap_id']} → "
                     f"{a['tool']} {json.dumps(a['arguments'], ensure_ascii=False)}\n\n"
                     f"Expected: {d['expected_evidence']}\n\n"
                     f"```text\n{turn['observation']}\n```")
    return '\n\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ids', type=Path, required=True)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--egde-root', type=Path)
    parser.add_argument('--only-completed', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ids = read(args.ids)
    for dataset, numbers in ids.items():
        baseline_dir = args.baseline_root / ('20261130-1440_prime' if dataset == 'prime'
                                              else '20261130-1516_amazon')
        sample = {row['id']: row for row in read(baseline_dir / 'sample.json')}
        for number in numbers:
            egde_path = args.egde_root / dataset / str(number) / 'trajectory.json' if args.egde_root else None
            if egde_path and args.only_completed and not egde_path.exists():
                continue
            row = sample[number]
            sections = [f"# {dataset.upper()} {number}",
                        f"Question: {row['question']}",
                        f"Gold IDs: {row['gold']}",
                        baseline(baseline_dir / str(number) / 'trajectory.json')]
            if args.egde_root:
                sections.append(egde(egde_path))
            (args.out / f'{dataset}_{number}.md').write_text('\n\n'.join(sections),
                                                              encoding='utf-8')
    print(f'Wrote {len(list(args.out.glob("*.md")))} audit packets to {args.out}')


if __name__ == '__main__': main()
