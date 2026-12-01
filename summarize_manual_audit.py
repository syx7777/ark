#!/usr/bin/env python3
"""Summarize paired human labels; blank or disputed judgments stay out of denominators."""

import argparse
import csv
import json
from pathlib import Path


def summarize(rows):
    result = {}
    for dataset in ('prime', 'amazon', 'all'):
        group = [row for row in rows if dataset == 'all' or row['dataset'] == dataset]
        coverage = [row for row in group if row['denominator'] and row['baseline_support']
                    and row['egde_support']]
        def mean_fraction(method):
            return sum(int(row[f'{method}_support']) / int(row['denominator'])
                       for row in coverage) / len(coverage) if coverage else None
        item = {'constraint_coverage': {'n': len(coverage),
                'baseline': mean_fraction('baseline'), 'egde': mean_fraction('egde')}}
        for name in ('premature', 'partial'):
            item[name] = {}
            for method in ('baseline', 'egde'):
                judged = [row for row in group if row[f'{method}_{name}'] in ('yes', 'no')]
                item[name][method] = {'n': len(judged),
                                      'yes': sum(row[f'{method}_{name}'] == 'yes'
                                                 for row in judged)}
            item[name]['paired_n'] = sum(row[f'baseline_{name}'] in ('yes', 'no')
                                          and row[f'egde_{name}'] in ('yes', 'no') for row in group)
        result[dataset] = item
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('labels', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.labels.open(encoding='utf-8-sig', newline='') as stream:
        result = summarize(list(csv.DictReader(stream)))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
