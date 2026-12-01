"""Check that the paired evaluator reproduces E14's immutable baseline score."""

from pathlib import Path

from evaluate import baseline, read, score

ROOT = Path('/graph/suyongxin/GraphWit-method-eval/experiments/E14_ark_discovery/runs')
for run, expected in [('20261130-1440_prime', 0.2094),
                      ('20261130-1516_amazon', 0.4297)]:
    directory = ROOT / run
    rows = read(directory / 'sample.json')
    values = {row['id']: baseline(row, directory) for row in rows}
    measured = score(values, rows)
    print(run, measured)
    assert len(rows) == 200
    assert abs(measured['hit_at_1'] - expected) < 0.0001
