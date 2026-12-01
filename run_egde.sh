#!/usr/bin/env bash
set -euo pipefail
source /graph/suyongxin/miniconda3/etc/profile.d/conda.sh
conda activate graphcot
ROOT=/graph/suyongxin/GraphWit-method-eval/experiments/Exp2_EGDE
E14=/graph/suyongxin/GraphWit-method-eval/experiments/E14_ark_discovery
PY=/data1/home/suyongxin/ark-repro-data/venv/bin/python
DATASET="$1"
if [[ "$DATASET" == prime ]]; then
  GRAPH=/data1/home/suyongxin/ark-repro-data/graphs/prime
  SAMPLE="$E14/runs/20261130-1440_prime/sample.json"
else
  GRAPH=/data1/home/suyongxin/ark-discovery-amazon/data/graphs/amazon
  SAMPLE="$E14/runs/20261130-1516_amazon/sample.json"
fi
RUN="$ROOT/runs/$(date +%Y%m%d-%H%M%S)_${DATASET}-full"
mkdir "$RUN"
cp "$0" "$RUN/cmd.sh"
cp /graph/suyongxin/ark-egde/egde.py "$RUN/egde.py"
$PY --version > "$RUN/env.txt"
$PY -m pip freeze >> "$RUN/env.txt"
git -C /graph/suyongxin/ark-egde rev-parse HEAD >> "$RUN/env.txt"
sha256sum /graph/suyongxin/ark-egde/egde.py "$SAMPLE" >> "$RUN/env.txt"
$PY /graph/suyongxin/ark-egde/egde.py \
  --dataset "$DATASET" --graph "$GRAPH" --sample "$SAMPLE" \
  --run "$RUN/output" --workers 4 > "$RUN/stdout.log" 2>&1
echo "$RUN"
