#!/usr/bin/env bash
set -euo pipefail
source /graph/suyongxin/miniconda3/etc/profile.d/conda.sh
conda activate graphcot
ROOT=/graph/suyongxin/GraphWit-method-eval/experiments/Exp2_EGDE
PY=/data1/home/suyongxin/ark-repro-data/venv/bin/python
DATASET="$1"
STAMP="$(date +%Y%m%d-%H%M%S)"
RUN="$ROOT/runs/${STAMP}_${DATASET}-smoke"
mkdir "$RUN"
cp "$0" "$RUN/cmd.sh"
cp /graph/suyongxin/ark-egde/egde.py "$RUN/egde.py"
$PY --version > "$RUN/env.txt"
git -C /graph/suyongxin/ark-egde rev-parse HEAD >> "$RUN/env.txt"
sha256sum /graph/suyongxin/ark-egde/egde.py >> "$RUN/env.txt"
if [[ "$DATASET" == prime ]]; then
  GRAPH=/data1/home/suyongxin/ark-repro-data/graphs/prime
else
  GRAPH=/data1/home/suyongxin/ark-discovery-amazon/data/graphs/amazon
fi
$PY /graph/suyongxin/ark-egde/egde.py \
  --dataset "$DATASET" --graph "$GRAPH" \
  --sample "$ROOT/scripts/${DATASET}_smoke_sample.json" \
  --run "$RUN/output" --max-steps 12 > "$RUN/stdout.log" 2>&1
echo "$RUN"
