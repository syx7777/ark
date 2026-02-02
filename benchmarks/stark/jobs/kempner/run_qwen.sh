#!/bin/bash
#SBATCH --account=kempner_mzitnik_lab               # associated Slurm account
#SBATCH --job-name=train_all_graphs_Qwen3-32B        # assign job name
#SBATCH --ntasks-per-node=1                         # number of tasks per node
#SBATCH -c 16                                       # request cores
#SBATCH -t 0-03:00                                  # runtime in D-HH:MM format
#SBATCH -p kempner_h100                                  # partition to run in
#SBATCH --mem=64G                                   # memory for all cores
#SBATCH --gres=gpu:1                                # number of GPUs
#SBATCH -o /n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor/benchmarks/stark/logs/%j.out
#SBATCH -e /n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor/benchmarks/stark/logs/%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jtpolonuer@gmail.com

export PROJECT_DIR="/n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/.venv/bin/activate"
cd "benchmarks/stark"

MODEL_NAME="Qwen3-32B"

VLLM_MODEL_PATH="Qwen/${MODEL_NAME}"
SERVED_MODEL_NAME="${VLLM_MODEL_PATH}"
PY_MODEL_NAME="${VLLM_MODEL_PATH}"
RUN_SUFFIX="base"

LOG_DIR="${PROJECT_DIR}/benchmarks/stark/logs/train_all_graphs_${MODEL_NAME}_${RUN_SUFFIX}"

mkdir -p "${LOG_DIR}"

# Only apply memory utilization settings for 32B models
if [[ "${MODEL_NAME}" == *"32B"* ]]; then
  nohup python -m vllm.entrypoints.openai.api_server \
    --model "${VLLM_MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host 0.0.0.0 \
    --port 8000 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --reasoning-parser qwen3 \
    --gpu-memory-utilization 0.95 \
    --max-model-len 32768 \
    > "${LOG_DIR}/vllm_server.log" 2>&1 &
else
  nohup python -m vllm.entrypoints.openai.api_server \
    --model "${VLLM_MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host 0.0.0.0 \
    --port 8000 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --reasoning-parser qwen3 \
    > "${LOG_DIR}/vllm_server.log" 2>&1 &
fi
echo $! > "${LOG_DIR}/vllm_server.pid"

echo "Waiting for VLLM server to start..."

MAX_RETRIES=120   # total wait time: 120 * 5s = 10 minutes
SLEEP_BETWEEN=5
SERVER_READY=0

for i in $(seq 1 $MAX_RETRIES); do
  if curl -s "http://127.0.0.1:8000/v1/models" > /dev/null 2>&1; then
    echo "VLLM server is up."
    SERVER_READY=1
    break
  fi
  echo "Waiting for VLLM server... (attempt $i/$MAX_RETRIES)"
  sleep $SLEEP_BETWEEN
done

if [[ "$SERVER_READY" -ne 1 ]]; then
  echo "VLLM server did not become ready in time. Exiting."
  exit 1
fi

python -u main.py --graph_name prime --split train --number_of_agents 3 --model_name "${PY_MODEL_NAME}" > "${LOG_DIR}/prime.log" 2>&1 &
echo $! > "${LOG_DIR}/prime.pid"

python -u main.py --graph_name amazon --split train --number_of_agents 3 --model_name "${PY_MODEL_NAME}" > "${LOG_DIR}/amazon.log" 2>&1 &
echo $! > "${LOG_DIR}/amazon.pid"

python -u main.py --graph_name mag --split train --number_of_agents 3 --model_name "${PY_MODEL_NAME}" > "${LOG_DIR}/mag.log" 2>&1 &
echo $! > "${LOG_DIR}/mag.pid"

wait