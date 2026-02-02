#!/bin/bash
#SBATCH --account=kempner_mzitnik_lab               # associated Slurm account
#SBATCH --job-name=amazon_test_Qwen3-8B-graphagent-600-reject              # assign job name
#SBATCH --ntasks-per-node=1                         # number of tasks per node
#SBATCH -c 16                                       # request cores
#SBATCH -t 0-03:00                                  # runtime in D-HH:MM format
#SBATCH -p kempner_h100                                  # partition to run in
#SBATCH --mem=50G                                   # memory for all cores
#SBATCH --gres=gpu:1                                # number of GPUs
#SBATCH -o /n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor/benchmarks/stark/logs/%j.out
#SBATCH -e /n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor/benchmarks/stark/logs/%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jtpolonuer@gmail.com

export PROJECT_DIR="/n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/.venv/bin/activate"
cd "benchmarks/stark"

MODEL_NAME="Qwen3-8B"
GRAPH_NAME="amazon"
MODEL_SUFFIX="graphagent-600-reject"

# Derived variables
FULL_MODEL_NAME="Qwen/${GRAPH_NAME}-${MODEL_NAME}-${MODEL_SUFFIX}"
VLLM_MODEL_PATH="data/finetuning/${GRAPH_NAME}/${MODEL_NAME}/${MODEL_SUFFIX}/merged"
LOG_DIR="${PROJECT_DIR}/benchmarks/stark/logs/${GRAPH_NAME}_test_${FULL_MODEL_NAME}"

mkdir -p "${LOG_DIR}"

# Find an available port (use SLURM_JOB_ID if available, otherwise find a free port)
if [ -n "${SLURM_JOB_ID}" ]; then
  # Use SLURM_JOB_ID to generate a unique port in the range 8000-8999
  VLLM_PORT=$((8000 + (SLURM_JOB_ID % 1000)))
else
  # Find a free port starting from 8000
  VLLM_PORT=8000
  while lsof -Pi :${VLLM_PORT} -sTCP:LISTEN -t >/dev/null 2>&1; do
    VLLM_PORT=$((VLLM_PORT + 1))
  done
fi

export VLLM_PORT

echo "Starting vLLM server on port ${VLLM_PORT}"

nohup python -m vllm.entrypoints.openai.api_server \
  --model "${VLLM_MODEL_PATH}" \
  --served-model-name "${FULL_MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${VLLM_PORT}" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  > "${LOG_DIR}/vllm_server.log" 2>&1 &
echo $! > "${LOG_DIR}/vllm_server.pid"

echo "Waiting for VLLM server to start..."

MAX_RETRIES=120   # total wait time: 120 * 5s = 10 minutes
SLEEP_BETWEEN=5
SERVER_READY=0

for i in $(seq 1 $MAX_RETRIES); do
  if curl -s "http://127.0.0.1:${VLLM_PORT}/v1/models" > /dev/null 2>&1; then
    # Verify the server is serving the correct model
    MODEL_CHECK=$(curl -s "http://127.0.0.1:${VLLM_PORT}/v1/models" | grep -o "\"id\":\"[^\"]*\"" | head -1 | cut -d'"' -f4)
    if [ "$MODEL_CHECK" = "${FULL_MODEL_NAME}" ]; then
      echo "VLLM server is up and serving the correct model: ${FULL_MODEL_NAME}"
      SERVER_READY=1
      break
    else
      echo "WARNING: VLLM server is up but serving wrong model: ${MODEL_CHECK} (expected: ${FULL_MODEL_NAME})"
      echo "This may indicate a port conflict. Waiting for correct server to start..."
    fi
  fi
  echo "Waiting for VLLM server... (attempt $i/$MAX_RETRIES)"
  sleep $SLEEP_BETWEEN
done

if [ "$SERVER_READY" -ne 1 ]; then
  echo "VLLM server did not become ready with correct model in time. Exiting."
  echo "Check if another vLLM server is running on port ${VLLM_PORT}:"
  lsof -i :${VLLM_PORT} || true
  exit 1
fi

MAIN_ARGS=(
  --graph_name "${GRAPH_NAME}"
  --split test
  --number_of_agents 3
  --model_name "${FULL_MODEL_NAME}"
)

python -u main.py "${MAIN_ARGS[@]}" > "${LOG_DIR}/main.log" 2>&1