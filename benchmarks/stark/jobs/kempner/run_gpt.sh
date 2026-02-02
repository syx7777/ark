#!/bin/bash
#SBATCH --account=kempner_mzitnik_lab               # associated Slurm account
#SBATCH --job-name=train_all_graphs              # assign job name
#SBATCH --ntasks-per-node=1                         # number of tasks per node
#SBATCH -c 16                                       # request cores
#SBATCH -t 1-00:00                                  # runtime in D-HH:MM format
#SBATCH -p kempner                                  # partition to run in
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

LOG_DIR="${PROJECT_DIR}/benchmarks/stark/logs/train_all_graphs"
mkdir -p "${LOG_DIR}"

python -u main.py --graph prime --split train > "${LOG_DIR}/prime.log" 2>&1 &
echo $! > "${LOG_DIR}/prime.pid"

python -u main.py --graph amazon --split train > "${LOG_DIR}/amazon.log" 2>&1 &
echo $! > "${LOG_DIR}/amazon.pid"

python main.py --graph mag --split train > "${LOG_DIR}/mag.log" 2>&1 &
echo $! > "${LOG_DIR}/mag.pid"

wait