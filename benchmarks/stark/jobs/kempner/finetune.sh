#!/bin/bash
#SBATCH --account=kempner_mzitnik_lab        # associated Slurm account
#SBATCH --job-name=finetune_mag_8B_600_reject_false          # assign job name
#SBATCH --ntasks-per-node=1                 # number of tasks per node
#SBATCH -c 16                               # request cores
#SBATCH -t 2-00:00                          # runtime in D-HH:MM format
#SBATCH -p kempner_h100                     # partition to run in
#SBATCH --mem=50G                           # memory for all cores
#SBATCH --gres=gpu:1                        # number of GPUs
#SBATCH -o /n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor/benchmarks/stark/logs/finetune_mag_8B_600_reject_false%j.out
#SBATCH -e /n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor/benchmarks/stark/logs/finetune_mag_8B_600_reject_false%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jtpolonuer@gmail.com

export PROJECT_DIR="/n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor"
cd "${PROJECT_DIR}"
source "${PROJECT_DIR}/.venv/bin/activate"
cd "benchmarks/stark"

python finetune.py \
    --graph_name mag \
    --model_name Qwen/Qwen3-8B \
    --train_queries_limit 600 \
    --val_queries_limit 200 \
    --rejection_sampling false
