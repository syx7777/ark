#!/bin/bash
#SBATCH --account=zitnik_mz189                      # associated Slurm account
#SBATCH --job-name=benchmark_stark_mag_test      # assign job name
#SBATCH --ntasks-per-node=1                         # number of tasks per node
#SBATCH --cpus-per-task 16                          # request cores
#SBATCH -t 2-00:00                                  # runtime in D-HH:MM format
#SBATCH -p medium	                                # partition to run in
#SBATCH --mem=64G                                   # memory for all cores
#SBATCH -o /n/data1/hms/dbmi/zitnik/lab/users/jop1090/graph-reasoning-agents-refactor/benchmarks/stark/logs/benchmark_stark_mag_test_%j.out   # file to which STDOUT will be written, including job ID (%j)
#SBATCH -e /n/data1/hms/dbmi/zitnik/lab/users/jop1090/graph-reasoning-agents-refactor/benchmarks/stark/logs/benchmark_stark_mag_test_%j.err   # file to which STDERR will be written, including job ID (%j)
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jtpolonuer@gmail.com

export GRAPH_AGENTS_DIR="/n/data1/hms/dbmi/zitnik/lab/users/jop1090/graph-reasoning-agents-refactor"
cd "${GRAPH_AGENTS_DIR}"
source "${GRAPH_AGENTS_DIR}/.venv/bin/activate"
cd "${GRAPH_AGENTS_DIR}/benchmarks/stark"


python main.py --graph_name mag --split test --number_of_agents 3