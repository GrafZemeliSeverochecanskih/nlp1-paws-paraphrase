#!/bin/bash
#SBATCH --job-name=p3
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --time=08:00:00
#SBATCH --output=results/p3/slurm-%j.log

# Run from the repo root: sbatch scripts/p3_job.sh [14_run_p3.py arguments, e.g. --only lora lora+r32]
# Models and OOD sets must be downloaded beforehand (README, P3 pipeline): compute nodes have no internet.
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p results/p3
python scripts/14_run_p3.py "$@"
