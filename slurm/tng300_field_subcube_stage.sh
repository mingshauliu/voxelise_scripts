#!/bin/bash
#SBATCH -J tng300fd_stage
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 8:00:00
#SBATCH -o /mnt/home/mliu1/voxelise_clean/logs/%x_%j.out
#SBATCH -e /mnt/home/mliu1/voxelise_clean/logs/%x_%j.err

module load python
source /mnt/home/mliu1/env/bin/activate
cd /mnt/home/mliu1/voxelise_clean

python scripts/stage_tng300_subcube_gas.py "$@"
