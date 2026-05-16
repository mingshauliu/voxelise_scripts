#!/bin/bash
#SBATCH -J tng300fd_knn
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /mnt/home/mliu1/voxelise_clean/logs/%x_%A_%a.out
#SBATCH -e /mnt/home/mliu1/voxelise_clean/logs/%x_%A_%a.err
#SBATCH --array=0-215%16

module load python
source /mnt/home/mliu1/env/bin/activate
cd /mnt/home/mliu1/voxelise_clean

python scripts/voxelize_tng300_knn_subcube_gas.py --subcube_idx "$SLURM_ARRAY_TASK_ID" "$@"
