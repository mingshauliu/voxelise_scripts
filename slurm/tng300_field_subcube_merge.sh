#!/bin/bash
#SBATCH -J tng300fd_merge
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /mnt/home/mliu1/voxelise_clean/logs/%x_%j.out
#SBATCH -e /mnt/home/mliu1/voxelise_clean/logs/%x_%j.err

module load python
source /mnt/home/mliu1/env/bin/activate
cd /mnt/home/mliu1/voxelise_clean

python scripts/merge_tng300_subcube.py \
    --in_dir /mnt/home/mliu1/ceph/TNG300-FIELD/subcube_grids_gas \
    --out /mnt/home/mliu1/ceph/TNG300-FIELD/Mgas_768_TNG300-1_z=0.0_kNN.npy \
    "$@"
