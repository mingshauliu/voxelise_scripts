#!/bin/bash
# Electron-density (ne) voxelisation for the latent_pipeline FM 2nd output channel.
# 3 suites x 1000 LH cubes; per-cube resumable. Voxelise then --stack.
#   sbatch voxelize_ne.sh IllustrisTNG 0 1000
#   sbatch voxelize_ne.sh Astrid       0 1000
#   sbatch voxelize_ne.sh SIMBA        0 1000
# VALIDATE FIRST (1 cube/suite): sbatch voxelize_ne.sh IllustrisTNG 0 1   etc.
#   -> check stdout ne range finite, log1p(ne).mean ~ -7 -> raw scale sane.
# After all per-cube files exist, assemble the stacked Grids_ne_{sim}:
#   python voxelize_ne.py --sim IllustrisTNG --stack \
#       --root_out /mnt/home/mliu1/ceph/CAMELS-L25n256/ne_percube
#   (repeat --sim Astrid / SIMBA)
#
#SBATCH -J ne_vox
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=100G
#SBATCH -t 1-00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --hint=multithread

module load python
source /mnt/home/mliu1/env/bin/activate
mkdir -p logs

SIM="${1:-IllustrisTNG}"
START="${2:-0}"
END="${3:-1000}"
ROOT_OUT=/mnt/home/mliu1/ceph/CAMELS-L25n256/ne_percube

echo "Node: $(hostname) | ne voxelise sim=$SIM [$START,$END)"
cd /mnt/home/mliu1/voxelise_clean/scripts
srun python -u voxelize_ne.py --sim "$SIM" --suite LH --snapnum 90 --grid 128 \
    --root_out "$ROOT_OUT" --start "$START" --end "$END" \
    --kNN_threads "$SLURM_CPUS_PER_TASK"
