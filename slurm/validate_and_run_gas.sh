#!/bin/bash
#SBATCH -J validate_dm_then_gas
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 30:00
#SBATCH -o /mnt/home/mliu1/voxelise_clean/logs/%x_%j.out
#SBATCH -e /mnt/home/mliu1/voxelise_clean/logs/%x_%j.err

# Submitted with --dependency=afterok:<merge_jobid>. Validates DM kNN output,
# then (if OK) launches the gas subcube pipeline.

set -u
module load python
source /mnt/home/mliu1/env/bin/activate
cd /mnt/home/mliu1/voxelise_clean

echo "[$(date)] validating DM kNN output"
python scripts/validate_dm_kNN.py
rc=$?
if [ $rc -ne 0 ]; then
  echo "[$(date)] DM kNN validation FAILED (rc=$rc); not launching gas pipeline"
  exit $rc
fi

echo "[$(date)] DM kNN validation OK; launching gas pipeline"
bash slurm/tng300_field_subcube_pipeline.sh
echo "[$(date)] gas pipeline submitted"
