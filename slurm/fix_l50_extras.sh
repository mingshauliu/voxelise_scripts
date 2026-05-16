#!/bin/bash
#SBATCH -J fix_TNG50_extras
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH -t 1-00:00
#SBATCH --array=0-15
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

set -euo pipefail
module load python
source /mnt/home/mliu1/env/bin/activate

cd /mnt/home/mliu1/voxelise_clean
mkdir -p logs

# Bad Mgas realizations: SB35_149..SB35_1023 (875 IDs). Split into 16 array chunks.
FIRST=149
LAST=1024   # exclusive
TOTAL=$((LAST - FIRST))               # 875
NCHUNKS=16
PER=$(( (TOTAL + NCHUNKS - 1) / NCHUNKS ))   # ceil = 55

START=$((FIRST + SLURM_ARRAY_TASK_ID * PER))
END=$((START + PER))
if [ "$END" -gt "$LAST" ]; then END=$LAST; fi

echo "Node: $(hostname)  Date: $(date)"
echo "Array task $SLURM_ARRAY_TASK_ID: SB35_{$START..$((END-1))}"
free -h

python scripts/fix_l50_extras.py --start "$START" --end "$END"

echo "Done: $(date)"
