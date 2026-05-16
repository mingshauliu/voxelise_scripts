#!/bin/bash
# Submit stage -> array(216) -> merge with afterok dependencies.
# Run from login: bash tng300_subcube_pipeline.sh
set -eu

DIR=/mnt/home/mliu1/voxelise_clean/slurm
chmod +x $DIR/tng300_subcube_*.sh

S=$(sbatch --parsable "$DIR/tng300_subcube_stage.sh")
echo "stage:  $S"

A=$(sbatch --parsable --dependency=afterok:$S "$DIR/tng300_subcube_worker.sh")
echo "array:  $A"

M=$(sbatch --parsable --dependency=afterok:$A "$DIR/tng300_subcube_merge.sh")
echo "merge:  $M"

echo ""
echo "logs in /mnt/home/mliu1/voxelise_clean/logs/"
echo "watch: tail -F logs/tng300_stage_${S}.out logs/tng300_merge_${M}.out"
echo "array progress: ls /mnt/home/mliu1/ceph/TNG300-DARK/subcube_grids/ | wc -l"
