#!/bin/bash
# Submit gas stage -> array(216) -> merge with afterok dependencies.
set -eu

DIR=/mnt/home/mliu1/voxelise_clean/slurm
chmod +x $DIR/tng300_field_subcube_*.sh

S=$(sbatch --parsable "$DIR/tng300_field_subcube_stage.sh")
echo "gas stage:  $S"

A=$(sbatch --parsable --dependency=afterok:$S "$DIR/tng300_field_subcube_worker.sh")
echo "gas array:  $A"

M=$(sbatch --parsable --dependency=afterok:$A "$DIR/tng300_field_subcube_merge.sh")
echo "gas merge:  $M"

echo ""
echo "logs in /mnt/home/mliu1/voxelise_clean/logs/"
