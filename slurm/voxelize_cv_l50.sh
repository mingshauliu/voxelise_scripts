#!/bin/bash
#SBATCH -J voxelize_cv_l50
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH -t 1-00:00
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err
#SBATCH --array=0-26
#
# Voxelize the IllustrisTNG L50n512 CV suite (27 fixed-cosmology realizations,
# CV_0..26) at 128^3, z=0 (snap 090), for the upscaling L300 validation L50-CV band.
#
# One array task per CV realization -> ONLY Nbody (DM density) + Mgas.
#   nbody: --sim IllustrisTNG_DM_L50 --no_velocity  (single-file snap_090.hdf5)
#   gas  : --sim IllustrisTNG_L50 --mgas_only       (16-chunk snapdir_090/snapshot_090.{c}.hdf5)
#
# Inputs : /mnt/home/camels/ceph/Sims/{IllustrisTNG_DM,IllustrisTNG}/L50n512/CV/CV_i
# Outputs (consistent w/ upscaling CAMELS-L50n512_128, same {field}_{grid}_{ii}_z naming):
#   nbody dir = spec.name -> .../CAMELS-L50n512_128/IllustrisTNG_DM/Nbody_128_CV_i_z=0.0.npy
#   gas dir   = --sim key -> .../CAMELS-L50n512_128/IllustrisTNG_L50/Mgas_128_CV_i_z=0.0.npy
#
# Submit (USER — FI policy):  sbatch slurm/voxelize_cv_l50.sh
# skip-existing is ON by default -> safe to resubmit; fills only missing cubes.

module load python
source /mnt/home/mliu1/env/bin/activate

echo "Node: $(hostname)"
echo "Date: $(date)"
echo "CV realization index: ${SLURM_ARRAY_TASK_ID}"
free -h

cd /mnt/home/mliu1/voxelise_clean
mkdir -p logs

ROOT=/mnt/home/camels/ceph/Sims
ROOT_OUT=/mnt/home/mliu1/ceph/CAMELS-L50n512_128
SNAP=90
GRID=128
i=${SLURM_ARRAY_TASK_ID}

echo "=== N-body (IllustrisTNG_DM_L50, Nbody only) CV_${i} ==="
python scripts/voxelize_nbody.py \
    --sim IllustrisTNG_DM_L50 --suite CV --snapnum ${SNAP} --grid ${GRID} \
    --root ${ROOT} --root_out ${ROOT_OUT} \
    --start ${i} --end $((i + 1)) --no_velocity

echo "=== Gas (IllustrisTNG_L50, Mgas only) CV_${i} ==="
python scripts/voxelize_hydro.py \
    --sim IllustrisTNG_L50 --suite CV --snapnum ${SNAP} --grid ${GRID} \
    --root ${ROOT} --root_out ${ROOT_OUT} \
    --start ${i} --end $((i + 1)) --mgas_only

echo "Done: $(date)"
