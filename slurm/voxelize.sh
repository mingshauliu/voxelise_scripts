#!/bin/bash
#SBATCH -J voxelize
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH -t 2-00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Generic SLURM wrapper. Set MODE / SIM / SUITE / etc via --export or sbatch args.
#
# Examples:
#   sbatch --job-name=TNG50_128_hydro slurm/voxelize.sh \
#          hydro --sim IllustrisTNG_extras --suite SB35 --snapnum 90 --grid 128 \
#          --root_out /mnt/home/mliu1/ceph/CAMELS-L50n512_128
#
#   sbatch --job-name=TNG50_ne slurm/voxelize.sh \
#          ne --sim IllustrisTNG_extras --suite SB35 --snapnum 90 --grid 256 \
#          --root_out /mnt/home/mliu1/ceph/CAMELS-L50n256 --start 0 --end 500
#
#   sbatch --job-name=Nbody25 slurm/voxelize.sh \
#          nbody --sim IllustrisTNG_DM --suite LH --snapnum 90 --grid 128 \
#          --root_out /mnt/home/mliu1/ceph/CAMELS-L25n256

module load python
source /mnt/home/mliu1/env/bin/activate

echo "Node: $(hostname)"
echo "Date: $(date)"
free -h

cd /mnt/home/mliu1/voxelise_clean
mkdir -p logs

MODE="$1"; shift
case "$MODE" in
    hydro)       python scripts/voxelize_hydro.py "$@" ;;
    ne)          python scripts/voxelize_ne.py    "$@" ;;
    nbody)       python scripts/voxelize_nbody.py "$@" ;;
    tng300dark)  python scripts/voxelize_tng300dark.py "$@" ;;
    tng300field) python scripts/voxelize_tng300field_gas.py "$@" ;;
    *) echo "Usage: $0 {hydro|ne|nbody|tng300dark|tng300field} [args...]"; exit 1 ;;
esac

echo "Done: $(date)"
