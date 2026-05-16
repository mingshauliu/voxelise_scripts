#!/bin/bash
#SBATCH -J refetch_FD90
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH -t 4:00:00
#SBATCH -o /mnt/home/mliu1/voxelise_clean/logs/%x_%j.out
#SBATCH -e /mnt/home/mliu1/voxelise_clean/logs/%x_%j.err

set -u
F=/mnt/ceph/users/mliu1/TNG300-FIELD/snap_099.90.hdf5
THRESHOLD=7000000000

if [ -f "$F" ] && [ "$(stat -c %s "$F")" -ge "$THRESHOLD" ]; then
  echo "chunk 90 already complete ($(stat -c %s "$F") bytes); exit"
  exit 0
fi
echo "removing partial: $F ($(stat -c %s "$F" 2>/dev/null || echo 0) bytes)"
rm -f "$F"
cd /mnt/ceph/users/mliu1/TNG300-FIELD
wget -nv --content-disposition \
     --header="API-Key: 806f6e0ab3c45c4d4d0f140dab2d72d0" \
     "https://www.tng-project.org/api/TNG300-1/files/snapshot-99/90.hdf5"
rc=$?
sz=$(stat -c %s "$F" 2>/dev/null || echo 0)
echo "rc=$rc size=$sz"
[ "$rc" -eq 0 ] && [ "$sz" -ge "$THRESHOLD" ]
