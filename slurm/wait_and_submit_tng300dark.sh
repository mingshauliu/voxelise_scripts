#!/bin/bash
#SBATCH -J wait_TNG300DK
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH -t 1-00:00
#SBATCH -o /mnt/home/mliu1/voxelise_clean/logs/%x_%j.out
#SBATCH -e /mnt/home/mliu1/voxelise_clean/logs/%x_%j.err

# Watcher: poll specified chunks; once all >= threshold and stable, submit kNN job.

set -u
ROOT=/mnt/ceph/users/mliu1/TNG300-DARK
CHUNKS=(4 67)            # chunks currently being re-downloaded
THRESHOLD=12000000000    # ~12 GB; full chunks are 13.2-13.5 GB
POLL=60
STABLE_NEEDED=3

echo "[$(date)] watcher start, polling chunks: ${CHUNKS[*]}"

declare -A last
declare -A stable
for c in "${CHUNKS[@]}"; do last[$c]=0; stable[$c]=0; done

while true; do
  all_done=1
  for c in "${CHUNKS[@]}"; do
    f=$ROOT/snap_099.$c.hdf5
    if [ -f "$f" ]; then
      sz=$(stat -c %s "$f")
      if [ "$sz" -ge "$THRESHOLD" ]; then
        if [ "$sz" -eq "${last[$c]}" ]; then
          stable[$c]=$((${stable[$c]} + 1))
        else
          stable[$c]=0
        fi
      else
        stable[$c]=0
      fi
      last[$c]=$sz
      if [ "${stable[$c]}" -lt "$STABLE_NEEDED" ]; then
        all_done=0
      fi
      echo "[$(date)] chunk $c size=$sz stable=${stable[$c]}"
    else
      echo "[$(date)] chunk $c absent"
      all_done=0
    fi
  done
  if [ $all_done -eq 1 ]; then
    echo "[$(date)] all watched chunks complete and stable"
    break
  fi
  sleep "$POLL"
done

# Sanity: full validation across all 75 chunks
for i in $(seq 0 74); do
  f=$ROOT/snap_099.$i.hdf5
  if [ ! -f "$f" ] || [ "$(stat -c %s "$f")" -lt "$THRESHOLD" ]; then
    echo "[$(date)] chunk $i still incomplete; aborting submit"
    exit 2
  fi
done

JOB=$(sbatch --parsable --job-name=TNG300DK_768 \
  --mem=900G \
  /mnt/home/mliu1/voxelise_clean/slurm/voxelize.sh tng300dark \
  --root /mnt/home/mliu1/ceph/TNG300-DARK \
  --snapnum 99 --grid 768 --num_chunks 75 \
  --algo kNN --require_complete)
echo "[$(date)] submitted kNN job: $JOB"
