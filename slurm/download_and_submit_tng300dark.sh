#!/bin/bash
#SBATCH -J dl_TNG300DK
#SBATCH -p gen
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -t 12:00:00
#SBATCH -o /mnt/home/mliu1/voxelise_clean/logs/%x_%j.out
#SBATCH -e /mnt/home/mliu1/voxelise_clean/logs/%x_%j.err

# Slurm-hosted downloader + submitter for TNG300-1-Dark snap 99.
# 1) scan chunks 0..74 against THRESHOLD; build list of chunks below it
# 2) wget each missing/partial chunk via the TNG API (sequential)
# 3) verify all 75 chunks >= THRESHOLD
# 4) sbatch the kNN voxelize job

set -u
ROOT=/mnt/ceph/users/mliu1/TNG300-DARK
THRESHOLD=12000000000
API_KEY=806f6e0ab3c45c4d4d0f140dab2d72d0
URL_PREFIX="https://www.tng-project.org/api/TNG300-1-Dark/files/snapshot-99"
NUM_CHUNKS=75
WGET_LOG=$ROOT/wget_dl_${SLURM_JOB_ID:-local}.log

cd "$ROOT" || { echo "cannot cd $ROOT"; exit 1; }

scan() {
  # echoes space-separated list of chunk indices below threshold (or absent)
  local out=()
  for i in $(seq 0 $((NUM_CHUNKS - 1))); do
    local f="snap_099.$i.hdf5"
    if [ ! -f "$f" ]; then
      out+=("$i")
    elif [ "$(stat -c %s "$f")" -lt "$THRESHOLD" ]; then
      out+=("$i")
    fi
  done
  echo "${out[@]}"
}

echo "[$(date)] scanning $ROOT (threshold=$THRESHOLD)"
NEEDS=( $(scan) )
if [ ${#NEEDS[@]} -eq 0 ]; then
  echo "[$(date)] all $NUM_CHUNKS chunks already complete; skip download phase"
else
  echo "[$(date)] need to (re)download ${#NEEDS[@]} chunk(s): ${NEEDS[*]}"
  for c in "${NEEDS[@]}"; do
    f="snap_099.$c.hdf5"
    if [ -f "$f" ]; then
      echo "[$(date)] removing partial $f ($(stat -c %s "$f") bytes)"
      rm -f "$f"
    fi
    echo "[$(date)] wget chunk $c"
    wget -nv --content-disposition \
         --header="API-Key: $API_KEY" \
         "$URL_PREFIX/$c.hdf5" \
         >> "$WGET_LOG" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "[$(date)] wget chunk $c failed (rc=$rc); abort"
      exit 3
    fi
    sz=$(stat -c %s "$f" 2>/dev/null || echo 0)
    echo "[$(date)] chunk $c done: $sz bytes"
    if [ "$sz" -lt "$THRESHOLD" ]; then
      echo "[$(date)] chunk $c size $sz still below threshold; abort"
      exit 4
    fi
  done
fi

echo "[$(date)] re-validating all $NUM_CHUNKS chunks"
REMAIN=( $(scan) )
if [ ${#REMAIN[@]} -ne 0 ]; then
  echo "[$(date)] still incomplete: ${REMAIN[*]}; aborting"
  exit 5
fi
echo "[$(date)] all chunks >= $THRESHOLD"

JOB=$(sbatch --parsable --job-name=TNG300DK_768 \
  --mem=900G \
  /mnt/home/mliu1/voxelise_clean/slurm/voxelize.sh tng300dark \
  --root /mnt/home/mliu1/ceph/TNG300-DARK \
  --snapnum 99 --grid 768 --num_chunks 75 \
  --algo kNN --require_complete)
echo "[$(date)] submitted kNN job: $JOB"
