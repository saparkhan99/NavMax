#!/usr/bin/env bash
# NavMax GPU EPDMS of a trajectory file: one `score` shard per GPU, then `merge` (two-frame EC, EPDMS*, corrected EPDMS).
#   tools/score_trajectories.sh <trajectories.npz> [gpus=4]
# Environment: NAVMAX_RECORDS (tensor records of the split, required), PYTHON (default: python); PYTHONPATH must make
# the NAVSIM devkit (`navsim`) importable. Optional: BATCH_SIZE (64), SCORE_SCENE_BATCH_SIZE (64).
# Writes <npz without .npz>_navmax/{stage_*.pkl,stage_*.log,epdms.csv,merge.log}.
set -euo pipefail
NPZ=$1
GPUS=${2:-4}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
: "${NAVMAX_RECORDS:?set NAVMAX_RECORDS to the tensor record directory of the split}"
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=${NPZ%.npz}_navmax
mkdir -p "$OUT"
start=$(date +%s)
pids=()
for shard in $(seq 0 $((GPUS - 1))); do
  CUDA_VISIBLE_DEVICES=$shard $PY -u "$ROOT/tools/score_trajectories.py" score --trajectories "$NPZ" \
    --records "$NAVMAX_RECORDS" --stage-output "$OUT/stage_${shard}.pkl" --device cuda \
    --batch-size "${BATCH_SIZE:-64}" --score-scene-batch-size "${SCORE_SCENE_BATCH_SIZE:-64}" \
    --shard "$shard" --num-shards "$GPUS" > "$OUT/stage_${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [[ "$failed" -ne 0 ]]; then
  echo "one or more shards failed; inspect $OUT/stage_*.log" >&2
  exit 1
fi
CUDA_VISIBLE_DEVICES=0 $PY "$ROOT/tools/score_trajectories.py" merge --stages "$OUT/stage_*.pkl" \
  --output "$OUT/epdms.csv" --device cuda | tee "$OUT/merge.log"
echo "simulation + scoring + EC: $(( $(date +%s) - start )) s" | tee -a "$OUT/merge.log"
