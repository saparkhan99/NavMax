#!/usr/bin/env bash
# Official CPU reference EPDMS (NAVSIM pdm_score + two-frame EC) of a trajectory file, sharded over processes.
#   tools/score_trajectories_cpu.sh <trajectories.npz> [shards=48]
# Environment: NAVMAX_METRIC_CACHE (NAVSIM metric cache of the split, required), OPENSCENE_DATA_ROOT, NUPLAN_MAPS_ROOT,
# PYTHON (default: python), PYTHONPATH must make the NAVSIM devkit (`navsim`) importable.
# Writes <npz without .npz>_epdms.{shard*.pkl,csv,log}; both aggregates (EPDMS*, corrected EPDMS) are at the end of the log.
set -euo pipefail
NPZ=$1
SHARDS=${2:-48}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
: "${NAVMAX_METRIC_CACHE:?set NAVMAX_METRIC_CACHE to the NAVSIM metric cache directory}"
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH} CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=${NPZ%.npz}_epdms
LOG=$OUT.log
: > "$LOG"
for s in $(seq 0 $((SHARDS - 1))); do
  $PY "$ROOT/tools/score_trajectories_cpu.py" --trajectories "$NPZ" --out "$OUT" --metric-cache "$NAVMAX_METRIC_CACHE" \
    --shard "$s" --num-shards "$SHARDS" >> "$OUT.shard$s.log" 2>&1 &
done
wait
grep -h "skip\|wrote" "$OUT".shard*.log >> "$LOG" || true
$PY "$ROOT/tools/score_trajectories_cpu.py" --trajectories "$NPZ" --out "$OUT" --aggregate-only >> "$LOG" 2>&1
rm -f "$OUT".shard*.log
tail -20 "$LOG"
