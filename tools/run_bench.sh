#!/usr/bin/env bash
# The NavMax speed table: ms per scene to simulate and score K candidates per scene (K = 128, 512, 705, 1024; logged
# agents, no EC, scoring only, records preloaded) on
#   - the CPU: NAVSIM's own PDMSimulator + PDMScorer, 64 worker processes          (bench.py sweep --backend cpu)
#   - 1 GPU, every map edge tested per point (no banded kernel)                      (bench.py sweep --no-fast)
#   - 1 GPU, banded map kernel                                                       (bench.py sweep)
#   - 4 GPUs, 4 x 256 scenes concurrently                                            (4 x bench.py sweep --skip)
# Runs the jobs one at a time (clean timings; nothing else should use the GPUs or the CPU meanwhile), appends every
# JSON line to $OUT/bench.log and prints the table at the end.
#
#   NAVMAX_BENCH_POOL=pool.npz NAVMAX_METRIC_CACHE=<navtest metric cache> NAVMAX_RECORDS=<navtest records> \
#       tools/run_bench.sh [out_dir=bench_out]
# Optional: SCENES (default 256 per job), SIZES (default 128,512,705,1024), CPU_WORKERS (64), GPUS (4), PYTHON.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${1:-bench_out}; mkdir -p "$OUT"; LOG=$OUT/bench.log
PY=${PYTHON:-python}
SCENES=${SCENES:-256}; SIZES=${SIZES:-128,512,705,1024}; CPU_WORKERS=${CPU_WORKERS:-64}; GPUS=${GPUS:-4}
: "${NAVMAX_BENCH_POOL:?}" "${NAVMAX_METRIC_CACHE:?}" "${NAVMAX_RECORDS:?}"
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
B="$PY $ROOT/tools/bench.py"
tag() { sed -u "s/^{/{\"job\": \"$1\", /"; }
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "1 GPU, banded map kernel"
CUDA_VISIBLE_DEVICES=0 $B sweep --backend gpu --n "$SCENES" --score-chunk 1 --sizes "$SIZES" 2>&1 \
  | grep --line-buffered -E '^\{|Error|Traceback' | tag gpu1 | tee -a "$LOG"
say "1 GPU, all edges"
CUDA_VISIBLE_DEVICES=0 $B sweep --backend gpu --no-fast --n "$SCENES" --score-chunk 1 --sizes "$SIZES" 2>&1 \
  | grep --line-buffered -E '^\{|Error|Traceback' | tag gpu1_all_edges | tee -a "$LOG"
say "$GPUS GPUs x $SCENES scenes, concurrently"
for g in $(seq 0 $((GPUS - 1))); do
  CUDA_VISIBLE_DEVICES=$g $B sweep --backend gpu --n "$SCENES" --skip $((SCENES * g)) --score-chunk 1 --sizes "$SIZES" \
    > "$OUT/gpus_$g.log" 2>&1 &
done
wait
for g in $(seq 0 $((GPUS - 1))); do grep -E '^\{|Error|Traceback' "$OUT/gpus_$g.log" | tag "gpus${GPUS}_$g" | tee -a "$LOG"; done
say "CPU, $CPU_WORKERS workers"
CUDA_VISIBLE_DEVICES="" $B sweep --backend cpu --n "$SCENES" --workers "$CPU_WORKERS" --sizes "$SIZES" 2>&1 \
  | grep --line-buffered '^{' | tag cpu | tee -a "$LOG"

# ms per scene; several concurrent GPUs: the slowest shard's time over all their scenes
$PY - "$LOG" "$GPUS" <<'PY'
import json, sys
from collections import defaultdict
rows = [json.loads(l[l.index("{"):]) for l in open(sys.argv[1]) if "{" in l and '"sweep"' in l]
gpus = int(sys.argv[2])
table = defaultdict(dict)
multi = defaultdict(lambda: [0.0, 0])
for r in rows:
    job, k = r["job"], r["per_scene"]
    if job.startswith(f"gpus{gpus}_"):
        m = multi[k]; m[0] = max(m[0], r["seconds"]); m[1] += r["scenes"]
    else:
        table[job][k] = 1000 * r["seconds"] / r["scenes"]
for k, (seconds, scenes) in multi.items():
    table[f"{gpus} GPUs"][k] = 1000 * seconds / scenes
sizes = sorted({k for v in table.values() for k in v})
names = {"cpu": "CPU", "gpu1_all_edges": "1 GPU, all edges", "gpu1": "1 GPU"}
print("ms per scene".ljust(20) + "".join(f"{k:>8d}" for k in sizes))
for job in ("cpu", "gpu1_all_edges", "gpu1", f"{gpus} GPUs"):
    if job in table:
        print(names.get(job, job).ljust(20) + "".join(f"{table[job].get(k, float('nan')):8.0f}" for k in sizes))
PY
