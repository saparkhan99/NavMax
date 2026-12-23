# Speed

The table gives ms per scene to simulate and score K candidate trajectories, with logged agents and no EC. Records are preloaded, so the time covers scoring only. Lower is better.

| ms per scene (K candidates) | 128 | 512 | 705 | 1024 |
|---|---:|---:|---:|---:|
| CPU, 64 cores (NAVSIM's own code) | 38 | 137 | 303 | 417 |
| 1 GPU, all map edges per point | 106 | 348 | 447 | 630 |
| 1 GPU (banded map test) | 42 | 77 | 97 | 126 |
| 4 GPUs (banded map test) | 11 | 20 | 25 | 34 |

## Setup

**Hardware:** H200 GPUs and a 64-core CPU. Each job ran alone, with no other process on the GPUs or the CPU.

**Candidates:** 256 navtest scenes per job. Each scene starts from a planner's 64 proposals. Larger sets add copies whose x / y coordinates are scaled per pose by `1 + 0.1·N(0, 1)` (seeded). See `tools/bench.py`, `sweep`.

**Backends:**

| Row | Implementation | Configuration |
|---|---|---|
| CPU | `navmax.cpu_reference.GroupRewardEvaluator`: NAVSIM's `PDMSimulator` + `PDMScorer`, one scene per process | 64 processes, all candidates of a scene in one NAVSIM call |
| GPU | `navmax.EPDMSReward`, the reward used in RL training | `score_chunk=1`; at most about 32k candidates per call |
| 4 GPUs | four concurrent processes with 256 scenes each | ms per scene = the slowest process's time / 1,024 scenes |

**Map test:** "all map edges" means the banded kernel is not installed (`bench.py --no-fast`). Every other GPU row calls `install_fast_map()`. GPU timings are only meaningful with the kernel state stated: without the banded kernel the GPU is slower than the 64-core CPU at every K.

## Reproduction

```bash
NAVMAX_BENCH_POOL=pool.npz NAVMAX_METRIC_CACHE=<navtest metric cache> NAVMAX_RECORDS=<navtest records> \
    tools/run_bench.sh bench_out         # runs all jobs one at a time and prints the table
```

`pool.npz` contains:

- `tokens`: shape `[N]`
- `candidates`: shape `[N, K, 8, 3]`, with K ≥ 64 and N ≥ 1,024 + 32 (warm-up scenes)

Use any planner's navtest proposals.

## Agreement check

To check agreement on the same candidates, run:

```bash
python tools/bench.py cpu --n 1024 --workers 64 --out cpu.npz
python tools/bench.py gpu --n 1024 --out gpu.npz
python tools/bench.py compare cpu.npz gpu.npz
```

`compare` reports mismatches per metric. For EP it reports the largest absolute difference.
