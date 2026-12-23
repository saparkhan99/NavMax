#!/usr/bin/env python3
"""NavMax vs NAVSIM's CPU scorer on the same candidates: speed and agreement.

Both backends score the identical input: a candidate pool (npz with `tokens` [N] and `candidates` [N, K, 8, 3], K >= 64,
poses at 0.5 s in each scene's ego frame, e.g. a planner's proposals on navtest), the first N scenes that have a
record, logged agents, the group contract (one PDM call per scene: all candidates simulated and scored together), no EC.
  cpu: navmax.cpu_reference.GroupRewardEvaluator -- NAVSIM's PDMSimulator + PDMScorer, one scene per process,
       metric cache read from disk
  gpu: navmax.GPUGroupRewardEvaluator -- tensor records, GPU simulation and scoring, batches of scenes
  gpu_train, sweep --backend gpu: navmax.EPDMSReward, the RL reward as used in training (records preloaded)
Timing covers scoring only (process pool / CUDA warm-up done on separate scenes first). GPU modes install the banded
map kernel unless --no-fast (then they time the all-edges kernel). Agreement (`compare`): every sub-score of every
candidate, CPU vs GPU.

    python tools/bench.py cpu --n 1024 --workers 64 --out cpu.npz      # --pool / --metric-cache / --records or env
    python tools/bench.py gpu --n 1024 --shard 0 --num-shards 1 --out gpu.npz
    python tools/bench.py compare cpu.npz gpu.npz
    python tools/bench.py sweep --backend gpu --n 256 --score-chunk 1 --sizes 128,512,705,1024
    (tools/run_bench.sh runs the whole speed table)

sweep: the same scenes with growing candidate sets: the pool's first 64 candidates, then copies with x / y scaled by
(1 + 0.1 N(0, 1)) per pose (seeded).
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation

FAST = None                                        # GPU modes: banded map kernel installed (None: CPU)
POOL = CACHE = RECORDS = FRAMES = None             # set from the command line in main()
METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
           "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort")
WARM = 32                                     # warm-up scenes, taken after the N benchmark scenes


def data(n):
    d = np.load(POOL, allow_pickle=True)
    tok = [str(t) for t in d["tokens"]]
    have = set(p.stem for p in RECORDS.glob("*.pt"))
    keep = [i for i, t in enumerate(tok) if t in have][: n + WARM]
    cand = d["candidates"][keep].astype(np.float32)
    return [tok[i] for i in keep], cand


def config(backend, workers=1):
    from navmax.cpu_reference import RewardConfig
    return RewardConfig(metric_cache_path=str(CACHE), reward_workers=workers, reward_gpu_load_workers=16,
                        reward_gpu_scene_batch_size=24, reward_gpu_cache_path=str(RECORDS))


def frames():
    """Frame index for EPDMSReward. EC is not scored here, so an empty index serves when --frames is not given."""
    if FRAMES is not None:
        return str(FRAMES)
    path = Path(tempfile.mkdtemp()) / "frames.npz"
    np.savez(path, tokens=np.array([], dtype=str), prev=np.array([], dtype=str), prev_dt=np.array([], np.float64))
    return str(path)


def collect(results, k):
    out = {m: np.full((len(results), k), np.nan, np.float32) for m in METRICS}
    for j, r in enumerate(results):
        if r is None:
            continue
        for m in METRICS:
            out[m][j] = np.asarray(r[m])[:k]
    return out


def run_cpu(a):
    from navmax.cpu_reference import GroupRewardEvaluator
    tok, cand = data(a.n)
    ev = GroupRewardEvaluator(config("cpu", a.workers))
    k = cand.shape[1]
    list(ev._map(tok[a.n:], cand[a.n:], [None] * WARM))                   # start the pool, warm the workers
    t0 = time.time()
    res = list(ev._map(tok[:a.n], cand[:a.n], [None] * a.n))
    dt = time.time() - t0
    np.savez(a.out, tokens=np.array(tok[:a.n]), seconds=dt, workers=a.workers, **collect(res, k))
    print(json.dumps(dict(fast=FAST, backend="cpu", scenes=a.n, candidates=a.n * k, workers=a.workers, seconds=round(dt, 2),
                          cand_per_s=round(a.n * k / dt, 1), failed=sum(r is None for r in res))), flush=True)


def run_gpu(a):
    import torch
    from navmax import GPUGroupRewardEvaluator
    tok, cand = data(a.n)
    lo, hi = a.n * a.shard // a.num_shards, a.n * (a.shard + 1) // a.num_shards
    ev = GPUGroupRewardEvaluator(config("gpu"))
    k = cand.shape[1]
    dev = "cuda"

    def call(ts, cs):
        """score scenes; on CUDA OOM split the call in half (scenes are scored independently, results unchanged)"""
        try:
            ev._scene_batch_size = len(ts)
            return ev._score_gpu(ts, torch.as_tensor(cs, device=dev), [None] * len(ts))
        except torch.OutOfMemoryError:
            if len(ts) == 1:
                raise
        import gc; gc.collect(); torch.cuda.empty_cache()
        h = len(ts) // 2
        return call(ts[:h], cs[:h]) + call(ts[h:], cs[h:])

    def score(ts, cs):
        out = []
        for s in range(0, len(ts), a.chunk):
            out += call(ts[s:s + a.chunk], cs[s:s + a.chunk])
        return out
    with torch.inference_mode():
        score(tok[a.n:], cand[a.n:])                                     # CUDA init, kernels, caches
        torch.cuda.synchronize()
        t0 = time.time()
        res = score(tok[lo:hi], cand[lo:hi])
        torch.cuda.synchronize()
        dt = time.time() - t0
    np.savez(a.out, tokens=np.array(tok[lo:hi]), seconds=dt, lo=lo, hi=hi, **collect(res, k))
    print(json.dumps(dict(fast=FAST, backend="gpu", shard=a.shard, num_shards=a.num_shards, scenes=hi - lo, candidates=(hi - lo) * k,
                          seconds=round(dt, 2), cand_per_s=round((hi - lo) * k / dt, 1),
                          peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))), flush=True)


def run_gpu_train(a):
    """NavMax as used in RL training: EPDMSReward, tensor records, GPU simulation and scoring; one call per --call
    scenes (one GPU's share of a training step), --score-chunk scenes per scorer call. No EC."""
    import torch
    from navmax import EPDMSReward
    tok, cand = data(a.n)
    lo, hi = a.n * a.shard // a.num_shards, a.n * (a.shard + 1) // a.num_shards
    r = EPDMSReward(str(RECORDS), frames(), agents="gt", device="cuda",
                    score_chunk=a.score_chunk, use_ec=False)
    k = cand.shape[1]
    NAMES = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
             "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort")

    def score(ts, cs):
        outs = []
        for s in range(0, len(ts), a.call):
            outs.append(r(ts[s:s + a.call], torch.as_tensor(cs[s:s + a.call], device="cuda")))
        return outs
    if a.preload:                          # as in training: records already read (by the data loader), only scoring timed
        recs = dict(zip(tok, r._load(tok)))
        r._load = lambda ts: [recs[t] for t in ts]
    score(tok[a.n:], cand[a.n:]); torch.cuda.synchronize()                 # warm-up
    t0 = time.time()
    outs = score(tok[lo:hi], cand[lo:hi]); torch.cuda.synchronize()
    dt = time.time() - t0
    keys = list(outs[0].keys())
    sub = torch.cat([o["subscores"] for o in outs]).float().cpu().numpy()          # [n, G, 9]: NC DAC DDC TLC EP TTC LK HC EC
    res = {m: sub[..., i] for i, m in enumerate(NAMES)}
    np.savez(a.out, tokens=np.array(tok[lo:hi]), seconds=dt, keys=np.array(keys), **res)
    print(json.dumps(dict(fast=FAST, backend="gpu_train" + ("_preloaded" if a.preload else ""), shard=a.shard, num_shards=a.num_shards, scenes=hi - lo, candidates=(hi - lo) * k,
                          seconds=round(dt, 2), cand_per_s=round((hi - lo) * k / dt, 1),
                          peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), out_keys=keys[:12])), flush=True)


def sweep_candidates(n_scenes, sizes, seed=0, skip=0):
    """Same scenes, growing candidate sets: the 64 proposals, then scaled copies (1 + 0.1 eps per axis, as in training).
    skip: start at the skip-th scene (one shard per GPU when several GPUs run concurrently)."""
    tok, cand = data(skip + n_scenes)
    tok, prop = tok[skip:skip + n_scenes], cand[skip:skip + n_scenes, :64]
    rng = np.random.default_rng(seed)
    big = max(sizes)
    reps = int(np.ceil(big / 64))
    f = 1 + 0.1 * rng.standard_normal((n_scenes, reps, 64, 1, 2)).astype(np.float32)
    f[:, 0] = 1.0
    copies = prop[:, None].repeat(reps, 1).copy()
    copies[..., :2] *= f
    return tok, copies.reshape(n_scenes, reps * 64, 8, 3)


def run_sweep(a):
    sizes = [int(x) for x in a.sizes.split(",")]
    tok, allc = sweep_candidates(a.n, sizes, skip=a.skip)
    if a.backend == "cpu":
        from navmax.cpu_reference import GroupRewardEvaluator
        ev = GroupRewardEvaluator(config("cpu", a.workers))
        list(ev._map(tok[:16], allc[:16, :64], [None] * 16))
        for g in sizes:
            t0 = time.time(); res = list(ev._map(tok, allc[:, :g], [None] * a.n)); dt = time.time() - t0
            print(json.dumps(dict(fast=FAST, sweep="cpu", workers=a.workers, scenes=a.n, per_scene=g, seconds=round(dt, 2),
                                  cand_per_s=round(a.n * g / dt, 1), failed=sum(r is None for r in res))), flush=True)
    else:
        import torch
        from navmax import EPDMSReward
        r = EPDMSReward(str(RECORDS), frames(), agents="gt", device="cuda",
                        score_chunk=a.score_chunk, use_ec=False)
        recs = dict(zip(tok, r._load(tok))); r._load = lambda ts: [recs[t] for t in ts]
        with torch.no_grad():
            r(tok[:8], torch.as_tensor(allc[:8, :64], device="cuda")); torch.cuda.synchronize()
            for g in sizes:
                call = max(1, min(128, (128 * 256) // g))           # keep candidates per call ~constant (memory)
                torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                for s0 in range(0, a.n, call):
                    r(tok[s0:s0 + call], torch.as_tensor(allc[s0:s0 + call, :g], device="cuda"))
                torch.cuda.synchronize(); dt = time.time() - t0
                print(json.dumps(dict(fast=FAST, sweep="gpu", score_chunk=a.score_chunk, skip=a.skip, scenes=a.n, per_scene=g, seconds=round(dt, 2), cand_per_s=round(a.n * g / dt, 1),
                                      peak_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))), flush=True)


def compare(a):
    c, g = np.load(a.cpu), np.load(a.gpu)
    assert list(c["tokens"]) == list(g["tokens"])
    rep = {}
    for m in METRICS:
        x, y = c[m], g[m]
        ok = ~(np.isnan(x) | np.isnan(y))
        if m == "ego_progress":
            rep[m] = dict(max_abs_diff=float(np.abs(x[ok] - y[ok]).max()))
        else:
            rep[m] = dict(mismatches=int((x[ok] != y[ok]).sum()), of=int(ok.sum()))
    print(json.dumps(rep, indent=1))


def main():
    global FAST, POOL, CACHE, RECORDS, FRAMES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("cpu", "gpu", "gpu_train", "sweep", "compare"))
    p.add_argument("cpu", nargs="?"); p.add_argument("gpu", nargs="?")
    p.add_argument("--pool", default=os.environ.get("NAVMAX_BENCH_POOL"),
                   help="candidate pool npz: tokens [N], candidates [N, K>=64, 8, 3] (default: $NAVMAX_BENCH_POOL)")
    p.add_argument("--metric-cache", default=os.environ.get("NAVMAX_METRIC_CACHE"),
                   help="NAVSIM metric cache of the pool's split (default: $NAVMAX_METRIC_CACHE)")
    p.add_argument("--records", default=os.environ.get("NAVMAX_RECORDS"),
                   help="tensor records of the pool's split (default: $NAVMAX_RECORDS)")
    p.add_argument("--frames", default=None, help="frame index npz for EPDMSReward (optional: EC is not scored)")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--call", type=int, default=128); p.add_argument("--score-chunk", type=int, default=3)
    p.add_argument("--preload", action="store_true")
    p.add_argument("--sizes", default="64,128,256,512,1024"); p.add_argument("--skip", type=int, default=0); p.add_argument("--backend", default="gpu")
    p.add_argument("--out", default="out.npz")
    p.add_argument("--no-fast", action="store_true", help="keep the brute-force map containment (all edges per point)")
    a = p.parse_args()
    if a.mode != "compare":
        need_cache = a.mode in ("cpu", "gpu") or (a.mode == "sweep" and a.backend == "cpu")
        missing = [flag for flag, value in (("--pool", a.pool), ("--records", a.records),
                                            ("--metric-cache", a.metric_cache if need_cache else "-")) if not value]
        if missing:
            p.error(f"{', '.join(missing)} required (or the matching environment variable)")
    POOL = Path(a.pool) if a.pool else None
    RECORDS = Path(a.records) if a.records else None
    CACHE = Path(a.metric_cache) if a.metric_cache else None
    FRAMES = a.frames
    if a.mode in ("gpu", "gpu_train") or (a.mode == "sweep" and a.backend == "gpu"):
        FAST = not a.no_fast
        if FAST:                                   # NavMax's banded map containment
            from navmax import install_fast_map
            install_fast_map()
    {"cpu": run_cpu, "gpu": run_gpu, "gpu_train": run_gpu_train, "sweep": run_sweep, "compare": compare}[a.mode](a)


if __name__ == "__main__":
    main()
