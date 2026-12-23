#!/usr/bin/env python3
"""Validate NavMax's map metrics (DAC, DDC, LK) against NAVSIM's CPU PDMScorer on identical simulated states.

States come from NAVSIM's own PDMSimulator on a candidate pool (see _states.py); every candidate's DAC, DDC and LK must
be identical. --fast-map validates the banded map kernel instead of the all-edges one.

    python tools/validate/validate_map_metrics.py --pool pool.npz --metric-cache $METRIC_CACHE --scenes 100 [--fast-map]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _states import iter_states  # noqa: E402

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer  # noqa: E402
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", type=Path, required=True, help="npz: tokens + candidates [N, K, 8, 3] or trajectories")
    p.add_argument("--metric-cache", type=Path, default=os.environ.get("NAVMAX_METRIC_CACHE"))
    p.add_argument("--scenes", type=int, default=100)
    p.add_argument("--max-candidates", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fast-map", action="store_true", help="install the banded map kernel first")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--benchmark-batch", action="store_true",
                   help="also time concurrent multi-scene submission")
    a = p.parse_args()
    if a.metric_cache is None:
        p.error("--metric-cache (or $NAVMAX_METRIC_CACHE) is required")
    if not torch.cuda.is_available() and str(a.device).startswith("cuda"):
        raise RuntimeError("CUDA is unavailable; pass --device cpu only for debugging")
    from navmax.map_scorer import score_map_metrics, score_map_metrics_batch
    if a.fast_map:
        from navmax import install_fast_map
        install_fast_map()
    sync = (lambda: torch.cuda.synchronize()) if str(a.device).startswith("cuda") else (lambda: None)

    mismatch = {"DAC": 0, "DDC": 0, "LK": 0}
    total = 0
    examples = []
    gpu_seconds = 0.0
    cpu_seconds = 0.0
    scorer = PDMScorer(TrajectorySampling(num_poses=40, interval_length=0.1))
    saved_states, saved_caches = [], []
    scene_idx = -1
    for scene_idx, (token, states, cache) in enumerate(
            iter_states(a.pool, a.metric_cache, a.scenes, max_candidates=a.max_candidates)):
        if a.benchmark_batch:
            saved_states.append(torch.from_numpy(states).to(a.device))
            saved_caches.append(cache)
        cpu_begin = time.perf_counter()
        scorer._reset(states, cache.observation, cache.centerline, cache.route_lane_ids,
                      cache.drivable_area_map, cache.past_human_trajectory)
        scorer._calculate_ego_area()
        scorer._calculate_drivable_area_compliance()
        scorer._calculate_driving_direction_compliance()
        scorer._calculate_lane_keeping()
        expected = np.stack((
            scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA],
            scorer._multi_metrics[MultiMetricIndex.DRIVING_DIRECTION],
            scorer._weighted_metrics[WeightedMetricIndex.LANE_KEEPING],
        ), axis=1)
        cpu_seconds += time.perf_counter() - cpu_begin
        sync()
        begin = time.perf_counter()
        result = score_map_metrics(torch.from_numpy(states).to(a.device), cache)
        sync()
        gpu_seconds += time.perf_counter() - begin
        predicted = torch.stack((result.drivable_area_compliance,
                                 result.driving_direction_compliance,
                                 result.lane_keeping), dim=1).cpu().numpy()
        bad = predicted != expected
        for col, name in enumerate(("DAC", "DDC", "LK")):
            count = int(bad[:, col].sum())
            mismatch[name] += count
            if count and len(examples) < 20:
                for candidate in np.flatnonzero(bad[:, col])[:20 - len(examples)]:
                    examples.append((token, int(candidate), name,
                                     float(expected[candidate, col]), float(predicted[candidate, col])))
        total += len(states)
        if a.fail_fast and bad.any():
            break
        if (scene_idx + 1) % 25 == 0:
            print(f"{scene_idx + 1} scenes, {total} candidates, mismatch={mismatch}", flush=True)

    print(f"scenes={scene_idx + 1} candidates={total} fast_map={a.fast_map} "
          f"cpu_map_seconds={cpu_seconds:.3f} navmax_map_seconds={gpu_seconds:.3f} "
          f"speedup={cpu_seconds / gpu_seconds if gpu_seconds else float('inf'):.2f}x")
    print("mismatch " + " ".join(f"{name}={count}/{total}" for name, count in mismatch.items()))
    for row in examples:
        print("example token=%s candidate=%d metric=%s cpu=%g navmax=%g" % row)
    if a.benchmark_batch and saved_states:
        sync()
        begin = time.perf_counter()
        batch_results = score_map_metrics_batch(saved_states, saved_caches)
        sync()
        elapsed = time.perf_counter() - begin
        # Materialize one value from every result, making accidental lazy omission impossible.
        checksum = sum(float(x.drivable_area_compliance.sum().cpu()) for x in batch_results)
        print(f"concurrent_seconds={elapsed:.3f} speedup_vs_cpu={cpu_seconds / elapsed:.2f}x "
              f"checksum={checksum:.1f}")
    if any(mismatch.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
