#!/usr/bin/env python3
"""End-to-end parity of NAVSIM's PDMScorer and NavMax's HybridGPUPDMScorer (map metrics on the GPU, the rest
NAVSIM's CPU code) on identical simulated states (see _states.py). Every scalar must be identical.

    python tools/validate/validate_hybrid_scorer.py --pool pool.npz --metric-cache $METRIC_CACHE --scenes 10 [--batch]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _states import iter_states  # noqa: E402

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig  # noqa: E402


def score(scorer, states, cache):
    rows = scorer.score_proposals(
        states, cache.observation, cache.centerline, cache.route_lane_ids,
        cache.drivable_area_map, cache.map_parameters,
        human_past_trajectory=cache.past_human_trajectory)
    columns = ("no_at_fault_collisions", "drivable_area_compliance",
               "driving_direction_compliance", "traffic_light_compliance", "ego_progress",
               "time_to_collision_within_bound", "lane_keeping", "history_comfort", "pdm_score")
    return np.asarray([[float(row.iloc[0][c]) for c in columns] for row in rows])


def scorer_array(scorer):
    multi = scorer._multi_metrics
    weighted = scorer._weighted_metrics
    pdms = scorer._aggregate_pdm_scores()
    return np.stack((multi[0], multi[1], multi[3], multi[2], weighted[0], weighted[1],
                     weighted[2], weighted[3], pdms), axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", type=Path, required=True, help="npz: tokens + candidates [N, K, 8, 3] or trajectories")
    p.add_argument("--metric-cache", type=Path, default=os.environ.get("NAVMAX_METRIC_CACHE"))
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--max-candidates", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", action="store_true", help="batch map kernels across all scenes")
    a = p.parse_args()
    if a.metric_cache is None:
        p.error("--metric-cache (or $NAVMAX_METRIC_CACHE) is required")
    from navmax.map_scorer import HybridGPUPDMScorer, score_proposals_batch_hybrid
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    cpu, gpu = PDMScorer(sampling), HybridGPUPDMScorer(sampling, device=a.device)
    mismatches = 0; maximum = 0.0; cpu_s = gpu_s = 0.0; scenes = 0
    expected_all, arguments = [], []
    for token, states, cache in iter_states(a.pool, a.metric_cache, a.scenes, max_candidates=a.max_candidates):
        scenes += 1
        begin = time.perf_counter(); expected = score(cpu, states, cache); cpu_s += time.perf_counter() - begin
        if a.batch:
            expected_all.append(expected)
            arguments.append((states, cache.observation, cache.centerline, cache.route_lane_ids,
                              cache.drivable_area_map, cache.map_parameters, None,
                              cache.past_human_trajectory))
            continue
        begin = time.perf_counter(); actual = score(gpu, states, cache); gpu_s += time.perf_counter() - begin
        delta = np.abs(expected - actual)
        mismatches += int(np.count_nonzero(delta))
        maximum = max(maximum, float(delta.max()))
        if delta.any():
            where = np.argwhere(delta)[0]
            raise RuntimeError(f"parity failure token={token} candidate={where[0]} column={where[1]} "
                               f"cpu={expected[tuple(where)]} navmax={actual[tuple(where)]}")
    if a.batch:
        # Warm the device context and kernels once so this reports steady-state throughput.
        score_proposals_batch_hybrid(sampling, PDMScorerConfig(), arguments[:1], device=a.device)
        begin = time.perf_counter()
        scorers = score_proposals_batch_hybrid(sampling, PDMScorerConfig(), arguments,
                                                device=a.device)
        if str(a.device).startswith("cuda"):
            import torch
            torch.cuda.synchronize()
        gpu_s = time.perf_counter() - begin
        for expected, scorer in zip(expected_all, scorers):
            actual = scorer_array(scorer)
            delta = np.abs(expected - actual)
            mismatches += int(np.count_nonzero(delta))
            maximum = max(maximum, float(delta.max()))
    print(f"scenes={scenes} scalar_mismatches={mismatches} max_abs={maximum:g} "
          f"cpu_seconds={cpu_s:.3f} hybrid_seconds={gpu_s:.3f} speedup={cpu_s/gpu_s if gpu_s else float('inf'):.2f}x")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
