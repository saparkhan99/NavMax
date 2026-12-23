#!/usr/bin/env python3
"""Parity and timing gate for NavMax's full NAVSIM-v2 scorer against NAVSIM's CPU PDMScorer.

States come from NAVSIM's own PDMSimulator on a candidate pool (see _states.py); log-replay traffic; no human filter.
Multiplicative metrics must be identical; weighted metrics and aggregate scores within 1e-9.

    python tools/validate/validate_full_scorer.py --pool pool.npz --metric-cache $METRIC_CACHE --scenes 100 [--fast-map]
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

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig  # noqa: E402
from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", type=Path, required=True, help="npz: tokens + candidates [N, K, 8, 3] or trajectories")
    p.add_argument("--metric-cache", type=Path, default=os.environ.get("NAVMAX_METRIC_CACHE"))
    p.add_argument("--scenes", type=int, default=100)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-candidates", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fast-map", action="store_true", help="install the banded map kernel first")
    a = p.parse_args()
    if a.metric_cache is None:
        p.error("--metric-cache (or $NAVMAX_METRIC_CACHE) is required")
    from navmax.full_scorer import score_scene_full_gpu
    if a.fast_map:
        from navmax import install_fast_map
        install_fast_map()
    sync = (lambda: torch.cuda.synchronize()) if str(a.device).startswith("cuda") else (lambda: None)
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    traffic, config = LogReplayTrafficAgents(sampling), PDMScorerConfig(human_penalty_filter=False)
    cpu_seconds = gpu_seconds = 0.0
    max_multi = max_weighted = max_progress = max_score = 0.0
    mismatches = []
    scenes = candidates = 0
    # warm the device libraries
    torch.empty(1, device=a.device)
    for i, (token, states, cache) in enumerate(
            iter_states(a.pool, a.metric_cache, a.scenes, a.stride, a.max_candidates)):
        states = np.asarray(states, dtype=np.float64)
        tracks = traffic.simulate_environment(states[-1], cache)
        cache.observation.update_detections_tracks(tracks)
        cpu = PDMScorer(sampling, config)
        begin = time.perf_counter()
        cpu.score_proposals(states, cache.observation, cache.centerline, cache.route_lane_ids,
                            cache.drivable_area_map, cache.map_parameters, None,
                            cache.past_human_trajectory)
        cpu_seconds += time.perf_counter() - begin
        tensor = torch.as_tensor(states, dtype=torch.float64, device=a.device)
        sync(); begin = time.perf_counter()
        gpu = score_scene_full_gpu(tensor, cache, config)
        sync(); gpu_seconds += time.perf_counter() - begin
        cm, gm = cpu._multi_metrics, gpu.multi_metrics.cpu().numpy()
        cw, gw = cpu._weighted_metrics, gpu.weighted_metrics.cpu().numpy()
        cp, gp = cpu._progress_raw, gpu.progress_raw.cpu().numpy()
        cs, gs = cpu._aggregate_pdm_scores(), gpu.scores.cpu().numpy()
        dm, dw, dp, ds = (np.max(np.abs(cm-gm)), np.max(np.abs(cw-gw)),
                          np.max(np.abs(cp-gp)), np.max(np.abs(cs-gs)))
        max_multi, max_weighted = max(max_multi, dm), max(max_weighted, dw)
        max_progress, max_score = max(max_progress, dp), max(max_score, ds)
        if dm != 0 or dw > 1e-9 or ds > 1e-9:
            mismatches.append((token, dm, dw, dp, ds, cm.tolist(), gm.tolist(),
                               cw.tolist(), gw.tolist()))
            print("MISMATCH", token, dm, dw, dp, ds, flush=True)
        scenes += 1
        candidates += len(states)
        if (i + 1) % 10 == 0:
            print(f"{i+1} scenes", flush=True)
    print(dict(scenes=scenes, candidates=candidates, fast_map=a.fast_map, cpu_seconds=cpu_seconds,
               navmax_seconds=gpu_seconds, speedup=cpu_seconds/gpu_seconds if gpu_seconds else float("inf"),
               max_multi=max_multi, max_weighted=max_weighted,
               max_progress=max_progress, max_score=max_score,
               mismatches=len(mismatches)))
    if mismatches:
        print("first_mismatch", mismatches[0])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
