#!/usr/bin/env python3
"""Validate NavMax GPU NuRec scoring against CPU PDMScorer on NuRec metric caches.

Usage:
    python tools/validate/validate_nurec.py \\
        --metric-cache /path/to/nurec/26.01/metric_cache \\
        --records /path/to/navmax_nurec_records \\
        --trajectories /path/to/trajs.npz \\
        --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from navmax import EPDMSReward, install_fast_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-cache", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True, help="npz with tokens [N] and trajectories [N, 8, 3]")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()

    # Guard against OpenBLAS multi-threaded pinv corruption on high-core servers
    np.linalg.pinv = lambda a, *ar, **kw: torch.linalg.pinv(torch.as_tensor(a, dtype=torch.float64)).numpy()

    from navsim.common.dataclasses import Trajectory
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    data = np.load(args.trajectories, allow_pickle=True)
    tokens = [str(t) for t in data["tokens"]]
    trajs = data["trajectories"].astype(np.float32)
    if args.limit:
        tokens, trajs = tokens[: args.limit], trajs[: args.limit]

    install_fast_map()
    rw = EPDMSReward(str(args.records), device=args.device, nurec_mode="nurec")
    _ = rw(tokens[:1], torch.from_numpy(trajs[:1])[:, None].to(args.device))
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = rw(tokens, torch.from_numpy(trajs)[:, None].to(args.device))
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
    dt_gpu = time.perf_counter() - t0
    g_sc = out["score"][:, 0].cpu().numpy()
    g_sub = out["subscores"][:, 0].cpu().numpy()

    loader = MetricCacheLoader(args.metric_cache)
    samp = TrajectorySampling(num_poses=40, interval_length=0.1)
    sim = PDMSimulator(samp)
    tap = LogReplayTrafficAgents(samp)
    scorer = PDMScorer(samp, PDMScorerConfig(human_penalty_filter=True, score_unused_metrics=False))

    t0 = time.perf_counter()
    c_nc, c_dac, c_ep, c_sc = [], [], [], []
    for tok, tr in zip(tokens, trajs):
        mc = loader.get_from_token(tok)
        row, _ = pdm_score(mc, Trajectory(tr), samp, sim, scorer, tap)
        nc = float(row["no_at_fault_collisions"].iloc[0])
        dac = float(row["drivable_area_compliance"].iloc[0])
        ep = float(row["ego_progress"].iloc[0])
        c_nc.append(nc); c_dac.append(dac); c_ep.append(ep); c_sc.append(nc * dac * ep)
    dt_cpu = time.perf_counter() - t0
    c_nc, c_dac, c_ep, c_sc = map(np.array, (c_nc, c_dac, c_ep, c_sc))

    print(f"Validated {len(tokens)} NuRec scenes: GPU {dt_gpu:.2f}s vs CPU {dt_cpu:.2f}s")
    ok = True
    for name, gv, cv in [("Score", g_sc, c_sc), ("NC", g_sub[:, 0], c_nc), ("DAC", g_sub[:, 1], c_dac), ("EP", g_sub[:, 4], c_ep)]:
        d = np.abs(gv - cv)
        nd = int((d > args.tol).sum())
        parity = 100.0 * (1.0 - nd / len(tokens))
        print(f"  {name:5s}: GPU={gv.mean():.4f} CPU={cv.mean():.4f} | parity={parity:6.2f}% ({nd}/{len(tokens)} diffs) | max|diff|={d.max():.2e}")
        if parity < 99.0:
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
