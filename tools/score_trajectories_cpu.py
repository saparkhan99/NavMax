#!/usr/bin/env python3
"""
Official CPU reference: navtest EPDMS of a trajectory file with NAVSIM's own code, including two-frame EC.

One PDM simulation per scene with NAVSIM's `pdm_score` (PDMSimulator, PDMScorer with the human penalty filter,
log-replay traffic), keeping the `ego_simulated_states` it returns, then NAVSIM's own `infer_start_adjacent_mapping`,
`create_scene_aggregators` (real two-frame extended comfort between adjacent frames of a log) and
`compute_final_scores` (from `navsim.planning.script.run_pdm_score_one_stage`). This is the reference NavMax's
`tools/score_trajectories.py` is compared against (`tools/parity_check.py csv`).

Input: an npz with `tokens` [N] and `trajectories` [N, 8, 3] (rear-axle x, y, heading at 0.5 s in each scene's t0 ego
frame, NAVSIM's `Trajectory` format). Work is split into shards (one process each, see score_trajectories_cpu.sh),
then aggregated:

    python tools/score_trajectories_cpu.py --trajectories t.npz --metric-cache $METRIC_CACHE --out out/t_epdms \\
        --shard 0 --num-shards 48            # ... one per shard
    python tools/score_trajectories_cpu.py --trajectories t.npz --out out/t_epdms --aggregate-only

Writes <out>.shard###.pkl per shard and <out>.csv (per-scene metrics, `score` = EPDMS*, `score_official` = corrected
EPDMS); prints both aggregates.
"""

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation

METRICS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound",
           "lane_keeping", "history_comfort"]


def load_trajectories(path: Path):
    data = np.load(path)
    return data["tokens"], data["trajectories"].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectories", required=True, help="npz with tokens [N] and trajectories [N, 8, 3]")
    ap.add_argument("--metric-cache", default=os.environ.get("NAVMAX_METRIC_CACHE"),
                    help="NAVSIM metric cache of the split (default: $NAVMAX_METRIC_CACHE)")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        from navsim.common.dataclasses import Trajectory
        from navsim.common.dataloader import MetricCacheLoader
        from navsim.evaluate.pdm_score import pdm_score
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from navmax.cpu_reference import RewardConfig, build_scorer, build_traffic_agents_policy

        if not args.metric_cache:
            ap.error("--metric-cache (or $NAVMAX_METRIC_CACHE) is required")
        tokens, traj = load_trajectories(Path(args.trajectories))
        ps = TrajectorySampling(num_poses=40, interval_length=0.1)
        cfg = RewardConfig()
        loader = MetricCacheLoader(Path(args.metric_cache))
        agent_sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)

        lo = len(tokens) * args.shard // args.num_shards
        hi = len(tokens) * (args.shard + 1) // args.num_shards
        rows: List[Dict] = []
        for i in range(lo, hi):
            tok = str(tokens[i])
            try:
                mc = loader.get_from_token(tok)
                row, states = pdm_score(
                    metric_cache=mc,
                    model_trajectory=Trajectory(traj[i].astype(np.float64), agent_sampling),
                    future_sampling=ps, simulator=PDMSimulator(ps),
                    scorer=build_scorer(cfg, ps),
                    traffic_agents_policy=build_traffic_agents_policy(cfg, ps))
                r = row.iloc[0].to_dict()
                r.update(token=tok, valid=True, log_name=mc.log_name,
                         # start_time and frame_type drive the frame pairing that EC needs
                         start_time=mc.timepoint.time_s, frame_type=mc.scene_type,
                         ego_simulated_states=states)
                rows.append(r)
            except Exception as e:  # noqa: BLE001 - one bad scene must not lose the shard
                print(f"skip {tok}: {type(e).__name__}: {e}", flush=True)
            if (i - lo) % 200 == 0:
                print(f"[shard {args.shard}] {i-lo}/{hi-lo}", flush=True)
        with open(f"{args.out}.shard{args.shard:03d}.pkl", "wb") as fh:
            pickle.dump(rows, fh)
        print(f"[shard {args.shard}] wrote {len(rows)} rows", flush=True)
        return

    # ---- aggregation: NAVSIM's own code path, not a reimplementation -------------------------
    from navsim.planning.script.run_pdm_score_one_stage import (
        compute_final_scores, create_scene_aggregators, infer_start_adjacent_mapping)

    rows = []
    for p in sorted(Path(args.out).parent.glob(Path(args.out).name + ".shard*.pkl")):
        rows += pickle.load(open(p, "rb"))
    df = pd.DataFrame(rows)
    print(f"aggregating {len(df)} scenes")

    ps = TrajectorySampling(num_poses=40, interval_length=0.1)
    # Pair each frame with its predecessor in the same log (<=0.55 s apart); EC is undefined for
    # the first frame of every log (~17% of navtest scenes have EC = NaN).
    mapping = infer_start_adjacent_mapping(df)
    print(f"frame pairs with a predecessor: {len(mapping)} of {len(df)}")
    if mapping:
        df = create_scene_aggregators(mapping, df, ps)
    else:
        # A subset whose frames all come from different logs leaves nothing to pair: EC stays NaN and
        # compute_final_scores renormalises without it, as it does for the first frame of every log.
        print("WARNING: no adjacent frame pairs -- EC will be NaN for every scene. This is "
              "expected only when scoring a sparse subset; a full split should pair ~83%.")
        df = df.copy()
        df["two_frame_extended_comfort"] = np.nan
        df = df.drop(columns=["ego_simulated_states"])
    final = compute_final_scores(df)

    # NAVSIM's `compute_final_scores` rebuilds the score from `multiplicative_metrics_prod` and
    # `weighted_metrics`, which the v2.2 `human_penalty_filter` does not update when it rescues a metric.
    # So that path yields EPDMS* (strict). The corrected EPDMS recomposes from the metric COLUMNS, which the
    # filter does rescue.
    G = ["no_at_fault_collisions", "drivable_area_compliance",
         "driving_direction_compliance", "traffic_light_compliance"]
    W = {"ego_progress": 5.0, "time_to_collision_within_bound": 5.0,
         "lane_keeping": 2.0, "history_comfort": 2.0}
    ecv = final["two_frame_extended_comfort"].to_numpy(dtype=float)
    ok = np.isfinite(ecv)
    num = sum(final[k].to_numpy(dtype=float) * v for k, v in W.items())
    num = num + np.where(ok, 2.0 * np.nan_to_num(ecv), 0.0)
    den = np.where(ok, 16.0, 14.0)
    final["score_official"] = final[G].prod(axis=1).to_numpy() * num / den

    valid = final[final["valid"]]
    print(f"\n=== {args.trajectories}  ({len(valid)} valid scenes)")
    for m in METRICS + ["two_frame_extended_comfort"]:
        if m in valid:
            print(f"  {m:32s} {valid[m].mean():.4f}")
    ec = valid["two_frame_extended_comfort"]
    print(f"  {'EC defined in':32s} {int(ec.notna().sum())} scenes")
    print(f"\n  EPDMS* (v2.2 aggregate, filter rescues not folded in)  {valid['score'].mean()*100:.6f}")
    print(f"  EPDMS  (corrected, human filter applied)              {valid['score_official'].mean()*100:.6f}")
    final.to_csv(f"{args.out}.csv", index=False)
    print(f"  wrote {args.out}.csv")


if __name__ == "__main__":
    main()
