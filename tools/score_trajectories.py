#!/usr/bin/env python3
"""
NavMax evaluator: navtest EPDMS of a trajectory file on the GPU (exact NAVSIM-v2 simulation + scoring + two-frame EC).

Input: an npz with `tokens` [N] and `trajectories` [N, 8, 3] (rear-axle x, y, heading at 0.5 s in each scene's t0 ego
frame, the same file `tools/score_trajectories_cpu.py` reads) and the split's tensor records (`tools/build_records.py`
or `tools/build_eval_cache.py`). Per scene, the PDM-Closed reference, the trajectory and the logged human trajectory are
simulated together; each metric follows NAVSIM's single-trajectory `pdm_score` contract (EP normalised against the
PDM reference only, human penalty filter from the human's own metrics). Two stages:

  score   one shard of the scenes (one process per GPU) -> <stage>.pkl
  merge   all shards -> two-frame EC between adjacent frames of each log (NAVSIM's `infer_start_adjacent_mapping`),
          EPDMS* (NAVSIM v2.2 `compute_final_scores` convention) and corrected EPDMS (aggregate of the human-filtered
          metric columns) -> CSV with one row per scene + an `average_all_frames` row

    python tools/score_trajectories.py score --trajectories t.npz --records $NAVMAX_RECORDS --stage-output out/stage_0.pkl \\
        --shard 0 --num-shards 4 --device cuda      # ... one per GPU (tools/score_trajectories.sh runs all + merge)
    python tools/score_trajectories.py merge --stages 'out/stage_*.pkl' --output out/epdms.csv
"""

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation

NAMES = ("no_at_fault_collisions", "drivable_area_compliance",
         "driving_direction_compliance", "traffic_light_compliance", "ego_progress",
         "time_to_collision_within_bound", "lane_keeping", "history_comfort")


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def score(a):
    from navsim.common.enums import SceneFrameType
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex

    from navmax.fast_map import install
    from navmax.full_scorer import score_scenes_full_gpu
    from navmax.records import load_record
    from navmax.simulator import TorchPDMSimulator, interpolate_relative_poses_torch

    if not a.no_fast_map:
        install()
    data = np.load(a.trajectories)
    all_tokens = [str(t) for t in data["tokens"]]
    trajectories = data["trajectories"].astype(np.float32)        # same cast as the CPU reference evaluator
    row_of = {t: i for i, t in enumerate(all_tokens)}
    if a.tokens_file is not None:
        wanted = {line.strip() for line in a.tokens_file.read_text().splitlines() if line.strip()}
        all_tokens = [token for token in all_tokens if token in wanted]
        if len(all_tokens) != len(wanted):
            raise RuntimeError(f"found {len(all_tokens)} of {len(wanted)} requested tokens")
    if a.limit:
        all_tokens = all_tokens[:a.limit]
    tokens = all_tokens[len(all_tokens)*a.shard//a.num_shards:len(all_tokens)*(a.shard+1)//a.num_shards]
    missing = [t for t in tokens if not (a.records / f"{t}.pt").is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} tokens have no record in {a.records}, e.g. {missing[:3]}")

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator = TorchPDMSimulator(sampling, device=a.device)
    config = PDMScorerConfig(human_penalty_filter=False)
    rows, filtered = [], []
    timing = dict(geometry_load=0.0, scoring=0.0)
    started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=a.load_workers)

    for begin in range(0, len(tokens), a.batch_size):
        batch_tokens = tokens[begin:begin + a.batch_size]
        tick = time.perf_counter()
        scenes = list(pool.map(lambda t: load_record(a.records / f"{t}.pt"), batch_tokens))
        timing["geometry_load"] += time.perf_counter()-tick
        poses = torch.as_tensor(np.stack([trajectories[row_of[t]] for t in batch_tokens]),
                                device=a.device).to(torch.float64)

        _sync(a.device); tick = time.perf_counter()
        initial = torch.stack([torch.as_tensor(s.initial_state, dtype=torch.float64, device=a.device) for s in scenes])
        initial_times = [s.initial_time_us for s in scenes]
        roots = interpolate_relative_poses_torch(poses, initial, initial_time_us=initial_times)
        human_poses = torch.stack([torch.as_tensor(s.human_relative_poses, dtype=torch.float64, device=a.device) for s in scenes])
        humans = interpolate_relative_poses_torch(human_poses, initial, initial_time_us=initial_times)
        requested = [torch.cat((
            torch.as_tensor(s.pdm_requested_states[None], dtype=torch.float64, device=a.device),
            roots[i:i+1], humans[i:i+1]), 0) for i, s in enumerate(scenes)]
        counts = [len(x) for x in requested]
        requested_all = torch.cat(requested, 0)
        initial_all = torch.cat([initial[i:i+1].expand(count, -1) for i, count in enumerate(counts)], 0)
        has_custom_wb = any(getattr(s, "vehicle_params", None) is not None for s in scenes)
        if has_custom_wb:
            wb_all = torch.cat([
                torch.full((cnt,), float(s.vehicle_params[3]) if getattr(s, "vehicle_params", None) is not None
                           else float(simulator.wheel_base), dtype=torch.float64, device=a.device)
                for s, cnt in zip(scenes, counts)
            ])
        else:
            wb_all = None
        simulated = list(simulator.simulate_proposals_torch(requested_all, initial_all, wheel_base=wb_all).split(counts, 0))
        use_nurec = (a.nurec_mode == "nurec") or (a.nurec_mode == "auto" and any(getattr(s, "nurec_data", None) is not None for s in scenes))
        if use_nurec:
            from navmax.full_scorer import TorchPDMResult, packed_observation_to, polygon_intersections_batch
            from navmax.map_scorer import state_array_to_coords_torch
            from navmax.nurec import score_nurec_scene_gpu
            coords = [state_array_to_coords_torch(st.double(), getattr(s, "vehicle_params", None)) for st, s in zip(simulated, scenes)]
            packed = [packed_observation_to(s.packed_observation, a.device) for s in scenes]
            hits = polygon_intersections_batch([c[..., :4, :] for c in coords], packed)
            results = []
            for st, s, c_i, p_i, h_i in zip(simulated, scenes, coords, packed, hits):
                nc, dac, ep, _, coll_t = score_nurec_scene_gpu(st, s, c_i, p_i, h_i, config.progress_distance_threshold)
                ones = torch.ones_like(nc)
                multi = torch.stack((nc, dac, ones, ones))
                weighted = torch.stack((ep, ones, ones, ones, torch.zeros_like(nc)))
                results.append(TorchPDMResult(multi, weighted, ep, coll_t, torch.full_like(coll_t, float("inf")), nc * dac * ep, None, c_i, None))
        else:
            results = score_scenes_full_gpu(simulated, scenes, config,
                                            scene_batch_size=min(a.score_scene_batch_size, len(scenes)))
        _sync(a.device); timing["scoring"] += time.perf_counter()-tick

        for scene, states, result in zip(scenes, simulated, results):
            idx = 1
            if use_nurec:
                candidate_progress = result.weighted_metrics[WeightedMetricIndex.PROGRESS, idx]
            else:
                candidate_gate = result.multi_metrics[:, :2].prod(0)
                candidate_norm = (result.progress_raw[:2] * candidate_gate).max()
                candidate_progress = torch.where(
                    candidate_norm > config.progress_distance_threshold,
                    (result.progress_raw[idx] / candidate_norm).clamp(0, 1),
                    torch.ones((), dtype=torch.float64, device=result.progress_raw.device))
            raw = np.array([
                result.multi_metrics[MultiMetricIndex.NO_COLLISION, idx].item(),
                result.multi_metrics[MultiMetricIndex.DRIVABLE_AREA, idx].item(),
                result.multi_metrics[MultiMetricIndex.DRIVING_DIRECTION, idx].item(),
                result.multi_metrics[MultiMetricIndex.TRAFFIC_LIGHT_COMPLIANCE, idx].item(),
                candidate_progress.item(),
                result.weighted_metrics[WeightedMetricIndex.TTC, idx].item(),
                result.weighted_metrics[WeightedMetricIndex.LANE_KEEPING, idx].item(),
                result.weighted_metrics[WeightedMetricIndex.HISTORY_COMFORT, idx].item()], np.float64)
            visible = raw.copy()
            if scene.frame_type == SceneFrameType.ORIGINAL:
                human = np.array([
                    result.multi_metrics[MultiMetricIndex.NO_COLLISION, 2].item(),
                    result.multi_metrics[MultiMetricIndex.DRIVABLE_AREA, 2].item(),
                    result.multi_metrics[MultiMetricIndex.DRIVING_DIRECTION, 2].item(),
                    result.multi_metrics[MultiMetricIndex.TRAFFIC_LIGHT_COMPLIANCE, 2].item(),
                    result.weighted_metrics[WeightedMetricIndex.PROGRESS, 2].item() if use_nurec else 1.0,
                    result.weighted_metrics[WeightedMetricIndex.TTC, 2].item(),
                    result.weighted_metrics[WeightedMetricIndex.LANE_KEEPING, 2].item(), 1.0], np.float64)
                visible[human == 0] = 1.0
            filtered.append(visible)
            raw_weighted = result.weighted_metrics[:, idx].clone()
            raw_weighted[WeightedMetricIndex.PROGRESS] = candidate_progress
            rows.append(dict(token=scene.token, valid=True, log_name=scene.log_name,
                frame_type=scene.frame_type, start_time=scene.start_time,
                ego_simulated_states=states[idx].cpu().numpy(),
                no_at_fault_collisions=visible[0], drivable_area_compliance=visible[1],
                driving_direction_compliance=visible[2], traffic_light_compliance=visible[3],
                ego_progress=visible[4], time_to_collision_within_bound=visible[5],
                lane_keeping=visible[6], history_comfort=visible[7],
                multiplicative_metrics_prod=float(result.multi_metrics[:, idx].prod()),
                weighted_metrics=raw_weighted.cpu().numpy(),
                weighted_metrics_array=config.weighted_metrics_array.copy()))
        done = min(begin + a.batch_size, len(tokens))
        peak = torch.cuda.max_memory_reserved() / 2**30 if torch.device(a.device).type == "cuda" else 0.0
        print(f"[shard {a.shard}] {done}/{len(tokens)} elapsed={time.perf_counter()-started:.1f}s "
              f"peak_gib={peak:.1f} timing={timing}", flush=True)

    a.stage_output.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(dict(rows=rows, filtered_metrics=filtered, timing=timing,
                      elapsed=time.perf_counter()-started,
                      nurec=(a.nurec_mode == "nurec" or (a.nurec_mode == "auto" and any(getattr(s, "nurec_data", None) is not None for s in scenes)) if len(tokens) else False)),
                 a.stage_output)
    print(f"wrote {a.stage_output}: scenes={len(rows)} elapsed={time.perf_counter()-started:.1f}s")


def merge(a):
    from navsim.planning.script.run_pdm_score_one_stage import (
        compute_final_scores, create_scene_aggregators, infer_start_adjacent_mapping)
    from navmax.full_scorer import adjacent_extended_comfort_gpu

    paths = sorted(glob.glob(a.stages))
    if not paths:
        raise FileNotFoundError(a.stages)
    rows, filtered = [], []
    is_nurec = False
    for path in paths:
        stage = pd.read_pickle(path)
        rows.extend(stage["rows"]); filtered.extend(stage["filtered_metrics"])
        is_nurec = is_nurec or bool(stage.get("nurec", False))
    df = pd.DataFrame(rows)
    # Restore a stable common order after independently processed contiguous shards.
    order = np.argsort(df["token"].to_numpy())
    df = df.iloc[order].reset_index(drop=True)
    filtered = np.stack(filtered)[order]
    if is_nurec:
        # NuRec score = NC * DAC * EP (human-filtered)
        nurec_score = filtered[:, 0] * filtered[:, 1] * filtered[:, 4]
        result = df[["token", "valid", *NAMES]].copy()
        result["two_frame_extended_comfort"] = np.nan
        result["score_nurec"] = nurec_score
        result["score_epdms_corrected"] = nurec_score
        average = {"token": "average_all_frames", "valid": True}
        for col in result.columns[2:]:
            average[col] = result[col].mean(skipna=True)
        result.loc[len(result)] = average
        a.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(a.output, index=False)
        print(f"stages={len(paths)} scenes={len(df)} mode=nurec")
        print(f"NuRec_score={100 * nurec_score.mean():.6f} (NC={filtered[:,0].mean():.4f} DAC={filtered[:,1].mean():.4f} EP={filtered[:,4].mean():.4f})")
        print(f"wrote {a.output}")
        return
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    mapping = infer_start_adjacent_mapping(df)
    if not a.navsim_aggregation:
        token_index = {token: i for i, token in enumerate(df["token"])}
        now_indices = np.asarray([token_index[now] for now in mapping], dtype=np.int64)
        prev_indices = np.asarray([token_index[previous] for previous in mapping.values()], dtype=np.int64)
        overlaps = [round((df.iloc[now]["start_time"] - df.iloc[previous]["start_time"]) /
                          sampling.interval_length)
                    for now, previous in zip(now_indices, prev_indices)]
        ec_tensor = adjacent_extended_comfort_gpu(
            df["ego_simulated_states"].tolist(), now_indices, prev_indices, overlaps,
            device=a.device, interval=sampling.interval_length)
        ec = np.full(len(df), np.nan, dtype=np.float64)
        ec[now_indices] = ec_tensor.cpu().numpy()
        with_ec = df.drop(columns=["ego_simulated_states"]).copy()
        with_ec["two_frame_extended_comfort"] = ec

        weighted = torch.as_tensor(np.stack(df["weighted_metrics"]), dtype=torch.float64,
                                   device=a.device)
        weights = torch.as_tensor(np.stack(df["weighted_metrics_array"]), dtype=torch.float64,
                                  device=a.device)
        multiplicative = torch.as_tensor(df["multiplicative_metrics_prod"].to_numpy(),
                                         dtype=torch.float64, device=a.device)
        ec_cuda = torch.as_tensor(ec, dtype=torch.float64, device=a.device)
        missing = torch.isnan(ec_cuda)
        weighted[missing, 4] = 0.0; weights[missing, 4] = 0.0
        weighted[~missing, 4] = ec_cuda[~missing]
        original_score = multiplicative * (weighted * weights).sum(1) / weights.sum(1)

        filtered_cuda = torch.as_tensor(filtered, dtype=torch.float64, device=a.device)
        gates = filtered_cuda[:, :4].prod(1)
        numerator = (5 * filtered_cuda[:, 4] + 5 * filtered_cuda[:, 5] +
                     2 * filtered_cuda[:, 6] + 2 * filtered_cuda[:, 7])
        denominator = torch.full_like(numerator, 14.0)
        numerator[~missing] += 2 * ec_cuda[~missing]; denominator[~missing] += 2
        corrected = (gates * numerator / denominator).cpu().numpy()
        original = with_ec.copy()
        original["score"] = original_score.cpu().numpy()
    else:
        with_ec = create_scene_aggregators(mapping, df, sampling)
        original = compute_final_scores(with_ec)
        ec = with_ec["two_frame_extended_comfort"].to_numpy(dtype=np.float64)
        gates = filtered[:, :4].prod(axis=1)
        numerator = 5 * filtered[:, 4] + 5 * filtered[:, 5] + 2 * filtered[:, 6] + 2 * filtered[:, 7]
        denominator = np.full(len(filtered), 14.0)
        has_ec = np.isfinite(ec)
        numerator[has_ec] += 2 * ec[has_ec]; denominator[has_ec] += 2
        corrected = gates * numerator / denominator
    result = with_ec[["token", "valid", *NAMES, "two_frame_extended_comfort"]].copy()
    result["score_epdms_star"] = original["score"].to_numpy()
    result["score_epdms_corrected"] = corrected
    average = {"token": "average_all_frames", "valid": True}
    for col in result.columns[2:]: average[col] = result[col].mean(skipna=True)
    result.loc[len(result)] = average
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output, index=False)
    print(f"stages={len(paths)} scenes={len(df)} adjacent={len(mapping)}")
    print(f"EPDMS*={100 * original['score'].mean():.6f}")
    print(f"corrected_EPDMS={100 * corrected.mean():.6f}")
    print(f"wrote {a.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("score", help="score one shard of the scenes")
    s.add_argument("--trajectories", type=Path, required=True, help="npz with tokens [N] and trajectories [N, 8, 3]")
    s.add_argument("--records", type=Path, default=os.environ.get("NAVMAX_RECORDS"),
                   help="tensor records of the split (default: $NAVMAX_RECORDS)")
    s.add_argument("--stage-output", type=Path, required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--batch-size", type=int, default=64, help="scenes per simulation call")
    s.add_argument("--score-scene-batch-size", type=int, default=64, help="scenes per batched scorer call")
    s.add_argument("--load-workers", type=int, default=8, help="threads reading records")
    s.add_argument("--tokens-file", type=Path, default=None,
                   help="optional newline-separated token subset, applied before sharding")
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--num-shards", type=int, default=1)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--no-fast-map", action="store_true", help="test every map edge per point (same results, slower)")
    s.add_argument("--nurec-mode", default="auto", choices=["auto", "vanilla", "nurec"],
                   help="scoring rules: auto (NuRec if records carry nurec_data), vanilla (NAVSIM v2.2), or nurec")
    m = sub.add_parser("merge", help="merge shards, add two-frame EC, write the CSV")
    m.add_argument("--stages", required=True, help="glob of stage pickle files")
    m.add_argument("--output", type=Path, required=True)
    m.add_argument("--device", default="cuda", help="device of the EC and aggregate computation")
    m.add_argument("--navsim-aggregation", action="store_true",
                   help="EC and EPDMS* through NAVSIM's own SceneAggregator / compute_final_scores on the CPU")
    a = p.parse_args()
    if a.stage == "score":
        if a.records is None:
            p.error("--records (or $NAVMAX_RECORDS) is required")
        score(a)
    else:
        merge(a)


if __name__ == "__main__":
    main()
