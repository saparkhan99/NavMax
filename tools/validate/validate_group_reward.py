#!/usr/bin/env python3
"""Parity of the GPU group reward (`navmax.GPUGroupRewardEvaluator`) with its CPU reference
(`navmax.cpu_reference`, NAVSIM's PDMSimulator + PDMScorer), the training contract: a coupled group (PDM reference +
human prefix + candidates) per scene, the human penalty filter, and optionally two-frame EC against a stored
previous-state bank (--prev-states: a directory of banks <name>/{states.npy, tokens.npy, dt.npy}).

    python tools/validate/validate_group_reward.py --pool pool.npz --metric-cache $METRIC_CACHE \\
        --records $NAVMAX_RECORDS --scenes 8 --group 16 [--prev-states banks/] [--fast-map]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # navmax without installation

from navmax import GPUGroupRewardEvaluator  # noqa: E402
from navmax.cpu_reference import RewardConfig, _init_worker, _score_in_worker  # noqa: E402
from navmax.records import load_record  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=Path, required=True, help="npz: tokens + candidates [N, K, 8, 3]")
    parser.add_argument("--metric-cache", default=os.environ.get("NAVMAX_METRIC_CACHE"))
    parser.add_argument("--records", default=os.environ.get("NAVMAX_RECORDS"),
                        help="tensor records (default: $NAVMAX_RECORDS; none: the GPU side reads the metric cache)")
    parser.add_argument("--prev-states", type=Path, default=None, help="directory of previous-state banks (EC)")
    parser.add_argument("--scenes", type=int, default=2)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fast-map", action="store_true", help="install the banded map kernel first")
    return parser.parse_args()


def maximum(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def main() -> None:
    args = arguments()
    if args.metric_cache is None:
        raise SystemExit("--metric-cache (or $NAVMAX_METRIC_CACHE) is required")
    if args.fast_map:
        from navmax import install_fast_map
        install_fast_map()
    pool = np.load(args.pool, allow_pickle=True)
    available = None
    paths, source = None, None
    if args.prev_states is not None:
        sources = sorted(path.name for path in args.prev_states.iterdir() if (path / "states.npy").exists())
        if not sources:
            raise RuntimeError(f"no previous-state banks below {args.prev_states}")
        source = "human" if "human" in sources else sources[0]
        available = set(str(token) for token in np.load(args.prev_states / source / "tokens.npy"))
        paths = {name: str(args.prev_states / name) for name in sources}
    if args.records:
        cached = set(str(token) for token in load_record(Path(args.records) / "tokens.pt"))
        available = cached if available is None else available & cached
    rows = [i for i, token in enumerate(pool["tokens"])
            if available is None or str(token) in available][: args.scenes]
    if len(rows) != args.scenes:
        raise RuntimeError(f"only found {len(rows)} aligned scenes")
    cand = pool["candidates"]
    proposals = np.stack([cand[row, np.arange(args.group) % cand.shape[1]] for row in rows]).astype(np.float32)
    tokens = [str(pool["tokens"][row]) for row in rows]

    config = RewardConfig(metric_cache_path=args.metric_cache, reward_workers=1, prev_root_states_paths=paths,
                          keep_states=True, reward_gpu_load_workers=4, reward_gpu_scene_batch_size=args.scenes,
                          reward_gpu_cache_path=args.records)
    proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    _init_worker(config, proposal_sampling)
    cpu = [_score_in_worker((token, poses, source)) for token, poses in zip(tokens, proposals)]
    if any(result is None for result in cpu):
        raise RuntimeError("the CPU reference scorer failed; inspect its warning above")

    gpu = GPUGroupRewardEvaluator(config)
    gpu_results = gpu._score_gpu(tokens, torch.as_tensor(proposals, device=args.device), [source] * len(tokens))

    metric_keys = (
        "score", "no_at_fault_collisions", "drivable_area_compliance",
        "driving_direction_compliance", "traffic_light_compliance", "ego_progress",
        "time_to_collision_within_bound", "lane_keeping", "history_comfort",
    ) + (("two_frame_extended_comfort",) if paths else ())
    tolerance = {
        "score": 2e-6,
        "ego_progress": 2e-6,
        "history_comfort": 2e-6,
        "two_frame_extended_comfort": 2e-6,
    }
    worst = 0.0
    print(f"scenes={tokens} group={args.group} EC-source={source}")
    for key in metric_keys:
        differences = [maximum(a[key], b[key]) for a, b in zip(cpu, gpu_results) if key in a or key in b]
        value = max(differences) if differences else 0.0
        limit = tolerance.get(key, 1e-12)
        print(f"{key:36s} max_abs={value:.3e}  limit={limit:.1e}")
        worst = max(worst, value / limit)
    if worst > 1.0:
        raise SystemExit(f"FAIL: parity ratio {worst:.3g} exceeds 1")
    print("PASS: GPU group reward matches the CPU reference contract")


if __name__ == "__main__":
    main()
