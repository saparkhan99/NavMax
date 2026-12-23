#!/usr/bin/env python3
"""Parity checks of NavMax.

reward    NavMax's `EPDMSReward` (and optionally `GPUGroupRewardEvaluator`) against the implementation NavMax was
          extracted from, on the same scenes and candidates: every output must be bit-identical (NaN == NaN).
          --reference-root is the checkout that provides `navsim.agents.ar_joint.rl_reward` (and, for --group-reward,
          `navsim.agents.pair_rl.gpu_pair_reward`); its `navsim` package must be the one on PYTHONPATH (it also
          serves as NavMax's devkit for the run). NavMax's own modules and records classes stay separate.
          Candidates are built from each scene's logged human trajectory: candidate 0 is the human poses, the others
          scale x / y per pose by (1 + sigma * N(0, 1)) (seeded), which yields passing and failing trajectories;
          the previous frame's human poses serve as prev_ego (extended comfort).

              PYTHONPATH=<NavMax>:<reference repo> python tools/parity_check.py reward --reference-root <reference repo> \\
                  --records $NAVMAX_RECORDS --frames frames.npz --scenes 64 --group 16 --device cuda [--fast]

csv       Per-scene comparison of two evaluator CSVs: `tools/score_trajectories.py` (NavMax) against
          `tools/score_trajectories_cpu.py` (official NAVSIM pdm_score + aggregation), or two runs of either.

              python tools/parity_check.py csv navmax.csv official.csv
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation

METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound", "lane_keeping",
           "history_comfort", "two_frame_extended_comfort")
# score column of each evaluator: (EPDMS*, corrected EPDMS)
SCORE_COLUMNS = {"navmax": ("score_epdms_star", "score_epdms_corrected"), "official": ("score", "score_official")}


def _same(a, b):
    """bit-identical, NaN == NaN; (equal, max |a - b| over finite entries, #differing entries)"""
    import torch
    a, b = a.detach().cpu(), b.detach().cpu()
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, float("inf"), -1
    nan_a, nan_b = torch.isnan(a) if a.is_floating_point() else torch.zeros_like(a, dtype=torch.bool), \
        torch.isnan(b) if b.is_floating_point() else torch.zeros_like(b, dtype=torch.bool)
    diff = (a != b) & ~(nan_a & nan_b)
    ok = ~(nan_a | nan_b)
    gap = float((a[ok].double() - b[ok].double()).abs().max()) if ok.any() else 0.0
    return not bool(diff.any()), gap, int(diff.sum())


def _candidates(records, tokens, group, sigma, seed):
    import torch
    rng = np.random.default_rng(seed)
    human = np.stack([np.asarray(records[t].human_relative_poses, np.float64) for t in tokens])   # [B, 8, 3]
    f = 1 + sigma * rng.standard_normal((len(tokens), group, 8, 2))
    f[:, 0] = 1.0
    ego = np.repeat(human[:, None], group, 1)
    ego[..., :2] *= f
    return torch.as_tensor(ego, dtype=torch.float32)


def run_reward(a):
    import torch

    # ---- NavMax side
    import navmax
    from navmax.records import PackedSceneReader
    if a.fast:
        navmax.install_fast_map()
    ours = navmax.EPDMSReward(a.records, a.frames, agents="gt", device=a.device, score_chunk=a.score_chunk,
                              use_ec=True)

    # ---- reference side (original module names; records read by its own reader)
    root = Path(a.reference_root).resolve()
    import navsim
    if root not in Path(navsim.__file__).resolve().parents:
        raise SystemExit(f"the imported navsim package ({navsim.__file__}) is not the reference checkout's; put "
                         f"{root} on PYTHONPATH (after NavMax) so that both sides share its navsim devkit")
    ref_mod = importlib.import_module("navsim.agents.ar_joint.rl_reward")
    if a.fast:
        sys.path.insert(0, str(root / "scripts/rwm"))
        importlib.import_module("fast_gpu_scorer").install()
    ref = ref_mod.EPDMSReward(a.records, a.frames, agents="gt", device=a.device, score_chunk=a.score_chunk,
                              use_ec=True)

    reader = PackedSceneReader(a.records, lru_size=10 ** 6)
    have = set(reader.tokens)
    linked = [t for t in sorted(ours.prev) if t in have and ours.prev[t][0] in have]
    unlinked = [t for t in sorted(have) if t not in ours.prev]
    n_link = a.scenes - a.scenes // 4
    tokens = linked[:n_link] + unlinked[:a.scenes - n_link]
    if len(tokens) < a.scenes:
        tokens += [t for t in linked[n_link:] if t not in tokens][:a.scenes - len(tokens)]
    recs = {t: reader.get(t) for t in set(tokens) | {ours.prev[t][0] for t in tokens if t in ours.prev}}
    ego = _candidates(recs, tokens, a.group, a.sigma, a.seed)
    prev_ego = {ours.prev[t][0]: torch.as_tensor(np.asarray(recs[ours.prev[t][0]].human_relative_poses), dtype=torch.float32)
                for t in tokens if t in ours.prev}

    report, ok = {}, True
    for lo in range(0, len(tokens), a.call):
        ts = tokens[lo:lo + a.call]
        x = ego[lo:lo + a.call].to(a.device)
        r_ours, r_ref = ours(ts, x, prev_ego), ref(ts, x, prev_ego)
        for key, value in r_ours.items():
            same, gap, count = _same(value, r_ref[key])
            entry = report.setdefault(key, dict(identical=True, max_abs_diff=0.0, differing=0))
            entry["identical"] &= same
            entry["max_abs_diff"] = max(entry["max_abs_diff"], gap)
            entry["differing"] += max(count, 0)
            ok &= same
    sub = torch.cat([ours(tokens[lo:lo + a.call], ego[lo:lo + a.call].to(a.device), prev_ego)["subscores"]
                     for lo in range(0, len(tokens), a.call)]) if a.summary else None
    summary = dict(scenes=len(tokens), candidates=len(tokens) * a.group, device=a.device, fast=a.fast,
                   scenes_with_ec=sum(t in ours.prev for t in tokens))
    if sub is not None:
        names = ref_mod.SUBSCORES
        summary["subscore_means"] = {n: float(torch.nanmean(sub[..., i].double())) for i, n in enumerate(names)}
    print(json.dumps(dict(summary=summary, EPDMSReward=report), indent=1))

    if a.group_reward:
        ok &= run_group_reward(a, tokens, ego)
    print("PASS: bit-identical" if ok else "FAIL: outputs differ")
    return 0 if ok else 1


def run_group_reward(a, tokens, ego):
    """GPUGroupRewardEvaluator._score_gpu (per-scene result dicts) against the reference evaluator."""
    import torch
    from navmax import GPUGroupRewardEvaluator
    from navmax.cpu_reference import RewardConfig
    ref_mod = importlib.import_module("navsim.agents.pair_rl.gpu_pair_reward")
    cfg_mod = importlib.import_module("navsim.agents.pair_rl.pair_config")
    common = dict(metric_cache_path=a.metric_cache, reward_workers=1, reward_gpu_load_workers=4,
                  reward_gpu_scene_batch_size=a.score_chunk, reward_gpu_cache_path=a.records)
    ours = GPUGroupRewardEvaluator(RewardConfig(**common))
    ref = ref_mod.GPUGroupRewardEvaluator(cfg_mod.PaIRRLConfig(reward_backend="gpu", pwnc_head=False, twdac_head=False,
                                                               selector_weight=0.0, **common))
    ok, worst = True, {}
    for lo in range(0, len(tokens), a.call):
        ts = tokens[lo:lo + a.call]
        x = ego[lo:lo + a.call].to(a.device)
        r_ours = ours._score_gpu(ts, x, [None] * len(ts))
        r_ref = ref._score_gpu(ts, x, [None] * len(ts))
        for d_ours, d_ref in zip(r_ours, r_ref):
            if set(d_ours) != set(d_ref):
                ok = False
                worst["key_mismatch"] = sorted(set(d_ours) ^ set(d_ref))
            for key in set(d_ours) & set(d_ref):
                u, v = np.asarray(d_ours[key], np.float64), np.asarray(d_ref[key], np.float64)
                same = u.shape == v.shape and bool(np.all((u == v) | (np.isnan(u) & np.isnan(v))))
                ok &= same
                if not same:
                    worst[key] = worst.get(key, 0) + 1
        rw_ours, valid_ours, _ = ours(ts, x)
        rw_ref, valid_ref, _ = ref(ts, x)
        same = torch.equal(rw_ours.cpu(), rw_ref.cpu()) and torch.equal(valid_ours.cpu(), valid_ref.cpu())
        ok &= same
        if not same:
            worst["rewards"] = worst.get("rewards", 0) + 1
    print(json.dumps(dict(GPUGroupRewardEvaluator=dict(identical=ok, differing_keys=worst))))
    return ok


def run_csv(a):
    import pandas as pd

    def load(path):
        df = pd.read_csv(path)
        df = df[df["token"] != "average_all_frames"]
        kind = "navmax" if "score_epdms_star" in df else "official"
        star, corrected = SCORE_COLUMNS[kind]
        if corrected not in df:
            # a CSV of NAVSIM's own run_pdm_score: recompose the corrected EPDMS from its metric columns
            ec = df["two_frame_extended_comfort"].to_numpy(dtype=float)
            ok = np.isfinite(ec)
            num = (5 * df["ego_progress"] + 5 * df["time_to_collision_within_bound"] + 2 * df["lane_keeping"]
                   + 2 * df["history_comfort"]).to_numpy(dtype=float) + np.where(ok, 2 * np.nan_to_num(ec), 0.0)
            gates = df[list(METRICS[:4])].astype(float).prod(axis=1).to_numpy(dtype=float)
            df = df.assign(**{corrected: gates * num / np.where(ok, 16.0, 14.0)})
        df = df.rename(columns={star: "EPDMS*", corrected: "EPDMS"})
        if "valid" in df:
            df = df[df["valid"].astype(str).str.lower() == "true"]
        return df.set_index("token"), kind

    x, kx = load(a.first)
    y, ky = load(a.second)
    common = x.index.intersection(y.index)
    out = dict(first=f"{a.first} ({kx}, {len(x)} scenes)", second=f"{a.second} ({ky}, {len(y)} scenes)",
               common_scenes=len(common), metrics={})
    for m in METRICS + ("EPDMS*", "EPDMS"):
        u = x.loc[common, m].to_numpy(np.float64)
        v = y.loc[common, m].to_numpy(np.float64)
        both = np.isfinite(u) & np.isfinite(v)
        out["metrics"][m] = dict(
            mean_first=float(np.nanmean(u) * (100 if m.startswith("EPDMS") else 1)),
            mean_second=float(np.nanmean(v) * (100 if m.startswith("EPDMS") else 1)),
            differing=int((u[both] != v[both]).sum()), nan_mismatch=int((np.isfinite(u) != np.isfinite(v)).sum()),
            max_abs_diff=float(np.abs(u[both] - v[both]).max()) if both.any() else 0.0)
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("reward", help="NavMax EPDMSReward vs the original implementation (bit identity)")
    r.add_argument("--reference-root", required=True, help="checkout providing navsim.agents.ar_joint.rl_reward")
    r.add_argument("--records", required=True, help="tensor record directory (tokens.pt + <token>.pt)")
    r.add_argument("--frames", required=True, help="frame index npz (tools/build_frame_index.py)")
    r.add_argument("--scenes", type=int, default=64)
    r.add_argument("--group", type=int, default=16)
    r.add_argument("--sigma", type=float, default=0.2, help="relative x / y perturbation of the candidates")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--call", type=int, default=32, help="scenes per reward call")
    r.add_argument("--score-chunk", type=int, default=8)
    r.add_argument("--device", default="cuda")
    r.add_argument("--fast", action="store_true", help="install the banded map kernel on both sides")
    r.add_argument("--summary", action="store_true", help="also print the sub-score means")
    r.add_argument("--group-reward", action="store_true",
                   help="also compare GPUGroupRewardEvaluator (needs --metric-cache)")
    r.add_argument("--metric-cache", default=None)
    c = sub.add_parser("csv", help="per-scene comparison of two evaluator CSVs")
    c.add_argument("first")
    c.add_argument("second")
    a = p.parse_args()
    if a.mode == "reward":
        if a.group_reward and not a.metric_cache:
            p.error("--group-reward needs --metric-cache")
        sys.exit(run_reward(a))
    run_csv(a)


if __name__ == "__main__":
    main()
