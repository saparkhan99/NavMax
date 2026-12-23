"""Score every candidate trajectory of every scene with NavMax: EPDMS and its nine sub-scores.

Use it to label candidates for a learned scorer, to measure how good a planner's candidate set is, or to compare a
scorer network's pick with the best candidate it could have picked.

Input npz:  tokens [N] (NAVSIM scene tokens), candidates [N, K, 8, 3] (x, y, heading at 0.5 s, ego rear-axle frame),
            optionally selected [N] (the index a planner picked in each scene);
            or, with --variations K, a single-trajectory file (tokens, trajectories [N, 8, 3], e.g. from
            tools/dump_agent_trajectories.py): each scene's candidates are then its trajectory plus K - 1 random
            variations (x and y scaled by 1 + 0.1 N(0, 1) each), and "selected" is the original trajectory.
Output npz: tokens, epdms [N, K], subscores [N, K, 9] in the order of navmax.reward.SUBSCORES.

    python examples/score_candidates.py --pool pool.npz --records $NAVMAX_RECORDS --out pool_scores.npz
    python examples/score_candidates.py --pool ltf_navtest.npz --variations 64 --records $NAVMAX_RECORDS --out ltf64.npz

Extended comfort (EC) compares a trajectory with the one driven 0.5 s earlier, which a candidate set alone does not
define, so EC is left out here (EPDMS with weights / 14).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation

from navmax import EPDMSReward, install_fast_map  # noqa: E402
from navmax.reward import SUBSCORES  # noqa: E402


def variations(traj, k, seed, sigma=0.1):
    """[N, 8, 3] -> [N, k, 8, 3]: the trajectory, then k - 1 copies with x scaled by a and y by b (a, b = 1 + sigma
    N(0, 1), one pair per copy); headings follow the same linear map."""
    g = torch.Generator().manual_seed(seed)
    ab = 1 + sigma * torch.randn((traj.shape[0], k, 1, 2), generator=g)
    ab[:, 0] = 1.0
    out = traj[:, None].repeat(1, k, 1, 1)
    out[..., 0], out[..., 1] = out[..., 0] * ab[..., 0], out[..., 1] * ab[..., 1]
    out[..., 2] = torch.atan2(ab[..., 1] * torch.sin(traj[:, None, :, 2]), ab[..., 0] * torch.cos(traj[:, None, :, 2]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--records", type=Path, default=os.environ.get("NAVMAX_RECORDS"),
                   help="NavMax records of the split (tools/build_records.py; default: $NAVMAX_RECORDS)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--scenes-per-call", type=int, default=64)
    p.add_argument("--score-chunk", type=int, default=8, help="scenes per scorer call: GPU memory only, same scores")
    p.add_argument("--variations", type=int, default=0, help="build K candidates from a single-trajectory file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    install_fast_map()                                  # banded map test: identical results, faster
    pool = np.load(a.pool, allow_pickle=True)
    n = len(pool["tokens"]) if not a.limit else min(a.limit, len(pool["tokens"]))
    tokens = [str(t) for t in pool["tokens"][:n]]
    if a.variations:
        selected = np.zeros(n, dtype=np.int64)
        candidates = variations(torch.from_numpy(np.asarray(pool["trajectories"][:n], dtype=np.float32)), a.variations, a.seed)
    else:
        selected = np.asarray(pool["selected"][:n], dtype=np.int64) if "selected" in pool.files else None
        candidates = torch.from_numpy(np.asarray(pool["candidates"][:n], dtype=np.float32))
    reward = EPDMSReward(str(a.records), device=a.device, score_chunk=a.score_chunk)

    epdms, subscores, t0 = [], [], time.time()
    for lo in range(0, n, a.scenes_per_call):
        out = reward(tokens[lo:lo + a.scenes_per_call], candidates[lo:lo + a.scenes_per_call].to(a.device))
        epdms.append(out["score"].cpu().numpy())
        subscores.append(out["subscores"].cpu().numpy())
        print(f"{min(lo + a.scenes_per_call, n)}/{n} scenes", flush=True)
    epdms, subscores = np.concatenate(epdms), np.concatenate(subscores)
    np.savez(a.out, tokens=np.array(tokens), epdms=epdms, subscores=subscores)

    k = candidates.shape[1]
    print(f"\n{n} scenes x {k} candidates in {time.time() - t0:.1f} s -> {a.out}")
    print(f"mean candidate EPDMS        {100 * epdms.mean():.2f}")
    print(f"best candidate per scene    {100 * epdms.max(1).mean():.2f}   (oracle pick)")
    if selected is not None:
        print(f"planner's pick              {100 * epdms[np.arange(n), selected].mean():.2f}")
    for i, name in enumerate(SUBSCORES[:-1]):
        print(f"  {name:4s} mean over candidates  {np.nanmean(subscores[..., i]):.4f}")


if __name__ == "__main__":
    main()
