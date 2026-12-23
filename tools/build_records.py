#!/usr/bin/env python3
"""Convert a NAVSIM metric cache into NavMax tensor records (training layout: ragged observation + agent tracks).

Each scene becomes <output>/<token>.pt (`navmax.v4_cache.V4SceneCache`, see `navmax.records`), plus a `tokens.pt`
index written at the end. Conversion is lossless (exact polygon vertices, no rasterisation). Existing records are
skipped, so an interrupted build resumes; records are published atomically.

    python tools/build_records.py --metric-cache $METRIC_CACHE --output $NAVMAX_RECORDS --workers 64

These records serve every NavMax entry point (EPDMSReward, GPUGroupRewardEvaluator, tools/score_trajectories.py).
navtrain: ~103k scenes, ~150 GiB.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation

from navmax.cpu_reference import MetricCacheReader  # noqa: E402
from navmax.records import build_tree_record, save_atomic  # noqa: E402

_READER = None
_OUTPUT = None
_BUILD = None


def _worker_init() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _build_one(token: str) -> tuple[str, int]:
    path = _OUTPUT / f"{token}.pt"
    if path.exists():
        return token, path.stat().st_size
    save_atomic(_BUILD(token, _READER.get(token)), path)
    return token, path.stat().st_size


def run(description: str, build, default_output_env: str | None) -> None:
    global _READER, _OUTPUT, _BUILD
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric-cache", type=Path, default=os.environ.get("NAVMAX_METRIC_CACHE"),
                        help="NAVSIM metric cache directory (default: $NAVMAX_METRIC_CACHE)")
    parser.add_argument("--output", type=Path,
                        default=os.environ.get(default_output_env) if default_output_env else None,
                        help=f"record directory" + (f" (default: ${default_output_env})" if default_output_env else ""))
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tokens-npy", type=Path, default=None, help="optional .npy token subset")
    args = parser.parse_args()
    if args.metric_cache is None or args.output is None:
        parser.error("--metric-cache and --output are required")
    _READER = MetricCacheReader(str(args.metric_cache), lru_size=1)
    _OUTPUT = args.output
    _BUILD = build
    _OUTPUT.mkdir(parents=True, exist_ok=True)
    tokens = sorted(_READER.tokens)
    if args.tokens_npy is not None:
        requested = set(str(token) for token in np.load(args.tokens_npy))
        tokens = [token for token in tokens if token in requested]
    if args.limit:
        tokens = tokens[:args.limit]
    total_bytes = 0
    # fork: the token -> path index is inherited copy-on-write by the workers
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork"),
                             initializer=_worker_init) as pool:
        for _, size in tqdm(pool.map(_build_one, tokens, chunksize=1), total=len(tokens)):
            total_bytes += size
    save_atomic(tokens, _OUTPUT / "tokens.pt")
    print(f"wrote {len(tokens)} records to {_OUTPUT} ({total_bytes / 2**30:.2f} GiB)")


if __name__ == "__main__":
    run(__doc__, build_tree_record, "NAVMAX_RECORDS")
