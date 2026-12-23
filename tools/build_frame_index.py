#!/usr/bin/env python3
"""
Frame index of a record directory, for `EPDMSReward(frames=...)`: token -> log, start time, frame type, split, and the
previous frame of the same log (0 < dt < 0.55 s, NAVSIM's `infer_start_adjacent_mapping` rule; both frames ORIGINAL),
which two-frame extended comfort pairs with.

    python tools/build_frame_index.py --records $NAVMAX_RECORDS --out frames.npz [--workers 64]

Reads log name / start time / frame type from the records themselves. Output npz: tokens, logs, start_time, original
(frame type ORIGINAL), split ("train" / "val" / "" from --split-yaml's train_logs / val_logs), prev ("" if none),
prev_dt (NaN if none). --split-yaml defaults to NAVSIM's
navsim/planning/script/config/training/default_train_val_test_log_split.yaml when present.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation


def _read(path):
    torch.set_num_threads(1)
    from navsim.common.enums import SceneFrameType
    from navmax.records import load_record
    r = load_record(path)
    return r.token, r.log_name, float(r.start_time), r.frame_type == SceneFrameType.ORIGINAL


def _default_split():
    try:
        import navsim
    except ImportError:
        return None
    path = Path(navsim.__file__).parent / "planning/script/config/training/default_train_val_test_log_split.yaml"
    return path if path.is_file() else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, default=os.environ.get("NAVMAX_RECORDS"),
                   help="record directory (default: $NAVMAX_RECORDS)")
    p.add_argument("--split-yaml", type=Path, default=None, help="yaml with train_logs / val_logs lists")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=64)
    args = p.parse_args()
    if args.records is None:
        p.error("--records (or $NAVMAX_RECORDS) is required")
    from navmax.records import load_record

    tokens = [str(t) for t in load_record(args.records / "tokens.pt")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_read, [args.records / f"{t}.pt" for t in tokens], chunksize=64))
    tok = np.array([r[0] for r in rows])
    logs = np.array([r[1] for r in rows])
    start = np.array([r[2] for r in rows], np.float64)
    original = np.array([r[3] for r in rows], bool)

    split_path = args.split_yaml or _default_split()
    if split_path is not None:
        split_cfg = yaml.safe_load(Path(split_path).read_text())
        train_logs, val_logs = set(split_cfg["train_logs"]), set(split_cfg["val_logs"])
    else:
        train_logs, val_logs = set(), set()
    split = np.array(["train" if l in train_logs else "val" if l in val_logs else "" for l in logs])

    prev = np.full(len(tok), "", dtype=tok.dtype)
    prev_dt = np.full(len(tok), np.nan)
    order = np.lexsort((start, logs))
    for a, b in zip(order[:-1], order[1:]):
        if logs[a] == logs[b] and original[a] and original[b]:
            dt = start[b] - start[a]
            if 0 < dt < 0.55:
                prev[b], prev_dt[b] = tok[a], dt
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, tokens=tok, logs=logs, start_time=start, original=original, split=split, prev=prev,
             prev_dt=prev_dt)
    print(f"{len(tok)} frames: train {int((split == 'train').sum())}, val {int((split == 'val').sum())}, "
          f"unsplit {int((split == '').sum())}; with a previous frame {int((prev != '').sum())} -> {args.out}")


if __name__ == "__main__":
    main()
