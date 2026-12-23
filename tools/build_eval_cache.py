#!/usr/bin/env python3
"""Convert a NAVSIM metric cache into NavMax evaluation records (dense `[T, O, V]` observation, no agent tracks).

Same scoring content as `tools/build_records.py` (the evaluator and the rewards accept either layout and score them
identically); this is the layout the navtest parity numbers in docs/ACCURACY.md were produced with. Model input
features are not stored (`model_features` is empty).

    python tools/build_eval_cache.py --metric-cache $NAVTEST_METRIC_CACHE --output $NAVMAX_EVAL_RECORDS --workers 64
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_records import run  # noqa: E402
from navmax.records import build_eval_record  # noqa: E402

if __name__ == "__main__":
    run(__doc__, build_eval_record, "NAVMAX_EVAL_RECORDS")
