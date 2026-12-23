# NuRec Scoring Support (`exp/nurec-rules`)

NavMax supports NuRec metric caches on GPU while remaining 100% backward-compatible with vanilla NAVSIM v2.2 records (`nurec_data=None`).

## What is added
- **Per-scene vehicle parameters** (`vehicle_params` in `V4SceneCache`): body width, length, rear-axle-to-center, and wheelbase are read from each scene's `MetricCache` and applied in both `TorchPDMSimulator` and geometry/scoring.
- **Bumper-based at-fault collision** (`navmax.nurec.score_bumper_collision_gpu`): exact Minkowski-sum rounded-rectangle intersection on GPU (`vehicle_corner_roundness = 0.5`), classifying front/flank contacts as at-fault and rear-bumper-only contacts as non-at-fault while stopping progress at first contact.
- **Road-edge drivable area compliance + 3D road levels** (`navmax.nurec.score_road_edge_dac_gpu`): vectorized GPU segment-to-eroded-body distance screen, flat-scene bypass, batched GPU 3D overpass level resolution (`3.0 m` elevation gate), and GPU 8-point lane pre-screen + Shapely union rescue for edges running inside lanes.
- **GT-path 4 m corridor progress** (`navmax.nurec.score_gt_progress_gpu`): vectorized GPU polyline projection with 4 m longitudinal extension, first-contact + 4 m lateral corridor cutoffs (`mode="zero"`, `scan="full"`), and 80% full-mark normalization.
- **Score aggregation:** `NC * DAC * EP` with human penalty filter (`nurec_mode="auto"` auto-detects NuRec records; `"vanilla"` forces standard NAVSIM v2.2).

## Parity and Speedup (NVIDIA H200 vs 1-core NuRec CPU, `log_replay`)

| Suite | Scenes / Trajs | Score Parity (`|diff| <= 1e-3`) | NC | DAC | EP | Max `|Score diff|` |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla NAVSIM v2.2 (26.01, all 8 metrics) | 122 | 100.00% (0/122) | 100.00% | 100.00% | 100.00% | `1.94e-7` |
| NuRec 26.01 (`il`, `NC x DAC x EP`) | 122 | 100.00% (0/122) | 100.00% | 100.00% | 100.00% | `2.70e-7` |
| NuRec 26.04 (`d04il`, `NC x DAC x EP`) | 1,551 | 99.94% (1/1,551) | 100.00% | 100.00% | 99.94% | `2.29e-3` |
| Multi-candidate (`26.01`, 20 scenes x `G=64`) | 1,280 | 100.00% (0/1,280) | 100.00% | 100.00% | 100.00% | `2.96e-8` |

- **Speedup (H200 GPU vs 1-core CPU):** `G=64` (1,280 trajs): **2.30 s** (`556 trajs/s`) vs **11.03 s** (`116 trajs/s`) = **4.8x**; `G=256` (5,120 trajs): **6.14 s** (**833 trajs/s**, ~7.2x).
- **Remaining diff:** 1 of 1,551 scenes in 26.04 (`acf7df2674`, `GPU=0.2476` vs `CPU=0.2499`, `|diff|=0.0023`), a borderline `5.0 m` GT-path length / timestep boundary.
- **Building NuRec records:** NuRec metric caches pickle NuRec-extended `MetricCache` classes, so run `tools/build_records.py` with `PYTHONPATH=/path/to/nurec_navsim_fork` on the Python path.
- **CPU OpenBLAS note:** On some high-core Linux servers, multi-threaded OpenBLAS `np.linalg.pinv` inside `batch_lqr_utils.py` returns corrupted velocity profiles on the 40x40 normal matrix; CPU reference validation should verify `np.linalg.pinv` against `torch.linalg.pinv` or `np.linalg.solve`.
