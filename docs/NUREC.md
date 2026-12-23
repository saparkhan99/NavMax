# NavMax-NuRec (`exp/nurec-fast-batched`)

NavMax-NuRec accelerates NuRec / AlpaSim simulation and scoring on GPU while remaining 100% backward-compatible with
vanilla NAVSIM v2.2 records (`nurec_data=None`).

## What is added
- **GPU linear MPC + dynamic bicycle simulator** (`navmax.mpc_simulator.TorchNuRecMPCSimulator`, opt-in via
  `EPDMSReward(..., simulator="nurec_mpc")`): pure-GPU port of AXE's `NuRecSimulator` using O(N) block-Toeplitz `s_u`,
  Cholesky factorization, fused `float64` Triton ADMM QP solver with zero-copy `active_idx` indirection, and fused
  `float64` Triton RK2 vehicle advance (zero GPU→CPU syncs during rollout).
- **Per-scene vehicle parameters** (`vehicle_params` in `V4SceneCache`): body width, length, rear-axle-to-center, and
  wheelbase are read from each scene's `MetricCache` and applied in both simulation and scoring.
- **Batched GPU bumper-based at-fault collision** (`navmax.nurec.score_bumper_collision_batch_gpu`): exact
  Minkowski-sum rounded-rectangle intersection on GPU (`vehicle_corner_roundness = 0.5`), computing each actor's
  corner-rounding radius directly from its rectangle edge lengths (immune to unsorted `obs_actor_radius` caches;
  `extract_nurec_scene_data` also sorts tokens for newly built records). Pairs inside the ~1.2 mm Shapely
  `buffer(quad_segs=16)` chord-sagitta band `[cos(pi/64) * thr, thr]` (~0.01% of pairs) are resolved with exact
  Shapely `_round_corners` to guarantee bit-exact `float16` parity.
- **Batched GPU road-edge DAC + 3D road levels** (`navmax.nurec.score_road_edge_dac_batch_gpu`): Triton/PyTorch
  segment-to-eroded-body distance screen, flat-scene bypass, fused 3D overpass level scan (`3.0 m` elevation gate),
  pure-GPU single-lane containment rescue, and cached Shapely `PreparedGeometry` / `unary_union` fallback.
- **Batched GPU GT-path 4 m corridor progress** (`navmax.nurec.score_gt_progress_batch_gpu`): zero-sync vectorized
  polyline projection with 4 m longitudinal extension, first-contact + 4 m lateral corridor cutoffs, and 80% full-mark
  normalization.
- **GPU-resident scene caching:** `NuRecGPUData` cached in `ResidentReader` (LRU cache in `PackedSceneReader`).
- **Score aggregation:** `NC * DAC * EP` with human penalty filter (`nurec_mode="auto"` auto-detects NuRec records;
  `"vanilla"` forces standard NAVSIM v2.2).

## Parity and Speedup

### 8,192-Vocab Parity (4 NuRec `26.01` clips x 8,192 = `32,768` trajs vs. CPU `pdm_score_full_v2`)

| Metric | Mean (GPU) | Mean (CPU) | `fp16` exact | Parity (`\|diff\| <= 1e-3`) | Mean `\|diff\|` | Max `\|diff\|` |
|---|---:|---:|---:|---:|---:|---:|
| Composite Score (`NC * DAC * EP`) | 0.41045 | 0.41044 | 100.00% (0/32,768) | 100.00% | `3.17e-5` | `2.44e-4` |
| NC | 0.67175 | 0.67175 | 100.00% (0/32,768) | 100.00% | `0.00e+0` | `0.00e+0` |
| DAC | 0.88724 | 0.88724 | 100.00% (0/32,768) | 100.00% | `0.00e+0` | `0.00e+0` |
| EP | 0.51631 | 0.51631 | 100.00% (0/32,768) | 100.00% | `5.09e-5` | `2.44e-4` |

`max|diff| = 2.44e-4` is 0.5 ULP of `float16` (the output dtype of AXE's `pdm_score_full_v2`). `TorchNuRecMPCSimulator`
alone vs. AXE `NuRecSimulator` on clip 3 (8,194 rollouts): `max_xy = 5.75e-8 m`, `0 / 8,192` metric diffs.

### Full `26.01` Benchmark (All `122` clips x `8,192` vocab = `999,424` trajectories)

| Configuration | MPC | Scoring | Total | VRAM/GPU |
|---|---:|---:|---:|---:|
| AXE CPU (`32` cores) + `1x H200` MPC\* | `2,109.8 s` | `221.5 s` | `2,331.4 s` (38.9 min) | ~1 GB |
| AXE CPU (`128` cores) + `4x H200` MPC\* | `527.5 s` | `136.7 s` | `664.2 s` (11.1 min) | ~1 GB |
| NavMax-NuRec (`1x H200`, `B=1`) | `274.5 s` | `78.2 s` | `354.3 s` (5.9 min) | `3.8 GB` |
| NavMax-NuRec (`1x H200`, `B=12`) | `197.8 s` | `135.8 s` | `336.9 s` (5.6 min) | `28.4 GB` |
| **NavMax-NuRec (`4x H200`, `B=1`)** | `84.4 s` | **`34.0 s`** | **`107.9 s` (1.8 min)** | **`3.4 GB`** |
| NavMax-NuRec (`4x H200`, `B=12`) | **`54.5 s`** | `57.9 s` | `111.3 s` (1.9 min) | `28.1 GB` |

*\*AXE MPC time measured across 16 clips (`17.29 s/clip`) and scaled to 122 clips; all CPU scoring and NavMax-NuRec rows
are measured across all 122 clips. Projected for `26.04` (`1,551` clips, `12.7M` trajs): `~8.2 hrs` (`1x H200 + 32c`) /
`~2.3 hrs` (`4x H200 + 128c`) vs. `~18.7 min` (`4x H200`, `B=12` MPC + `B=1` score).*

- **Triton compiler note:** First-time Triton kernel compilation requires `gcc` (`export CC=/path/to/gcc` if
  `/usr/bin/gcc` is absent); `_triton_available()` automatically falls back to PyTorch on CPU or when no compiler/cache
  is available.
- **Building NuRec records:** NuRec metric caches pickle NuRec-extended `MetricCache` classes, so run
  `tools/build_records.py` with `PYTHONPATH=/path/to/nurec_navsim_fork` on the Python path.
- **CPU OpenBLAS note:** On some high-core Linux servers, multi-threaded OpenBLAS `np.linalg.pinv` inside
  `batch_lqr_utils.py` returns corrupted velocity profiles on the 40x40 normal matrix; CPU reference validation should
  verify `np.linalg.pinv` against `torch.linalg.pinv` or `np.linalg.solve`.
