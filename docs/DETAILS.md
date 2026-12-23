# NavMax: details

Reference material behind the [README](../README.md): the two aggregates, environment variables, the public API,
the tools, and the NAVSIM version NavMax was validated against.

## EPDMS\* and corrected EPDMS

The two aggregates differ only in how the human penalty filter enters the score:

- **EPDMS\*** follows NAVSIM v2.2's `compute_final_scores`. It rebuilds the score from fields that the v2.2 human filter does not update, so metrics the filter rescues still count against the aggregate.
- **Corrected EPDMS** recomposes the score from the human-filtered metric columns: `NC·DAC·DDC·TLC·(5 EP + 5 TTC + 2 LK + 2 HC + 2 EC)/16`, or `/14` when the frame has no predecessor and therefore no EC.

## Environment variables

| Variable | Meaning |
|---|---|
| `OPENSCENE_DATA_ROOT`, `NUPLAN_MAPS_ROOT`, `NAVSIM_EXP_ROOT` | NAVSIM's own data and experiment roots. |
| `NAVSIM_DEVKIT_ROOT` | the NAVSIM devkit checkout; NAVSIM's Hydra configs read it, so `tools/dump_agent_trajectories.py` needs it. |
| `NAVMAX_METRIC_CACHE` | NAVSIM metric cache of a split, built by NAVSIM's `run_metric_caching.py`. |
| `NAVMAX_RECORDS` | NavMax tensor records of a split. |
| `NAVMAX_EVAL_RECORDS` | Optional dense evaluation records (`tools/build_eval_cache.py`). |
| `NAVMAX_BENCH_POOL` | Candidate pool for the benchmark (`tools/bench.py`). |

Every tool also accepts these values as command-line arguments.

## Public API

```python
from navmax import EPDMSReward, GPUGroupRewardEvaluator, PackedSceneReader, install_fast_map
```

### `EPDMSReward`

```python
EPDMSReward(records: str, frames: str | None = None, agents: str = "gt", device: str = "cuda",
            load_workers: int = 16, score_chunk: int = 8, use_ec: bool = True)
__call__(tokens, ego, prev_ego=None, imagined=None)
    -> {"score", "subscores", "has_ec", "human_nc_ttc"}
```

- `frames` is the frame index of `tools/build_frame_index.py` (each scene's previous frame in its log). It is needed
  only for extended comfort (EC): pass `prev_ego = {previous token: [8, 3] trajectory driven there}`, and every scene
  whose previous frame is in `prev_ego` is scored with EC (`/ 16`); the others, and every scene when `frames` is None,
  are scored without it (`/ 14`).
- Only the logged agents are supported: `agents="gt"`, and `imagined` must be None.
- `human_nc_ttc` holds the human trajectory's raw NC and TTC, shape `[B, 2]`.
- Results do not depend on `score_chunk` (scenes per batched scorer call); it only sets memory use.
- The attributes `reader`, `prev`, `pool` and `score_chunk`, and the methods `_load(tokens)` and `_score(states, caches, imagined)`, can be replaced or overridden, for example to retry a chunk that runs out of memory in halves.

### `GPUGroupRewardEvaluator`

```python
GPUGroupRewardEvaluator(config: navmax.cpu_reference.RewardConfig,
                        trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5),
                        proposal_sampling=TrajectorySampling(num_poses=40, interval_length=0.1))
__call__(tokens, proposals [B, G, 8, 3], root_sources=None)
    -> (rewards [B, G], valid [B], metrics: dict)
```

- It has the same interface as the CPU reference `navmax.cpu_reference.GroupRewardEvaluator`.
- In this group contract, EP is normalised over the whole group (PDM reference, human and all candidates), not per candidate. Set `RewardConfig.reward_gpu_official_independent=True` to normalise each candidate against the PDM reference only, as NAVSIM's per-trajectory calls do.
- EC can come from stored previous-state banks (`ec_reference="root"`) or from the predecessor frame's best candidate in the same call (`"previous_choice"`).

### `PackedSceneReader`

```python
PackedSceneReader(directory: str, lru_size: int = 256)
```

A thread-safe LRU reader of tensor records with `.tokens`, `get(token)` and `token in reader`.

### `install_fast_map`

```python
install_fast_map() -> original_function
```

Routes `navmax.map_scorer`'s map containment through the banded kernel. The same function is available as `navmax.fast_map.install`. Importing `navmax` patches nothing.

### `navmax.records`

- `load_record(path)`: always load records with this function, not a bare `torch.load`. See [Record compatibility](#record-compatibility).
- `ResidentReader(root, tokens, prev_tokens, dev, fast_gpu_scorer=None, workers=16)`
- `HybridReader(resident, disk, fast_gpu_scorer=None, keep=2048)`
- `build_tree_record(token, metric_cache)` and `build_eval_record(token, metric_cache)`
- `save_atomic(obj, path)`

### Lower-level modules

- `navmax.simulator`: `TorchPDMSimulator`, `interpolate_relative_poses_torch`
- `navmax.full_scorer`: `score_scenes_full_gpu`, `score_scene_full_gpu`, `two_frame_extended_comfort_gpu`, `adjacent_extended_comfort_gpu`
- `navmax.map_scorer`: `score_map_metrics`, `score_map_metrics_batch`, `HybridGPUPDMScorer`
- `navmax.cpu_reference`: `RewardConfig`, `GroupRewardEvaluator`, `score_trajectory_group`, `MetricCacheReader`

### Record compatibility

Records written by the research code NavMax was extracted from pickle their classes under NAVSIM module paths (`navsim.planning.simulation.planner.pdm_planner.scoring.{gpu_pdm_scorer,gpu_pdm_v4_cache,torch_pdm_full_scorer}`). `load_record`, and every NavMax reader, maps those paths to `navmax.{map_scorer,v4_cache,full_scorer}`, so existing record directories load unchanged. A bare `torch.load` of such a record either fails or returns the research classes.

## Tools

| Tool | Purpose |
|---|---|
| `tools/build_records.py` | Metric cache → tensor records (training layout: ragged observation + agent tracks). |
| `tools/build_eval_cache.py` | Metric cache → evaluation records (dense observation). Same scores. |
| `tools/build_frame_index.py` | Records → frame index (predecessor frame, dt, train/val split) for `EPDMSReward`. |
| `tools/dump_agent_trajectories.py` | Runs a NAVSIM agent (hydra config + checkpoint) on a split and writes a trajectory file. |
| `tools/score_trajectories.py` (`.sh`) | NavMax GPU EPDMS of a trajectory file. Outputs a CSV with EPDMS\* and corrected EPDMS. |
| `tools/score_trajectories_cpu.py` (`.sh`) | Official CPU reference with NAVSIM's own code (`pdm_score` + `run_pdm_score_one_stage` aggregation). |
| `tools/parity_check.py` | `csv`: compares two evaluator CSVs per scene. `reward`: checks NavMax against the original implementation for bit identity. |
| `tools/bench.py`, `tools/run_bench.sh` | Speed table and CPU-vs-GPU agreement on a candidate pool. |
| `tools/validate/*.py` | Checks map metrics, the full scorer, the hybrid scorer and the group reward against NAVSIM's CPU scorer on identical simulated states. |

## NAVSIM dependency

NavMax imports these symbols from the NAVSIM devkit. All of them exist in NAVSIM v2.2.

| Module | Symbols | Used by |
|---|---|---|
| `navsim.common.dataclasses` | `Trajectory` (`AgentInput` in dump tool) | CPU reference, tools |
| `navsim.common.dataloader` | `MetricCacheLoader`, `SceneLoader` | tools |
| `navsim.common.enums` | `SceneFrameType` | group reward, CPU reference, tools |
| `navsim.evaluate.pdm_score` | `get_trajectory_as_array`, `transform_trajectory`, `pdm_score` | records, group reward, CPU reference, tools |
| `navsim.planning.script.run_pdm_score_one_stage` | `compute_final_scores`, `create_scene_aggregators`, `infer_start_adjacent_mapping` | evaluators (aggregation) |
| `navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer` | `PDMScorer`, `PDMScorerConfig` | all scorers (config, CPU reference) |
| `navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics` | `ego_is_two_frame_extended_comfort` | CPU reference |
| `navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator` | `PDMSimulator` | CPU reference, tools |
| `navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation` | `ego_state_to_state_array`, `ego_states_to_state_array` | simulator, scorer, records |
| `navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums` | `EgoAreaIndex`, `MultiMetricIndex`, `WeightedMetricIndex` | map scorer, CPU reference, tools |
| `navsim.traffic_agents_policies.{log_replay,constant_velocity,navsim_IDM}_traffic_agents` | the three policies | CPU reference |

NavMax also imports these symbols from `nuplan`:

- `TrajectorySampling`
- `EgoState`
- `TimePoint`
- `AGENT_TYPES`
- `get_pacifica_parameters`
- `SemanticMapLayer`

**Validated version.** The devkit tree NavMax was developed against equals NAVSIM v2.2 (tag `v2.2`, commit `28283b6`, 2025-04-28) in every module above. The few local differences do not affect NavMax: an environment-gated progress mode that is off by default, an optional per-proposal return value, extra functions, and robustness guards.

The CPU reference evaluator gives identical per-scene CSV rows with a pristine `v2.2` export and with that tree. NavMax's GPU evaluator and `EPDMSReward` also run unchanged against the pristine export.

**Post-v2.2 caveat.** NAVSIM's main branch after v2.2 contains commit `359c7f7` (2025-09-29, issue #151), which folds the human filter into the aggregate fields. With it, NAVSIM's own aggregate moves toward the corrected EPDMS, though it also filters HC, which NavMax's corrected aggregate never does. NavMax has not been validated against post-v2.2 NAVSIM.

## Reproducing the paper numbers

- **Accuracy:** [docs/ACCURACY.md](docs/ACCURACY.md)
- **Speed:** [docs/SPEED.md](docs/SPEED.md)
- **Bit identity with the original implementation:** `tools/parity_check.py reward` (see its `--help`)
