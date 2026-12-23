# Accuracy

## Navtest parity: Latent TransFuser, seed 0

- **Inputs:** all 12,146 navtest scenes. Latent TransFuser (seed 0) trajectories were inferred per scene (model microbatch 1, as NAVSIM's evaluator does).
- **Official:** NAVSIM's CPU evaluator, run through `run_pdm_score_one_stage`.
- **NavMax:** GPU simulation and scoring on evaluation records (`tools/build_eval_cache.py`), GPU adjacent-frame EC, and the merge.

| Aggregate | Official NAVSIM (CPU) | NavMax (GPU) | Difference |
|---|---:|---:|---:|
| EPDMS\* | 81.328616 | 81.328617 | +1.3e-6 |
| EPDMS (corrected) | 84.708735 | 84.708737 | +1.3e-6 |

**Per-scene agreement:**

- NC, DAC, DDC, TLC, TTC, LK, HC and EC are identical for every scene.
- EP differs by at most 7.0e-7, and its dataset mean by 4.5e-8.
- The largest per-scene EPDMS\* difference is 2.5e-7 on a 0-1 scale.

The EP differences come from the floating-point summation order of the progress computation. They never cross a threshold.

## What the two aggregates are

Both aggregates use the same per-scene metric columns. They differ only in how the human penalty filter enters the score.

**EPDMS\*** is NAVSIM v2.2's `compute_final_scores`. It recomposes the score from `multiplicative_metrics_prod` and `weighted_metrics`, and v2.2's `pdm_score` does not update those fields when the human penalty filter rescues a metric. A metric the human also fails is therefore set to 1 in the reported column but still counts against the aggregate.

**Corrected EPDMS** recomposes the score from the human-filtered metric columns:

```
NC · DAC · DDC · TLC · (5 EP + 5 TTC + 2 LK + 2 HC + 2 EC) / 16
```

The denominator is 14 when EC is undefined, which happens for the first frame of each log (about 17% of navtest). In NavMax's corrected aggregate, EP and HC are never filtered.

## Reproduction

```bash
# 1. records of navtest (once)
python tools/build_eval_cache.py --metric-cache $NAVTEST_METRIC_CACHE --output $NAVMAX_EVAL_RECORDS --workers 64
# 2. the agent's trajectories (any NAVSIM agent; per-scene inference)
python tools/dump_agent_trajectories.py --hydra-config <navsim run>/code/hydra/config.yaml \
    --checkpoint ltf_seed_0.ckpt --out ltf.npz --device cuda --inference-microbatch 1
# 3. both evaluators on the same file
NAVMAX_RECORDS=$NAVMAX_EVAL_RECORDS tools/score_trajectories.sh ltf.npz 4
NAVMAX_METRIC_CACHE=$NAVTEST_METRIC_CACHE tools/score_trajectories_cpu.sh ltf.npz 64
# 4. per-scene comparison
python tools/parity_check.py csv ltf_navmax/epdms.csv ltf_epdms.csv
```

The training-layout records (`tools/build_records.py`) give the same scores; only the observation is stored ragged instead of dense.

**Keep model inference fixed between the two runs.** Large batched model inference changes the floating-point reduction order inside the network. In the original study, a batch-384 LTF run moved one scene across the hard DAC boundary and changed one human-filtered gate. That is a trajectory difference, not a scorer disagreement. Score one fixed trajectory file with both evaluators, as above.

## Component checks

The tools in `tools/validate/` score identical simulated states with NAVSIM's CPU scorer and with NavMax. States come from NAVSIM's own `PDMSimulator` on a candidate pool.

| Tool | Checks | Requirement |
|---|---|---|
| `validate_map_metrics.py` | DAC, DDC, LK; `--fast-map` checks the banded kernel | identical |
| `validate_full_scorer.py` | every metric, progress and aggregate | multiplicative metrics identical; weighted metrics within 1e-9 |
| `validate_hybrid_scorer.py` | GPU map metrics with the rest on CPU | every scalar identical |
| `validate_group_reward.py` | the RL group contract (PDM + human prefix, human filter, optional EC banks) against `navmax.cpu_reference` | discrete metrics within 1e-12; EP, HC, EC and score within 2e-6 |

`tools/parity_check.py reward` compares `EPDMSReward` and `GPUGroupRewardEvaluator` with the implementation they were extracted from, for bit identity.
