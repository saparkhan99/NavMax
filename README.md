# NavMax: NAVSIM scoring on the GPU

NavMax computes NAVSIM-v2's driving score (EPDMS) on the GPU. Give it trajectories, and it simulates and scores them
exactly as NAVSIM's official evaluator does: same simulator, all nine metrics (collisions, drivable area, driving
direction, traffic lights, progress, time to collision, lane keeping, history and extended comfort), same aggregation.
It is fast enough to score every candidate of every training scene, so it can serve as a reward for reinforcement
learning, as labels for a learned trajectory scorer, or as a quick `navtest` evaluator.

NavMax is the reward and label engine of [DICE](https://github.com/saparkhan99/DICE).

<p align="center"><img src="assets/navmax_diagram.png" width="100%"></p>

*Left: what makes NavMax faster than NAVSIM's CPU evaluator, (1) scene data packed once, (2) a banded map test,
(3) GPUs, (4) all candidates of a scene at once, with one DICE training step drawn on one time scale. Right: scoring
time per scene against the number of candidates per scene.*

## How good is it

**Same scores.** On all 12,146 `navtest` scenes with Latent TransFuser (LTF), NavMax matches the official evaluator:

| | Official NAVSIM (CPU) | NavMax (GPU) |
|---|---:|---:|
| EPDMS | 84.708735 | 84.708737 |
| EPDMS\* (NAVSIM v2.2 aggregate) | 81.328616 | 81.328617 |

Eight of the nine metrics are identical in every scene; ego progress differs by at most 7e-7.

**Much faster.** Milliseconds to score one scene, by number of candidate trajectories per scene:

| | 128 | 512 | 1,024 |
|---|---:|---:|---:|
| NAVSIM evaluator, 64 CPU cores | 38 | 137 | 417 |
| NavMax, 1 GPU | 42 | 77 | 126 |
| NavMax, 4 GPUs | 11 | 20 | 34 |

A full `navtest` evaluation (12,146 scenes) takes about 2 minutes on 4 GPUs. Scoring one training step of DICE
(512 scenes x 705 trajectories) takes 12.7 s on 4 GPUs instead of 144 s on 64 CPU cores.

## Installation

NavMax runs on top of the NAVSIM v2.2 devkit:

```bash
# 1. NAVSIM v2.2 and its environment (for the dataset and maps, follow NAVSIM's guide:
#    https://github.com/autonomousvision/navsim/blob/main/docs/install.md)
git clone -b v2.2 https://github.com/autonomousvision/navsim.git
conda env create --name navmax -f navsim/environment.yml
conda activate navmax
pip install -e navsim

# 2. PyTorch with CUDA (the version NavMax was validated with), then NavMax
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/saparkhan99/NavMax.git
pip install -e NavMax

# 3. On servers without OpenGL ("libGL.so.1: cannot open shared object file"), use OpenCV's headless build
pip uninstall -y opencv-python && pip install opencv-python-headless==4.9.0.80
```

pip warns that NAVSIM asks for torch 2.0.1; the newer PyTorch is intended and the warning can be ignored. These steps
were tested in a fresh environment.

Set NAVSIM's usual environment variables (`OPENSCENE_DATA_ROOT`, `NUPLAN_MAPS_ROOT`, `NAVSIM_EXP_ROOT`,
`NAVSIM_DEVKIT_ROOT`) as in NAVSIM's guide. All commands below run from the folder that holds `navsim` and `NavMax`.

## Usage

### Prepare a split once

NavMax reads a compact tensor version of NAVSIM's metric cache. Build the metric cache with NAVSIM, then convert it:

```bash
python navsim/navsim/planning/script/run_metric_caching.py train_test_split=navtest \
    metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache_navtest
python NavMax/tools/build_records.py --metric-cache $NAVSIM_EXP_ROOT/metric_cache_navtest \
    --output $NAVSIM_EXP_ROOT/navmax_navtest
export NAVMAX_RECORDS=$NAVSIM_EXP_ROOT/navmax_navtest
```

### Example 1: evaluate a driving model on navtest (LTF)

Run NAVSIM's Latent TransFuser baseline from its public checkpoint and score it on the GPU:

```bash
wget https://huggingface.co/autonomousvision/navsim_baselines/resolve/main/ltf/ltf_seed_0.ckpt

# trajectories of any NAVSIM agent, chosen with NAVSIM's own config overrides
python NavMax/tools/dump_agent_trajectories.py --checkpoint ltf_seed_0.ckpt --out ltf_navtest.npz \
    --overrides train_test_split=navtest agent=transfuser_agent agent.config.latent=True

# EPDMS on 4 GPUs (one shard per GPU)
bash NavMax/tools/score_trajectories.sh ltf_navtest.npz 4
```

This prints EPDMS 84.708737 and EPDMS\* 81.328617 and writes per-scene scores to `ltf_navtest_navmax/epdms.csv`.
Any model works the same way: `score_trajectories.sh` takes a file with `tokens` [N] and `trajectories` [N, 8, 3]
(x, y, heading every 0.5 s in the ego frame). To check it against NAVSIM's own CPU evaluator on the same file:

```bash
NAVMAX_METRIC_CACHE=$NAVSIM_EXP_ROOT/metric_cache_navtest bash NavMax/tools/score_trajectories_cpu.sh ltf_navtest.npz
```

### Example 2: score many candidates per scene

For a planner that proposes several trajectories and lets a learned scorer pick one, NavMax gives every candidate its
true EPDMS and sub-scores: labels to train the scorer with, or a check of how good its picks are.

```bash
# the proposals of a planner: a file with tokens [N], candidates [N, K, 8, 3] and optionally selected [N]
python NavMax/examples/score_candidates.py --pool planner_pool.npz --out pool_scores.npz

# or 64 candidates per scene: LTF's trajectory and 63 random variations of it
python NavMax/examples/score_candidates.py --pool ltf_navtest.npz --variations 64 --out ltf64_scores.npz
```

It prints the mean candidate score, the score of the best candidate per scene, and the score of the planner's own pick.

### Example 3: a reward for reinforcement learning

```python
from navmax import EPDMSReward, install_fast_map

install_fast_map()                                   # faster map test, identical results
reward = EPDMSReward(records="navmax_navtrain", device="cuda")

out = reward(tokens, trajectories)                   # trajectories: [B, G, 8, 3] tensor, G samples per scene
out["score"]                                         # [B, G] EPDMS
out["subscores"]                                     # [B, G, 9]: NC DAC DDC TLC EP TTC LK HC EC
```

Build `navmax_navtrain` from the `navtrain` metric cache as above. Extended comfort compares a trajectory with the one
driven 0.5 s earlier; to include it, also pass a frame index (`tools/build_frame_index.py`) and the previous frame's
trajectories ([docs/DETAILS.md](docs/DETAILS.md#epdmsreward)). [DICE](https://github.com/saparkhan99/DICE) trains a
generator, an edit policy and a scorer this way.

## More

- [docs/DETAILS.md](docs/DETAILS.md): the two aggregates, the full API, all tools, the NAVSIM version and dependencies.
- [docs/ACCURACY.md](docs/ACCURACY.md) and [docs/SPEED.md](docs/SPEED.md): how the numbers above were measured.
- [docs/RECORDS.md](docs/RECORDS.md): the record format.

## Acknowledgements

NavMax builds directly on two open-source projects:

- **[NAVSIM](https://github.com/autonomousvision/navsim)** (Apache-2.0). NavMax is a GPU port of NAVSIM-v2's PDM
  pipeline: its LQR tracker and kinematic bicycle simulator, every EPDMS metric, the human-behaviour filter and the
  aggregation. It reads NAVSIM's metric cache, and NAVSIM's CPU evaluator is the reference that every NavMax result is
  checked against.
- **[Plan-R1](https://github.com/XiaolongTang23/Plan-R1)** (Apache-2.0). Its GPU reward showed how to lay out
  geometry for batched scoring, which NavMax follows: map geometry as flat directed segments, scene indices carried
  on points and segments so that unrelated samples never interact, reductions from edges to rings, polygons and map
  layers, candidates and timesteps sharing the same tensor operations, and variable-size geometry processed in
  micro-batches. NavMax does not use Plan-R1's reward definitions: its metrics are NAVSIM's exact ones.

We also thank the authors of the [nuPlan devkit](https://github.com/motional/nuplan-devkit), on which NAVSIM is built.

## Citation

```bibtex
@misc{navmax,
  title  = {NavMax: GPU NAVSIM-v2 simulation and EPDMS scoring},
  author = {Anonymous},
  year   = {2026},
  note   = {Released with DICE, https://github.com/saparkhan99/DICE}
}
```

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
