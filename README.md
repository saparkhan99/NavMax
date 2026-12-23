# NavMax: NAVSIM and NuRec scoring on the GPU

This repository provides two GPU-accelerated simulation and scoring backends in one package:

- **NavMax** — GPU port of **NAVSIM v2.2**'s PDM pipeline (LQR tracker, kinematic bicycle simulator, and all nine
  EPDMS metrics: collisions, drivable area, driving direction, traffic lights, progress, time to collision, lane
  keeping, history and extended comfort).
- **NavMax-NuRec** — GPU port of **NuRec / AlpaSim**'s pipeline (linear MPC + dynamic bicycle controller
  `TorchNuRecMPCSimulator` and `NC * DAC * EP` scoring: rounded-rectangle bumper collisions, 3D overpass road-edge
  DAC, and GT-path 4 m corridor progress). See [docs/NUREC.md](docs/NUREC.md) for details.

Both match their CPU reference evaluators and are fast enough to score every candidate of every training scene,
serving as a reward for reinforcement learning, labels for a learned trajectory scorer, or a fast evaluator.

NavMax is the reward and label engine of [DICE](https://github.com/saparkhan99/DICE).

<p align="center"><img src="assets/navmax_diagram.png" width="100%"></p>

*Left: what makes NavMax faster than NAVSIM's CPU evaluator, (1) scene data packed once, (2) a banded map test,
(3) GPUs, (4) all candidates of a scene at once, with one DICE training step drawn on one time scale. Right: scoring
time per scene against the number of candidates per scene.*

## How good is it

### NavMax (NAVSIM v2.2)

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

---

### NavMax-NuRec (NuRec / AlpaSim)

**Same scores.** On 4 NuRec `26.01` clips x 8,192 vocab (`32,768` trajectories) vs. CPU `pdm_score_full_v2`
(`float16` outputs), while leaving vanilla NAVSIM records (`nurec_data=None`) unchanged:

| Metric | `fp16` exact | Parity (`\|diff\| <= 1e-3`) | Mean `\|diff\|` | Max `\|diff\|` |
|---|---:|---:|---:|---:|
| Composite Score (`NC * DAC * EP`) | 100.00% (0/32,768) | 100.00% | `3.17e-5` | `2.44e-4` |
| No-at-Fault Collision (NC) | 100.00% (0/32,768) | 100.00% | `0.00e+0` | `0.00e+0` |
| Drivable Area Compliance (DAC) | 100.00% (0/32,768) | 100.00% | `0.00e+0` | `0.00e+0` |
| Ego Progress (EP) | 100.00% (0/32,768) | 100.00% | `5.09e-5` | `2.44e-4` |

**Much faster.** Wall-clock time for `1,551` clips x `8,192` vocab (`12.7M` trajectories, `26.04` projected from
measured `26.01` `122`-clip runs):

| Pipeline | Wall-Clock (`26.04`\*) | Speedup |
|---|---:|---:|
| Default CPU (`1x H200` + `32` CPU cores) | `~8.2 hrs` | `1.0x` |
| Scaled CPU (`4x H200` + `128` CPU cores) | `~2.3 hrs` | `~3.5x` |
| **NavMax-NuRec (`4x H200`)** | **`~18.7 min`** | **`~26x`** (`~7.5x` vs. scaled) |

*\*Measured on `26.01` (`122` clips x `8,192` = `999,424` trajectories): `4x H200` GPU scoring takes `34.0 s` vs.
`136.7 s` (`128` CPU cores) / `221.5 s` (`32` CPU cores); `4x H200` MPC sim takes `54.5 s` (`B=12`, `~28 GB/GPU`) or
`84.4 s` (`B=1`, `~3.4 GB/GPU`) vs. `527.5 s` for unoptimized `4x H200` MPC.*

## Installation

### NavMax (NAVSIM v2.2)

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

---

### NavMax-NuRec (NuRec / AlpaSim)

1. **Set up AlpaSim & NuRec data.** Follow NVIDIA's official guides to install AlpaSim and download NuRec scenes and
   maps:
   - **AlpaSim simulator & setup:** https://github.com/NVlabs/alpasim
   - **NuRec dataset (scenes & maps):** https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec

   Generate (or obtain) the NuRec metric caches (`metric_cache/`) and maps (`maps/`) with your NuRec-enabled NAVSIM fork.

2. **Install CUDA PyTorch, Triton, and NavMax.**

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install triton
pip install -e NavMax
```

> **Note:** First-time Triton kernel compilation requires a C compiler (`gcc`). If `/usr/bin/gcc` is not installed, set
> `export CC=/path/to/gcc` (for example from a conda environment); compiled kernels are cached under `~/.triton/cache`.

3. **Trajectory vocabulary.** If scoring a fixed vocabulary (e.g., 8,192 k-means clustered trajectories shaped
   `[K, 40, 3]` at 10 Hz or `[K, 8, 3]` at 2 Hz in ego `(x, y, heading)` coordinates), download or generate the
   vocabulary `.npy` from your planner repo (such as `test_8192_kmeans.npy` from DriveSuprim / Hydra-MDP / NAVSIM
   vocabulary scripts).

## Usage

### NavMax (NAVSIM v2.2)

#### Prepare a split once

NavMax reads a compact tensor version of NAVSIM's metric cache. Build the metric cache with NAVSIM, then convert it:

```bash
python navsim/navsim/planning/script/run_metric_caching.py train_test_split=navtest \
    metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache_navtest
python NavMax/tools/build_records.py --metric-cache $NAVSIM_EXP_ROOT/metric_cache_navtest \
    --output $NAVSIM_EXP_ROOT/navmax_navtest
export NAVMAX_RECORDS=$NAVSIM_EXP_ROOT/navmax_navtest
```

#### Example 1: evaluate a driving model on navtest (LTF)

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

#### Example 2: score many candidates per scene

For a planner that proposes several trajectories and lets a learned scorer pick one, NavMax gives every candidate its
true EPDMS and sub-scores: labels to train the scorer with, or a check of how good its picks are.

```bash
# the proposals of a planner: a file with tokens [N], candidates [N, K, 8, 3] and optionally selected [N]
python NavMax/examples/score_candidates.py --pool planner_pool.npz --out pool_scores.npz

# or 64 candidates per scene: LTF's trajectory and 63 random variations of it
python NavMax/examples/score_candidates.py --pool ltf_navtest.npz --variations 64 --out ltf64_scores.npz
```

It prints the mean candidate score, the score of the best candidate per scene, and the score of the planner's own pick.

#### Example 3: a reward for reinforcement learning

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

---

### NavMax-NuRec (NuRec / AlpaSim)

NavMax-NuRec accelerates both trajectory simulation (`TorchNuRecMPCSimulator`) and EPDMS scoring on NuRec / AlpaSim
scenes, making it fast enough to re-score large vocabularies or score dynamically changing trajectories during training.

#### 1. Convert NuRec metric caches once

```bash
export NUREC_MAP_ROOT=/path/to/nurec/26.01/maps

PYTHONPATH=/path/to/nurec_navsim_fork \
python NavMax/tools/build_records.py \
    --metric-cache /path/to/nurec/26.01/metric_cache \
    --output $NAVSIM_EXP_ROOT/navmax_nurec_2601
```

#### 2. Score trajectories on GPU (CLI)

```bash
# Run one shard per GPU (e.g. --shard 0..3 --num-shards 4) and merge to CSV
python NavMax/tools/score_trajectories.py score \
    --trajectories trajs.npz \
    --records $NAVSIM_EXP_ROOT/navmax_nurec_2601 \
    --stage-output out/stage_0.pkl \
    --nurec-mode auto \
    --device cuda

python NavMax/tools/score_trajectories.py merge \
    --stages 'out/stage_*.pkl' \
    --output out/epdms.csv \
    --device cuda
```

#### 3. Score vocabularies or dynamic trajectories in Python

```python
from navmax import EPDMSReward, install_fast_map

install_fast_map()
reward = EPDMSReward(
    records="navmax_nurec_2601",
    device="cuda",
    nurec_mode="nurec",       # NuRec rules (NC * DAC * EP)
    simulator="nurec_mpc",    # GPU linear MPC + dynamic bicycle controller
)

# trajectories: [B, G, 8, 3] ego-frame (x, y, heading) at 0.5 s steps
out = reward(tokens, trajectories)
out["score"]                  # [B, G] NC * DAC * EP
out["subscores"]              # [B, G, 9]
```

Pass `nurec_mode="vanilla"` to force standard NAVSIM v2.2 rules, or `simulator="pdm"` to use the LQR + kinematic
bicycle simulator.

#### 4. Optional: verify GPU vs. CPU parity

```bash
PYTHONPATH=/path/to/nurec_navsim_fork NUREC_MAP_ROOT=/path/to/nurec/26.01/maps \
python NavMax/tools/validate/validate_nurec.py \
    --metric-cache /path/to/nurec/26.01/metric_cache \
    --records $NAVSIM_EXP_ROOT/navmax_nurec_2601 \
    --trajectories trajs.npz \
    --device cuda
```

## More

- [docs/DETAILS.md](docs/DETAILS.md): the two aggregates, the full API, all tools, the NAVSIM version and dependencies.
- [docs/ACCURACY.md](docs/ACCURACY.md) and [docs/SPEED.md](docs/SPEED.md): how the numbers above were measured.
- [docs/RECORDS.md](docs/RECORDS.md): the record format.
- [docs/NUREC.md](docs/NUREC.md): NuRec scoring rules, parity tables, speedup and record-building notes.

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
