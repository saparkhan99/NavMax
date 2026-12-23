"""
CPU reference for the group reward: NAVSIM's own `PDMSimulator` + `PDMScorer` (Shapely), one scene at a time.

This is the semantic reference `navmax.group_reward.GPUGroupRewardEvaluator` is validated against (and the CPU column
of the speed benchmark). A group of G candidate trajectories of one scene is simulated and scored in ONE batched
NAVSIM call, together with the PDM-Closed reference proposal (row 0, needed for progress normalisation) and the logged
human trajectory (row 1, for the human penalty filter); both prefix rows are stripped from the outputs.

Scoring is GIL-bound Python (Shapely geometry + the PDM metrics), so threads do not help; `reward_workers > 1` fans the
batch out over a spawn-context process pool, each worker with its own metric-cache reader, simulator and scorer.

Because of the group call, EP inside a group is normalised by the best masked progress over the whole group (PDM
reference, human and all candidates). That couples the candidates' rewards; it is the training contract, not the
official one-trajectory-per-call evaluation (see `tools/score_trajectories_cpu.py` for that).
"""

import logging
import lzma
import multiprocessing
import pickle
import threading
import traceback
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.common.dataclasses import Trajectory
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
    ego_is_two_frame_extended_comfort,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex,
    WeightedMetricIndex,
)

logger = logging.getLogger(__name__)


@dataclass
class RewardConfig:
    """Settings of the group reward evaluators (CPU reference and GPU)."""

    metric_cache_path: Optional[str] = None  # NAVSIM metric cache (CPU path; GPU fallback when no records)
    metric_cache_lru_size: int = 256
    reward_workers: int = 16  # CPU: scoring processes
    reward_traffic_agents: str = "log_replay"  # "log_replay" | "constant_velocity" | "idm" (CPU only)
    reward_subscore_weights: Optional[Dict[str, float]] = None  # None -> reward = EPDMS
    # Extended comfort against a stored previous-frame trajectory: <dir>/{states.npy [N, 41, 11], tokens.npy, dt.npy}.
    prev_root_states_path: Optional[str] = None  # single bank, source name "human"
    prev_root_states_paths: Optional[Dict[str, str]] = None  # {source name: bank dir}
    keep_states: bool = False  # also return the candidates' simulated states (metrics["_results"])
    # GPU evaluator
    reward_gpu_cache_path: Optional[str] = None  # tensor records (navmax.records); None -> metric cache
    reward_gpu_load_workers: int = 4
    reward_gpu_scene_batch_size: int = 8
    reward_gpu_official_independent: bool = False  # EP per candidate against the PDM reference only (official)
    ec_reference: str = "root"  # "root": prev-state banks | "previous_choice": predecessor's best in the same call
    root_pool_path: Optional[str] = None  # ec_reference="previous_choice": npz with tokens, logs, start_time


# sub-score name -> (metric array attribute, index) of NAVSIM's v2 (EPDMS) scorer
_V2_SUBSCORES = {
    "no_at_fault_collisions": ("_multi_metrics", MultiMetricIndex.NO_COLLISION),
    "drivable_area_compliance": ("_multi_metrics", MultiMetricIndex.DRIVABLE_AREA),
    "driving_direction_compliance": ("_multi_metrics", MultiMetricIndex.DRIVING_DIRECTION),
    "traffic_light_compliance": ("_multi_metrics", MultiMetricIndex.TRAFFIC_LIGHT_COMPLIANCE),
    "ego_progress": ("_weighted_metrics", WeightedMetricIndex.PROGRESS),
    "time_to_collision_within_bound": ("_weighted_metrics", WeightedMetricIndex.TTC),
    "lane_keeping": ("_weighted_metrics", WeightedMetricIndex.LANE_KEEPING),
    "history_comfort": ("_weighted_metrics", WeightedMetricIndex.HISTORY_COMFORT),
}


def subscore_names() -> Tuple[str, ...]:
    """
    Sub-scores the scorer produces, known WITHOUT running it.
    Needed because DDP logging must emit an identical set of metric keys on every rank.
    """
    return tuple(_V2_SUBSCORES.keys())


def score_trajectory_group(
    metric_cache,
    poses: npt.NDArray[np.float32],
    simulator: PDMSimulator,
    scorer: PDMScorer,
    traffic_agents_policy=None,
    trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5),
    include_reference: bool = True,
    return_states: bool = False,
) -> Dict[str, npt.NDArray[np.float64]]:
    """
    Simulates and scores a group of candidate trajectories for one scene.
    :param metric_cache: metric cache of the scene.
    :param poses: candidate trajectories in the ego frame, shape [G, num_poses, 3] (x, y, heading).
    :param simulator: PDM simulator (LQR + kinematic bicycle).
    :param scorer: NAVSIM v2 PDMScorer.
    :param traffic_agents_policy: background traffic policy.
    :param trajectory_sampling: sampling of `poses` (NAVSIM default: 8 poses @ 0.5 s).
    :param include_reference: also score the human trajectory, returned under keys "reference_*".
    :return: dict with "score" of shape [G], each sub-score of shape [G], and
             (if requested and available) "reference_*" scalars for the human trajectory.
    """

    poses = np.asarray(poses, dtype=np.float64)
    assert poses.ndim == 3 and poses.shape[-1] == 3, f"expected [G, T, 3], got {poses.shape}"
    group_size = poses.shape[0]

    initial_ego_state = metric_cache.ego_state
    proposal_sampling = simulator.proposal_sampling
    start_time = initial_ego_state.time_point

    # row 0: PDM-closed trajectory (needed for progress normalisation, stripped afterwards)
    rows: List[npt.NDArray[np.float64]] = [
        get_trajectory_as_array(metric_cache.trajectory, proposal_sampling, start_time)[None]
    ]

    # optional row 1: the human trajectory
    score_reference = include_reference and metric_cache.human_trajectory is not None
    if score_reference:
        human_interpolated = transform_trajectory(metric_cache.human_trajectory, initial_ego_state)
        rows.append(get_trajectory_as_array(human_interpolated, proposal_sampling, start_time)[None])
    num_prefix = len(rows)

    for pose in poses:
        interpolated = transform_trajectory(Trajectory(pose, trajectory_sampling), initial_ego_state)
        rows.append(get_trajectory_as_array(interpolated, proposal_sampling, start_time)[None])

    all_states = np.concatenate(rows, axis=0)
    simulated_states = simulator.simulate_proposals(all_states, initial_ego_state)

    assert traffic_agents_policy is not None, "the v2 scorer needs a traffic agents policy"
    # The traffic agents policy is inferred once, from the first candidate's rollout. With log-replay traffic it is
    # exact, since the background agents do not react to ego at all.
    tracks = traffic_agents_policy.simulate_environment(simulated_states[num_prefix], metric_cache)
    results = scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
        metric_cache.map_parameters,
        tracks,
        metric_cache.past_human_trajectory,
    )
    # per-proposal aggregate (= the scorer's `_aggregate_pdm_scores()[i]`)
    scores = np.asarray([row["pdm_score"].iloc[0] for row in results], dtype=np.float64)
    subscores = {
        name: np.asarray(getattr(scorer, attr)[index], dtype=np.float64)
        for name, (attr, index) in _V2_SUBSCORES.items()
    }

    # EPDMS "Humanfilter": sub-scores the human also fails are not held against the agent.
    # Applied to the sub-scores AND folded back into the aggregate score, which the
    # scorer itself computes before filtering.
    if scorer._config.human_penalty_filter and metric_cache.scene_type == SceneFrameType.ORIGINAL:
        if score_reference:
            filtered = [name for name, values in subscores.items() if values[1] == 0.0]
            if filtered:
                for name in filtered:
                    subscores[name] = np.ones_like(subscores[name])
                scores = _aggregate_epdms(subscores, scorer._config)

    out: Dict[str, npt.NDArray[np.float64]] = {"score": scores[num_prefix:]}
    for name, values in subscores.items():
        out[name] = values[num_prefix:]
    if score_reference:
        out["reference_score"] = scores[1]
        for name, values in subscores.items():
            out[f"reference_{name}"] = values[1]
    assert out["score"].shape == (group_size,)
    if return_states:
        # The candidates' states (float64), past the reference prefix; extended comfort compares them with a
        # neighbouring frame.
        out["simulated_states"] = simulated_states[num_prefix:]
    return out


def _aggregate_epdms(subscores: Dict[str, npt.NDArray[np.float64]], config) -> npt.NDArray[np.float64]:
    """EPDMS from (possibly human-filtered) sub-scores, without the two-frame extended-comfort term."""
    multiplicative = (
        subscores["no_at_fault_collisions"]
        * subscores["drivable_area_compliance"]
        * subscores["driving_direction_compliance"]
        * subscores["traffic_light_compliance"]
    )
    weights = {
        "ego_progress": config.progress_weight,
        "time_to_collision_within_bound": config.ttc_weight,
        "lane_keeping": config.lane_keeping_weight,
        "history_comfort": config.history_comfort_weight,
    }
    weighted = sum(weight * subscores[name] for name, weight in weights.items())
    return multiplicative * weighted / sum(weights.values())


class MetricCacheReader:
    """Thread-safe LRU reader over a NAVSIM metric cache directory (<cache>/<log>/<type>/<token>/metric_cache.pkl)."""

    def __init__(self, cache_path: str, lru_size: int = 256, file_name: str = "metric_cache.pkl"):
        self._paths = self._load_paths(Path(cache_path), file_name)
        assert self._paths, f"no {file_name} found under {cache_path}"
        self._lru_size = lru_size
        self._cache: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _load_paths(cache_path: Path, file_name: str) -> Dict[str, Path]:
        """
        Maps token -> cache file by scanning the directory. The metadata CSV of a metric cache lists only the tokens
        of the run that wrote it (a later partial top-up run overwrites it), so the directory is the ground truth.
        """
        paths = {path.parent.name: path for path in cache_path.glob(f"*/*/*/{file_name}")}
        if not paths:  # tolerate a different nesting rather than silently reporting an empty cache
            paths = {path.parent.name: path for path in cache_path.rglob(file_name)}
        logger.info("metric cache: %d tokens found by scanning %s", len(paths), cache_path)
        return paths

    @property
    def tokens(self) -> List[str]:
        return list(self._paths.keys())

    def __contains__(self, token: str) -> bool:
        return token in self._paths

    def get(self, token: str):
        with self._lock:
            if token in self._cache:
                self._cache.move_to_end(token)
                return self._cache[token]

        path = self._paths[token]
        with lzma.open(path, "rb") as file:
            metric_cache = pickle.load(file)

        with self._lock:
            self._cache[token] = metric_cache
            self._cache.move_to_end(token)
            while len(self._cache) > self._lru_size:
                self._cache.popitem(last=False)
        return metric_cache


def build_scorer(config: RewardConfig, proposal_sampling: TrajectorySampling):
    """NAVSIM's v2 PDM scorer with the standard evaluation settings (human_penalty_filter=True, as in
    config/pdm_scoring/scorer/pdm_scorer.yaml)."""
    return PDMScorer(proposal_sampling, PDMScorerConfig(human_penalty_filter=True))


def build_traffic_agents_policy(config: RewardConfig, proposal_sampling: TrajectorySampling):
    """Builds the background traffic policy."""
    if config.reward_traffic_agents == "log_replay":
        from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

        return LogReplayTrafficAgents(proposal_sampling)
    if config.reward_traffic_agents == "constant_velocity":
        from navsim.traffic_agents_policies.constant_velocity_traffic_agents import ConstantVelocityTrafficAgents

        return ConstantVelocityTrafficAgents(proposal_sampling)
    if config.reward_traffic_agents == "idm":
        from navsim.traffic_agents_policies.navsim_IDM_traffic_agents import NavsimIDMTrafficAgents

        return NavsimIDMTrafficAgents(proposal_sampling)
    raise ValueError(f"unknown traffic agents policy {config.reward_traffic_agents}")


# ---------------------------------------------------------------------------------------------
# Process-pool worker state. Each worker keeps its own metric-cache reader, simulator and scorer;
# none of these are picklable to send per call, and the scorer holds per-call state.
# ---------------------------------------------------------------------------------------------
_WORKER: Dict[str, object] = {}


# Source name used when a run has a single prev_states bank.
_DEFAULT_SOURCE = "human"


def _load_banks(config: RewardConfig) -> Dict[str, Dict[str, Any]]:
    banks: Dict[str, Dict[str, Any]] = {}
    for name, directory in (config.prev_root_states_paths or {}).items():
        root = Path(directory)
        banks[name] = {
            "states": np.load(root / "states.npy", mmap_mode="r"),
            "index": {t: i for i, t in enumerate(np.load(root / "tokens.npy"))},
            "dt": np.load(root / "dt.npy"),
        }
    if config.prev_root_states_path and not banks:
        root = Path(config.prev_root_states_path)
        banks[_DEFAULT_SOURCE] = {
            "states": np.load(root / "states.npy", mmap_mode="r"),
            "index": {t: i for i, t in enumerate(np.load(root / "tokens.npy"))},
            "dt": np.load(root / "dt.npy"),
        }
    return banks


def _init_worker(config: RewardConfig, proposal_sampling: TrajectorySampling) -> None:
    """Builds the per-process scoring state once, at pool startup."""
    _WORKER["config"] = config
    _WORKER["reader"] = MetricCacheReader(config.metric_cache_path, config.metric_cache_lru_size)
    _WORKER["simulator"] = PDMSimulator(proposal_sampling)
    _WORKER["scorer"] = build_scorer(config, proposal_sampling)
    # EC needs a NEIGHBOURING frame: a bank holds the previous frame's simulated reference states.
    banks = _load_banks(config)
    _WORKER["prev_banks"] = banks or None
    if banks:
        logger.info("reward: EC banks for %d source(s): %s", len(banks), sorted(banks))
    _WORKER["keep_states"] = bool(config.keep_states)
    _WORKER["traffic"] = build_traffic_agents_policy(config, proposal_sampling)
    _WORKER["sampling"] = TrajectorySampling(time_horizon=4, interval_length=0.5)


def _attach_extended_comfort(result, token: str, source: Optional[str] = None):
    """
    Add `two_frame_extended_comfort` [G] against the PREVIOUS frame's stored states.

    Frames without a predecessor get no EC key at all, and `_reward_from_result` then falls back to the 8-metric
    aggregate for them.
    """
    banks = _WORKER.get("prev_banks")
    if banks is None or "simulated_states" not in result:
        result.pop("simulated_states", None)
        return result
    bank = banks.get(source or _DEFAULT_SOURCE)
    if bank is None:
        # An unknown source is a configuration error, not a missing predecessor: drop EC for this scene rather than
        # scoring it against another source's trajectory.
        logger.warning("no prev_states bank for source %r; EC dropped for %s", source, token)
        result.pop("simulated_states", None)
        return result
    states, dts = bank["states"], bank["dt"]
    position = bank["index"].get(token)
    if position is None:
        result.pop("simulated_states", None)
        return result
    interval = 0.1  # proposal sampling is 40 x 0.1 s
    overlap = int(round(float(dts[position]) / interval))
    current = result.pop("simulated_states")
    if overlap < 1 or overlap >= current.shape[1]:
        return result
    previous = np.asarray(states[position])[overlap:]
    current_overlap = current[:, : current.shape[1] - overlap]
    if previous.shape[0] != current_overlap.shape[1]:
        logger.warning(
            "EC horizon mismatch for %s: bank has %d steps after the %d-step overlap, live "
            "scoring has %d. Rebuild the bank against the same proposal sampling; EC dropped.",
            token, previous.shape[0], overlap, current_overlap.shape[1],
        )
        return result
    time_point_s = np.arange(current_overlap.shape[1]) * interval
    result["two_frame_extended_comfort"] = ego_is_two_frame_extended_comfort(
        current_overlap,
        np.repeat(previous[None], current_overlap.shape[0], axis=0),
        time_point_s,
    ).astype(np.float64)
    return result


def _score_in_worker(args) -> Optional[Dict[str, npt.NDArray[np.float64]]]:
    """Scores one scene inside a pool worker. Must be module-level to be picklable."""
    token, poses, source = args
    try:
        metric_cache = _WORKER["reader"].get(token)
    except Exception:
        return None
    try:
        result = score_trajectory_group(
            metric_cache=metric_cache,
            poses=poses,
            simulator=_WORKER["simulator"],
            scorer=_WORKER["scorer"],
            traffic_agents_policy=_WORKER["traffic"],
            trajectory_sampling=_WORKER["sampling"],
            include_reference=True,
            return_states=_WORKER.get("prev_banks") is not None or _WORKER.get("keep_states"),
        )
        states = result.get("simulated_states")
        result = _attach_extended_comfort(result, token, source)
        if _WORKER.get("keep_states") and states is not None:
            result["simulated_states"] = states
        return result
    except Exception:
        logger.warning("scoring failed for token %s:\n%s", token, traceback.format_exc())
        return None


# Keys a scoring result may carry that are NOT per-candidate sub-scores.
_NON_SUBSCORE_KEYS = frozenset({"score", "simulated_states", "interaction"})

# EC arrives from `_attach_extended_comfort`, not from the scorer's own sub-score table.
_EC_NAME = "two_frame_extended_comfort"

_EPDMS_GATES = ("no_at_fault_collisions", "drivable_area_compliance",
                "driving_direction_compliance", "traffic_light_compliance")
_EPDMS_WEIGHTED = {"ego_progress": 5.0, "time_to_collision_within_bound": 5.0,
                   "lane_keeping": 2.0, "history_comfort": 2.0,
                   "two_frame_extended_comfort": 2.0}


def _aggregate_with_ec(result) -> npt.NDArray[np.float64]:
    """Full EPDMS, INCLUDING extended comfort at weight 2/16."""
    gates = np.ones_like(result["ego_progress"])
    for name in _EPDMS_GATES:
        gates = gates * result[name]
    total = np.zeros_like(gates)
    denominator = 0.0
    for name, weight in _EPDMS_WEIGHTED.items():
        total = total + weight * result[name]
        denominator += weight
    return gates * total / denominator


class GroupRewardEvaluator:
    """Simulates and scores G candidate trajectories per scene for a batch of scenes (NAVSIM CPU code)."""

    def __init__(
        self,
        config: RewardConfig,
        trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5),
        proposal_sampling: TrajectorySampling = TrajectorySampling(num_poses=40, interval_length=0.1),
    ):
        assert config.metric_cache_path is not None, "RewardConfig.metric_cache_path is required"
        self._config = config
        self._trajectory_sampling = trajectory_sampling
        self._reader = MetricCacheReader(config.metric_cache_path, config.metric_cache_lru_size)

        self._simulator = PDMSimulator(proposal_sampling)
        self._scorer = build_scorer(config, proposal_sampling)
        self._traffic_agents_policy = build_traffic_agents_policy(config, proposal_sampling)
        # The scorer keeps per-call state on itself, so it must never be shared between workers.
        self._thread_local = threading.local()
        # Process pool, built lazily on first use; "spawn" because the parent may hold CUDA and threads.
        self._num_workers = max(config.reward_workers, 1)
        self._proposal_sampling = proposal_sampling
        self._executor: Optional[ProcessPoolExecutor] = None
        self._keep_states = bool(config.keep_states)

    @property
    def available_tokens(self) -> List[str]:
        """:return: tokens that have a metric cache."""
        return self._reader.tokens

    def _thread_scorer(self):
        if not hasattr(self._thread_local, "scorer"):
            self._thread_local.scorer = build_scorer(self._config, self._simulator.proposal_sampling)
            self._thread_local.simulator = PDMSimulator(self._simulator.proposal_sampling)
        return self._thread_local.scorer, self._thread_local.simulator

    def _map(self, tokens: Sequence[str], poses: npt.NDArray[np.float32],
             sources: Sequence[Optional[str]]):
        """Scores the batch, in worker processes when more than one is configured."""
        if self._num_workers == 1:
            return [self._score_one(token, pose, source)
                    for token, pose, source in zip(tokens, poses, sources)]
        if self._executor is None:
            self._executor = ProcessPoolExecutor(
                max_workers=self._num_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(self._config, self._proposal_sampling),
            )
            logger.info("reward: started %d scoring processes", self._num_workers)
        return self._executor.map(_score_in_worker, list(zip(tokens, poses, sources)))

    def _score_one(self, token: str, poses: npt.NDArray[np.float32],
                   source: Optional[str] = None) -> Optional[Dict[str, npt.NDArray[np.float64]]]:
        try:
            metric_cache = self._reader.get(token)
        except Exception:
            logger.warning("no metric cache for token %s", token)
            return None
        scorer, simulator = self._thread_scorer()
        try:
            result = score_trajectory_group(
                metric_cache=metric_cache,
                poses=poses,
                simulator=simulator,
                scorer=scorer,
                traffic_agents_policy=self._traffic_agents_policy,
                trajectory_sampling=self._trajectory_sampling,
                include_reference=True,
                return_states=self._keep_states,
            )
            # the in-process path has no `_WORKER`; EC is attached by the worker pool only
            return result
        except Exception:
            logger.warning("scoring failed for token %s:\n%s", token, traceback.format_exc())
            return None

    def __call__(
        self, tokens: Sequence[str], proposals: torch.Tensor,
        root_sources: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        :param tokens: B scene tokens.
        :param proposals: [B, G, num_poses, 3] candidate trajectories in each scene's ego frame.
        :param root_sources: B source names, which select the EC prev-state bank. None keeps the single-bank behaviour.
        :return: rewards [B, G], valid mask [B] and a dict of scalar metrics for logging
                 (including "reference_score", the human trajectory's own score).
        """
        device = proposals.device
        poses = proposals.detach().float().cpu().numpy()
        batch_size, group_size = poses.shape[:2]

        sources = list(root_sources) if root_sources is not None else [None] * len(tokens)
        if len(sources) != len(tokens):
            raise ValueError(f"root_sources has {len(sources)} entries for {len(tokens)} tokens")
        results = list(self._map(tokens, poses, sources))

        rewards = np.zeros((batch_size, group_size), dtype=np.float32)
        valid = np.zeros(batch_size, dtype=bool)
        reference = np.zeros(batch_size, dtype=np.float32)
        reference_valid = np.zeros(batch_size, dtype=bool)
        reference_scores: List[float] = []
        subscore_sums: Dict[str, List[float]] = {}
        metric_names = subscore_names() + (_EC_NAME,)
        subscores = np.full((batch_size, group_size, len(metric_names)), np.nan, dtype=np.float32)

        for index, result in enumerate(results):
            if result is None:
                continue
            rewards[index] = self._reward_from_result(result)
            valid[index] = True
            if "reference_score" in result:
                reference_scores.append(float(result["reference_score"]))
                reference[index] = float(result["reference_score"])
                reference_valid[index] = True
            for name, values in result.items():
                if name.startswith("reference_") or name in _NON_SUBSCORE_KEYS:
                    continue
                subscore_sums.setdefault(name, []).append(float(np.mean(values)))
            for column, name in enumerate(metric_names):
                values = result.get(name)
                if values is None:
                    continue  # EC is absent for frames with no predecessor
                values = np.asarray(values, dtype=np.float32).reshape(-1)
                subscores[index, : values.shape[0], column] = values[:group_size]

        # The key set is identical on every call (DDP logging issues one collective per key).
        metrics: Dict[str, torch.Tensor] = {
            name: torch.tensor(0.0)
            for name in (
                "reward_mean",
                "reward_best",
                "reward_worst",
                "reward_spread",
                "reference_score",
                "reward_best_minus_reference",
            )
        }
        for name in metric_names:
            metrics[f"subscore/{name}"] = torch.tensor(0.0)

        if valid.any():
            valid_rewards = rewards[valid]
            metrics["reward_mean"] = torch.tensor(float(valid_rewards.mean()))
            metrics["reward_best"] = torch.tensor(float(valid_rewards.max(axis=1).mean()))
            metrics["reward_worst"] = torch.tensor(float(valid_rewards.min(axis=1).mean()))
            metrics["reward_spread"] = torch.tensor(float(valid_rewards.std(axis=1).mean()))
            if reference_scores:
                reference_mean = float(np.mean(reference_scores))
                metrics["reference_score"] = torch.tensor(reference_mean)
                metrics["reward_best_minus_reference"] = torch.tensor(
                    float(valid_rewards.max(axis=1).mean() - reference_mean)
                )
            for name, values in subscore_sums.items():
                metrics[f"subscore/{name}"] = torch.tensor(float(np.mean(values)))
        metrics["reward_valid_fraction"] = torch.tensor(float(valid.mean()))

        metrics["_reference_reward"] = torch.from_numpy(reference).to(device)
        metrics["_reference_valid"] = torch.from_numpy(reference_valid).to(device)
        # NaN where a metric was not produced (EC without a predecessor); consumers must mask.
        metrics["_subscores"] = torch.from_numpy(subscores).to(device)
        metrics["_subscore_names"] = metric_names
        if self._keep_states:
            metrics["_results"] = results
        return (
            torch.from_numpy(rewards).to(device),
            torch.from_numpy(valid).to(device),
            metrics,
        )

    def _reward_from_result(self, result: Dict[str, npt.NDArray[np.float64]]) -> npt.NDArray[np.float32]:
        """Reward is the aggregate EPDMS unless a sub-score weighting is configured."""
        weights = self._config.reward_subscore_weights
        if not weights:
            if "two_frame_extended_comfort" in result:
                return _aggregate_with_ec(result).astype(np.float32)
            return result["score"].astype(np.float32)
        total = np.zeros_like(result["score"])
        for name, weight in weights.items():
            if name not in result:
                raise KeyError(f"sub-score '{name}' is not produced by the scorer")
            total = total + weight * result[name]
        return (total / sum(weights.values())).astype(np.float32)
