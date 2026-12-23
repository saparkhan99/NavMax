"""GPU group reward: exact NAVSIM-v2 EPDMS of G candidate trajectories per scene, simulated and scored on the GPU.

The public contract matches the CPU reference :class:`navmax.cpu_reference.GroupRewardEvaluator` (same inputs, same
rewards / valid mask / metrics dict); only simulation and metric evaluation change backend. Scenes come from tensor
records (`RewardConfig.reward_gpu_cache_path`, see `navmax.records`) or, without them, from the NAVSIM metric cache.
Call `navmax.install_fast_map()` once per process for the banded map kernel (bit-identical, faster).
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import get_trajectory_as_array
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorerConfig
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_state_to_state_array,
)

from navmax.cpu_reference import (
    GroupRewardEvaluator, RewardConfig, _DEFAULT_SOURCE, _EC_NAME, _NON_SUBSCORE_KEYS,
    subscore_names,
)
from navmax.full_scorer import score_scenes_full_gpu, two_frame_extended_comfort_gpu
from navmax.records import PackedSceneReader
from navmax.simulator import TorchPDMSimulator, interpolate_relative_poses_torch

logger = logging.getLogger(__name__)


class GPUGroupRewardEvaluator(GroupRewardEvaluator):
    """Exact EPDMS-v2 group reward with CUDA simulation and scoring."""

    def __init__(self, config: RewardConfig, trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5),
                 proposal_sampling=TrajectorySampling(num_poses=40, interval_length=0.1)):
        super().__init__(config, trajectory_sampling, proposal_sampling)
        self._gpu_simulator = None
        self._gpu_config = PDMScorerConfig(human_penalty_filter=False)
        self._load_workers = max(1, int(config.reward_gpu_load_workers))
        self._scene_batch_size = max(1, int(config.reward_gpu_scene_batch_size))
        # "previous_choice" scores EC against the previous frame's chosen candidate, found in the
        # same call, instead of the previous frame's root from the prev_root_states dumps.
        self._ec_reference = str(config.ec_reference)
        self._gpu_prev_banks = self._load_prev_banks() if self._ec_reference == "root" else None
        self._frame_links = (self._load_frame_links() if self._ec_reference == "previous_choice"
                             else None)
        packed_path = config.reward_gpu_cache_path
        self._packed_reader = (PackedSceneReader(packed_path, config.metric_cache_lru_size)
                               if packed_path else None)
        logger.info("reward backend: exact CUDA EPDMS-v2 (%d cache loaders, scene chunk %d)",
                    self._load_workers, self._scene_batch_size)
        if self._packed_reader is not None:
            logger.info("reward packed cache: %d tensor-only scenes from %s",
                        len(self._packed_reader.tokens), packed_path)

    @property
    def available_tokens(self):
        return (self._packed_reader.tokens if self._packed_reader is not None
                else super().available_tokens)

    def _load_prev_banks(self):
        paths = dict(self._config.prev_root_states_paths or {})
        if not paths and self._config.prev_root_states_path:
            paths[_DEFAULT_SOURCE] = self._config.prev_root_states_path
        banks = {}
        for name, directory in paths.items():
            root = Path(directory)
            banks[str(name)] = {
                "states": np.load(root / "states.npy", mmap_mode="r"),
                "index": {str(t): i for i, t in enumerate(np.load(root / "tokens.npy"))},
                "dt": np.load(root / "dt.npy"),
            }
        return banks or None

    def _load_frame_links(self):
        """token -> (predecessor token, dt s) for frames 0.45-0.55 s after another in their log."""
        path = self._config.root_pool_path
        if not path:
            raise ValueError("ec_reference='previous_choice' needs root_pool_path for frame timing")
        pool = np.load(path, allow_pickle=True)
        tokens, logs = pool["tokens"].astype(str), pool["logs"].astype(str)
        times = pool["start_time"].astype(np.float64)
        order = np.lexsort((times, logs))
        links = {}
        for previous, current in zip(order[:-1], order[1:]):
            gap = times[current] - times[previous]
            if logs[current] == logs[previous] and 0.45 <= gap <= 0.55:
                links[tokens[current]] = (tokens[previous], float(gap))
        logger.info("EC reference: previous frame's chosen candidate (%d frame links)", len(links))
        return links

    def _attach_previous_choice_ec(self, tokens, sources, results) -> int:
        """EC of every candidate against the predecessor frame's chosen candidate in this call.

        The chosen candidate is the predecessor's best by EC-FREE score over its whole group,
        root included. Choosing on the EC-free score breaks the recursion (t-1's choice would
        otherwise depend on t-2's), so every frame is resolved in one pass. Returns the number of
        groups that received an EC term.
        """
        chosen = {}
        for token, source, result in zip(tokens, sources, results):
            states = result.get("_states")
            if states is not None:
                chosen[(str(token), source)] = states[int(np.argmax(result["score"]))]
        attached = 0
        for token, source, result in zip(tokens, sources, results):
            states = result.pop("_states", None)
            link = self._frame_links.get(str(token))
            if states is None or link is None:
                continue
            previous = chosen.get((link[0], source))
            if previous is None:
                continue
            overlap = int(round(link[1] / 0.1))
            if overlap < 1 or overlap >= states.shape[1]:
                continue
            current = states[:, :states.shape[1] - overlap]
            previous = previous[overlap:]
            result[_EC_NAME] = two_frame_extended_comfort_gpu(
                current, previous[None].expand(len(current), -1, -1), 0.1).cpu().numpy()
            attached += 1
        return attached

    def _load_batch(self, tokens):
        reader = self._packed_reader or self._reader
        with ThreadPoolExecutor(max_workers=min(self._load_workers, len(tokens))) as pool:
            return list(pool.map(reader.get, tokens))

    def _attach_ec(self, result, states, token, source):
        if not self._gpu_prev_banks:
            return
        bank = self._gpu_prev_banks.get(str(source or _DEFAULT_SOURCE))
        if bank is None:
            logger.warning("no prev_states dump for root source %r; EC dropped for %s", source, token)
            return
        position = bank["index"].get(str(token))
        if position is None:
            return
        overlap = int(round(float(bank["dt"][position]) / 0.1))
        if overlap < 1 or overlap >= states.shape[1]:
            return
        # The mmap view is read-only.  Copy before ``as_tensor`` so PyTorch never exposes a
        # non-writable NumPy buffer (the tensor is small: one 41-state predecessor trajectory).
        previous = torch.as_tensor(np.array(bank["states"][position], copy=True),
                                   dtype=torch.float64, device=states.device)
        current = states[:, :states.shape[1] - overlap]
        previous = previous[overlap:]
        if previous.shape[0] != current.shape[1]:
            logger.warning("EC horizon mismatch for %s; EC dropped", token)
            return
        result[_EC_NAME] = two_frame_extended_comfort_gpu(
            current, previous[None].expand(len(current), -1, -1), 0.1).cpu().numpy()

    def _score_gpu(self, tokens, proposals, sources):
        device = proposals.device
        caches = self._load_batch(tokens)
        if self._gpu_simulator is None or self._gpu_simulator.device != device:
            self._gpu_simulator = TorchPDMSimulator(self._proposal_sampling, device=str(device))

        batch, group = proposals.shape[:2]
        initial = torch.stack([torch.as_tensor(
            c.initial_state if hasattr(c, "initial_state") else ego_state_to_state_array(c.ego_state),
            dtype=torch.float64, device=device) for c in caches])
        initial_times = [int(c.initial_time_us) if hasattr(c, "initial_time_us")
                         else c.ego_state.time_point.time_us for c in caches]
        flat_initial = initial[:, None].expand(-1, group, -1).reshape(batch * group, -1)
        candidate_requested = interpolate_relative_poses_torch(
            proposals.reshape(batch * group, *proposals.shape[2:]), flat_initial,
            initial_time_us=np.repeat(initial_times, group)).reshape(batch, group, 41, 11)

        requested, prefixes, human_indices = [], [], []
        for i, cache in enumerate(caches):
            pdm_requested = (cache.pdm_requested_states if hasattr(cache, "pdm_requested_states")
                             else get_trajectory_as_array(
                                 cache.trajectory, self._proposal_sampling,
                                 cache.ego_state.time_point))
            prefix = [torch.as_tensor(pdm_requested, dtype=torch.float64, device=device)[None]]
            human_idx = None
            human_poses = (cache.human_relative_poses if hasattr(cache, "human_relative_poses")
                           else (None if cache.human_trajectory is None
                                 else cache.human_trajectory.poses))
            if human_poses is not None:
                human_pose = torch.as_tensor(human_poses, dtype=torch.float64, device=device)[None]
                human = interpolate_relative_poses_torch(
                    human_pose, initial[i:i+1], initial_time_us=[initial_times[i]])
                human_idx = 1
                prefix.append(human)
            prefixes.append(len(prefix)); human_indices.append(human_idx)
            requested.append(torch.cat((*prefix, candidate_requested[i]), dim=0))

        counts = [len(x) for x in requested]
        requested_all = torch.cat(requested)
        initial_all = torch.cat([initial[i:i+1].expand(count, -1)
                                 for i, count in enumerate(counts)])
        simulated = list(self._gpu_simulator.simulate_proposals_torch(
            requested_all, initial_all).split(counts))
        scored = score_scenes_full_gpu(
            simulated, caches, self._gpu_config,
            scene_batch_size=min(self._scene_batch_size, batch),
        )

        outputs = []
        weights = torch.as_tensor(self._gpu_config.weighted_metrics_array,
                                  dtype=torch.float64, device=device)
        keep = torch.ones(len(weights), dtype=torch.bool, device=device); keep[4] = False
        names = (
            "no_at_fault_collisions", "drivable_area_compliance",
            "traffic_light_compliance", "driving_direction_compliance",
        )
        weighted_names = ("ego_progress", "time_to_collision_within_bound",
                          "lane_keeping", "history_comfort")
        for token, cache, source, states, gpu, prefix, human_idx in zip(
                tokens, caches, sources, simulated, scored, prefixes, human_indices):
            raw_multi = gpu.multi_metrics
            raw_weighted = gpu.weighted_metrics
            multi, weighted = raw_multi.clone(), raw_weighted.clone()
            if human_idx is not None and cache.scene_type == SceneFrameType.ORIGINAL:
                multi = torch.where((multi[:, human_idx] == 0)[:, None],
                                    torch.ones_like(multi), multi)
                weighted = torch.where((weighted[:, human_idx] == 0)[:, None],
                                       torch.ones_like(weighted), weighted)
            if self._config.reward_gpu_official_independent:
                # The online GRPO reward intentionally scores the complete candidate group in one
                # PDM call, so progress is normalized across that group. Official NAVSIM eval calls
                # pdm_score once per candidate: each candidate is normalized only against the PDM
                # proposal. Recreate that contract without repeating simulation/scoring G times.
                gate = raw_multi.prod(dim=0)
                pdm_masked_progress = gpu.progress_raw[0] * gate[0]
                candidate_indices = torch.arange(prefix, prefix + group, device=device)
                candidate_masked_progress = gpu.progress_raw[candidate_indices] * gate[candidate_indices]
                norm = torch.maximum(pdm_masked_progress, candidate_masked_progress)
                independent_progress = torch.where(
                    norm > self._gpu_config.progress_distance_threshold,
                    (gpu.progress_raw[candidate_indices] / norm).clamp(0, 1),
                    torch.ones_like(norm),
                )
                weighted[0, candidate_indices] = independent_progress
                # Human filtering of HC in a grouped call can differ at the hard comfort boundary
                # from the official separate human call. The canonical navtest contract retains
                # the candidate's own HC here; this is also what established phase-1 dumps contain.
                weighted[3, candidate_indices] = raw_weighted[3, candidate_indices]
            scores = multi.prod(0) * (weighted[keep] * weights[keep, None]).sum(0) / weights[keep].sum()
            out = {"score": scores[prefix:].cpu().numpy()}
            for row, name in enumerate(names):
                out[name] = multi[row, prefix:].cpu().numpy()
                if human_idx is not None:
                    out[f"reference_{name}"] = multi[row, human_idx].cpu().numpy()
            for row, name in enumerate(weighted_names):
                out[name] = weighted[row, prefix:].cpu().numpy()
                if human_idx is not None:
                    out[f"reference_{name}"] = weighted[row, human_idx].cpu().numpy()
            if human_idx is not None:
                out["reference_score"] = scores[human_idx].cpu().numpy()
            candidate_states = states[prefix:]
            if self._ec_reference == "previous_choice":
                out["_states"] = candidate_states
            else:
                self._attach_ec(out, candidate_states, str(token), source)
            if self._keep_states:
                out["simulated_states"] = candidate_states.cpu().numpy()

            outputs.append(out)
        return outputs

    def __call__(self, tokens: Sequence[str], proposals: torch.Tensor,
                 root_sources: Optional[Sequence[str]] = None):
        device = proposals.device
        sources = list(root_sources) if root_sources is not None else [None] * len(tokens)
        if len(sources) != len(tokens):
            raise ValueError("root_sources and tokens must have equal length")
        results = self._score_gpu(list(tokens), proposals.detach(), sources)
        batch_size, group_size = proposals.shape[:2]
        ec_attached = (self._attach_previous_choice_ec(list(tokens), sources, results)
                       if self._ec_reference == "previous_choice" else None)

        rewards = np.zeros((batch_size, group_size), np.float32)
        valid = np.zeros(batch_size, bool)
        reference = np.zeros(batch_size, np.float32)
        reference_valid = np.zeros(batch_size, bool)
        reference_scores: List[float] = []
        subscore_sums: Dict[str, List[float]] = {}
        metric_names = subscore_names() + (_EC_NAME,)
        subscores = np.full((batch_size, group_size, len(metric_names)), np.nan, np.float32)

        for index, result in enumerate(results):
            rewards[index] = self._reward_from_result(result)
            valid[index] = True
            if "reference_score" in result:
                value = float(result["reference_score"])
                reference_scores.append(value); reference[index] = value; reference_valid[index] = True
            for name, values in result.items():
                if name.startswith("reference_") or name in _NON_SUBSCORE_KEYS:
                    continue
                subscore_sums.setdefault(name, []).append(float(np.mean(values)))
            for column, name in enumerate(metric_names):
                values = result.get(name)
                if values is not None:
                    subscores[index, :, column] = np.asarray(values, np.float32)[:group_size]

        metrics = {name: torch.tensor(0.0) for name in (
            "reward_mean", "reward_best", "reward_worst", "reward_spread",
            "reference_score", "reward_best_minus_reference")}
        for name in metric_names:
            metrics[f"subscore/{name}"] = torch.tensor(0.0)
        if valid.any():
            vr = rewards[valid]
            metrics["reward_mean"] = torch.tensor(float(vr.mean()))
            metrics["reward_best"] = torch.tensor(float(vr.max(1).mean()))
            metrics["reward_worst"] = torch.tensor(float(vr.min(1).mean()))
            metrics["reward_spread"] = torch.tensor(float(vr.std(1).mean()))
            if reference_scores:
                mean = float(np.mean(reference_scores)); metrics["reference_score"] = torch.tensor(mean)
                metrics["reward_best_minus_reference"] = torch.tensor(float(vr.max(1).mean() - mean))
            for name, values in subscore_sums.items():
                metrics[f"subscore/{name}"] = torch.tensor(float(np.mean(values)))
        metrics["reward_valid_fraction"] = torch.tensor(float(valid.mean()))
        if ec_attached is not None:
            # Share of groups whose EC was scored against the previous frame's chosen candidate;
            # ~0.75 with runs of 4 (run heads have no predecessor in the call).
            metrics["ec_previous_choice_fraction"] = torch.tensor(ec_attached / max(batch_size, 1))
        metrics["_reference_reward"] = torch.from_numpy(reference).to(device)
        metrics["_reference_valid"] = torch.from_numpy(reference_valid).to(device)
        metrics["_subscores"] = torch.from_numpy(subscores).to(device)
        metrics["_subscore_names"] = metric_names
        if self._keep_states:
            metrics["_results"] = results
        return (torch.from_numpy(rewards).to(device), torch.from_numpy(valid).to(device), metrics)
