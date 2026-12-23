"""Tensor-only scene records: reading (disk LRU, GPU-resident) and building them from a NAVSIM metric cache.

A record (`navmax.v4_cache.V4SceneCache`, one `<token>.pt` per scene plus a `tokens.pt` index) holds everything the
GPU simulator and scorer read for one scene: the initial ego state, the PDM-Closed reference proposal (41 requested
states), the logged human poses, the drivable-area polygons packed edge by edge, the centre line, the logged
observation packed into tensors (exact Shapely polygon vertices and centroids per step), and the ego history for
history comfort. Conversion is lossless: no rasterisation, no resampling of geometry.

Two layouts exist, both read by every scorer entry point:
- training records (`build_tree_record`, `tools/build_records.py`): ragged observation, plus logged-agent tracks;
- evaluation records (`build_eval_record`, `tools/build_eval_cache.py`): dense `[T, O, V]` observation.

Records written by the research code this package was extracted from pickle their classes under NAVSIM module paths
(`navsim.planning.simulation.planner.pdm_planner.scoring.{gpu_pdm_scorer,gpu_pdm_v4_cache,torch_pdm_full_scorer}`).
`load_record` (used by every reader here) maps those to `navmax.{map_scorer,v4_cache,full_scorer}`, so existing record
directories load without the research code; always read records through `load_record`, not a bare `torch.load`.
"""

import dataclasses
import os
import pickle
import threading
import time
import types
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_LEGACY = "navsim.planning.simulation.planner.pdm_planner.scoring."
_MODULE_MAP = {
    _LEGACY + "gpu_pdm_scorer": "navmax.map_scorer",
    _LEGACY + "gpu_pdm_v4_cache": "navmax.v4_cache",
    _LEGACY + "torch_pdm_full_scorer": "navmax.full_scorer",
}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(_MODULE_MAP.get(module, module), name)


_pickle = types.ModuleType("navmax_record_pickle")
_pickle.__dict__.update({k: v for k, v in pickle.__dict__.items() if not k.startswith("__")})
_pickle.Unpickler = _Unpickler


def load_record(path, map_location="cpu"):
    """`torch.load` of one record (or a `tokens.pt` index), with legacy NAVSIM class paths mapped to NavMax."""
    return torch.load(path, map_location=map_location, pickle_module=_pickle, weights_only=False)


class PackedSceneReader:
    """Small thread-safe LRU over tensor-only reward records."""

    def __init__(self, directory: str, lru_size: int = 256):
        self.root = Path(directory)
        index = self.root / "tokens.pt"
        if not index.exists():
            raise FileNotFoundError(
                f"incomplete GPU reward cache {self.root}: tokens.pt is missing")
        self.tokens = [str(token) for token in load_record(index)]
        self._token_set = set(self.tokens)
        self._lru_size = int(lru_size)
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def __contains__(self, token: str) -> bool:
        return token in self._token_set

    def get(self, token: str):
        # Calls are issued by a ThreadPoolExecutor. Avoid holding a lock during disk I/O; duplicate
        # reads are harmless and training tokens normally occur only once per epoch.
        with self._lock:
            cached = self._cache.get(token)
            if cached is not None:
                self._cache.move_to_end(token)
                return cached
        value = load_record(self.root / f"{token}.pt")
        with self._lock:
            self._cache[token] = value
            self._cache.move_to_end(token)
            while len(self._cache) > self._lru_size:
                self._cache.popitem(last=False)
        return value


# --------------------------------------------------------------------------------------------------------------------
# GPU-resident readers (throughput only; scores are identical to PackedSceneReader's)
# --------------------------------------------------------------------------------------------------------------------

def to_gpu(rec, dev):
    """A training record with its ragged observation tensors moved to `dev`."""
    from navmax.full_scorer import RaggedPackedObservation

    p = rec.packed_observation
    fields = {f.name: getattr(p, f.name) for f in dataclasses.fields(RaggedPackedObservation)}
    fields = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in fields.items()}
    return dataclasses.replace(rec, packed_observation=RaggedPackedObservation(**fields))


class ResidentReader:
    """Drop-in for `PackedSceneReader` (e.g. `EPDMSReward.reader`) that keeps a fixed set of scenes on the GPU: agent
    tensors moved to `dev` and the map's band table (`navmax.fast_map`) built once, so no scene is read, unpacked or
    uploaded while training. `prev_tokens` (previous frames, for extended comfort) keep only the two fields
    `EPDMSReward.__call__` reads from a previous frame's record. Needs `install_fast_map()` for the band tables to be
    used. `fast_gpu_scorer` defaults to `navmax.fast_map`."""

    def __init__(self, root, tokens, prev_tokens, dev, fast_gpu_scorer=None, workers: int = 16):
        if fast_gpu_scorer is None:
            from navmax import fast_map as fast_gpu_scorer
        from navmax import nurec as _nurec
        root = Path(root)
        fast_gpu_scorer.CACHE_SIZE = 10 ** 9
        _nurec.NUREC_CACHE_SIZE = 10 ** 9
        self.records = {}

        def read(tok):
            return tok, load_record(root / f"{tok}.pt")

        t0 = time.time()
        with ThreadPoolExecutor(workers) as pool:
            for tok, rec in pool.map(read, tokens):
                rec = to_gpu(rec, dev)
                fast_gpu_scorer._banded(rec.drivable_area_map._gpu_packed_polygon_map, dev, 1e-10)
                if getattr(rec, "nurec_data", None) is not None:
                    _nurec.get_nurec_gpu_data(rec, dev)
                self.records[tok] = rec
            for tok, rec in pool.map(read, sorted(set(prev_tokens) - set(tokens))):
                self.records[tok] = SimpleNamespace(initial_state=rec.initial_state, initial_time_us=rec.initial_time_us)
        if torch.device(dev).type == "cuda":
            torch.cuda.synchronize()
        self.seconds = time.time() - t0
        self.gb = torch.cuda.memory_allocated(dev) / 1e9 if torch.device(dev).type == "cuda" else 0.0

    def __contains__(self, token):
        return token in self.records

    def get(self, token):
        return self.records[token]


class HybridReader:
    """Records of the `resident` reader (a ResidentReader) from the GPU, the rest from `disk` (a PackedSceneReader);
    scores are identical either way. Band tables of disk-read records are dropped from the fast-map cache after `keep`
    later disk reads, so the cache cannot grow with them (the resident ones stay: ResidentReader makes the cache
    unbounded). `fast_gpu_scorer` defaults to `navmax.fast_map`."""

    def __init__(self, resident, disk, fast_gpu_scorer=None, keep=2048):
        import collections
        if fast_gpu_scorer is None:
            from navmax import fast_map as fast_gpu_scorer
        self.res, self.disk, self.fgs, self.keep = resident, disk, fast_gpu_scorer, keep
        self.recent, self.lock = collections.deque(), threading.Lock()
        self.recent_nurec = collections.deque()
        self.n_res = self.n_disk = 0

    def __contains__(self, token):
        return token in self.res or token in self.disk

    def get(self, token):
        if token in self.res:
            self.n_res += 1
            return self.res.get(token)
        rec = self.disk.get(token)
        self.n_disk += 1
        m = getattr(getattr(rec, "drivable_area_map", None), "_gpu_packed_polygon_map", None)
        nd = getattr(rec, "nurec_data", None)
        if m is not None or nd is not None:
            with self.lock:
                if m is not None:
                    self.recent.append(id(m))
                    while len(self.recent) > self.keep:
                        old = self.recent.popleft()
                        hit = self.fgs._cache.get(old)
                        if hit is not None and old not in self.recent:
                            self.fgs._cache.pop(old, None)
                if nd is not None:
                    self.recent_nurec.append(nd)
                    while len(self.recent_nurec) > self.keep:
                        old_nd = self.recent_nurec.popleft()
                        if old_nd not in self.recent_nurec:
                            from navmax.nurec import evict_nurec_gpu_cache
                            evict_nurec_gpu_cache(old_nd)
        return rec


# --------------------------------------------------------------------------------------------------------------------
# Building records from a NAVSIM metric cache
# --------------------------------------------------------------------------------------------------------------------

def _agent_tracks(metric_cache, num_states: int):
    """
    Global-frame agent tracks over the simulated horizon.

    :return: tokens [N], positions [N, num_states, 3], mask [N, num_states], dims [N, 2],
             is_vru [N].

    The tracks are the LOGGED ones (`current_tracked_objects` + `future_tracked_objects`, 10 Hz),
    which is exactly what the scorer's observation holds under the default `log_replay` traffic
    policy. They are stored in training records as metadata; no NavMax score reads them.
    """
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES

    if getattr(metric_cache, "agent_track_positions", None) is not None:
        return (
            list(metric_cache.agent_track_tokens),
            np.asarray(metric_cache.agent_track_positions)[:, :num_states],
            np.asarray(metric_cache.agent_track_mask)[:, :num_states],
            np.asarray(metric_cache.agent_track_dims),
            np.asarray(metric_cache.agent_track_is_vru),
        )

    frames = list(metric_cache.current_tracked_objects[:1]) + list(metric_cache.future_tracked_objects)
    frames = frames[:num_states]

    present = list(frames[0].tracked_objects)
    index = {obj.track_token: slot for slot, obj in enumerate(present)}
    count = len(present)

    positions = np.zeros((count, num_states, 3), dtype=np.float64)
    mask = np.zeros((count, num_states), dtype=bool)
    dims = np.zeros((count, 2), dtype=np.float64)
    is_vru = np.zeros(count, dtype=bool)

    for slot, obj in enumerate(present):
        dims[slot] = (obj.box.length, obj.box.width)
        is_vru[slot] = obj.tracked_object_type in AGENT_TYPES

    for time_idx, frame in enumerate(frames):
        for obj in frame.tracked_objects:
            slot = index.get(obj.track_token)
            if slot is None:
                continue  # an agent that appears later cannot be detected at t = 0
            centre = obj.box.center
            positions[slot, time_idx] = (centre.x, centre.y, centre.heading)
            mask[slot, time_idx] = True

    tokens = [obj.track_token for obj in present]
    return tokens, positions, mask, dims, is_vru


def _map_indices(cache):
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from navmax.map_scorer import _indices

    types_, map_tokens = cache.drivable_area_map.map_types, cache.drivable_area_map.tokens
    lane = _indices(types_, (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR))
    return {
        "lane": lane,
        "drivable": _indices(types_, (
            SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA,
        )),
        "intersection": _indices(types_, (SemanticMapLayer.INTERSECTION,)),
        "on_route": [i for i in lane if map_tokens[i] in set(cache.route_lane_ids)],
    }


def build_tree_record(token: str, cache, sampling=None):
    """Training record of one scene (ragged observation + logged-agent tracks) from its NAVSIM `MetricCache`."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
        ego_state_to_state_array)
    from navmax.full_scorer import dense_observation_to_ragged, extract_history_states, pack_observation
    from navmax.map_scorer import _pack_polygon_map
    from navmax.nurec import extract_nurec_scene_data, extract_vehicle_params
    from navmax.v4_cache import PackedMapProxy, V4SceneCache

    sampling = sampling or TrajectorySampling(num_poses=40, interval_length=0.1)
    horizon = sampling.num_poses + 1
    indices = _map_indices(cache)
    tracks = _agent_tracks(cache, horizon)
    frames = [cache.observation[t] for t in range(horizon)]
    observation_tokens = tuple(sorted(set(token for frame in frames for token in frame.tokens)))
    rear = cache.ego_state.rear_axle
    nurec_data = extract_nurec_scene_data(cache, horizon)
    vehicle_params = extract_vehicle_params(cache) if nurec_data is not None else None
    return V4SceneCache(
        token=token,
        log_name=cache.log_name,
        frame_type=cache.scene_type,
        start_time=cache.timepoint.time_s,
        initial_state=ego_state_to_state_array(cache.ego_state),
        initial_time_us=cache.ego_state.time_point.time_us,
        model_features={},
        pdm_requested_states=get_trajectory_as_array(
            cache.trajectory, sampling, cache.ego_state.time_point),
        human_relative_poses=(None if cache.human_trajectory is None else
                              np.asarray(cache.human_trajectory.poses, np.float64)),
        drivable_area_map=PackedMapProxy(_pack_polygon_map(cache.drivable_area_map)),
        map_polygon_indices=indices,
        centerline=np.asarray(cache.centerline.linestring.coords, np.float64),
        packed_observation=dense_observation_to_ragged(
            pack_observation(cache.observation, horizon, "cpu")),
        packed_history_states=extract_history_states(cache.past_human_trajectory),
        observation_token_names=observation_tokens,
        agent_track_tokens=tuple(tracks[0]),
        agent_track_positions=tracks[1],
        agent_track_mask=tracks[2],
        agent_track_dims=tracks[3],
        agent_track_is_vru=tracks[4],
        ego_origin=np.asarray((rear.x, rear.y, rear.heading), np.float64),
        vehicle_params=vehicle_params,
        nurec_data=nurec_data,
    )


def build_eval_record(token: str, cache, sampling=None, model_features=None):
    """Evaluation record of one scene (dense observation; `model_features` optional, default none)."""
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
        ego_state_to_state_array)
    from navmax.full_scorer import extract_history_states, pack_observation
    from navmax.map_scorer import _pack_polygon_map
    from navmax.nurec import extract_nurec_scene_data, extract_vehicle_params
    from navmax.v4_cache import PackedMapProxy, V4SceneCache

    sampling = sampling or TrajectorySampling(num_poses=40, interval_length=0.1)
    horizon = sampling.num_poses + 1
    indices = _map_indices(cache)
    nurec_data = extract_nurec_scene_data(cache, horizon)
    vehicle_params = extract_vehicle_params(cache) if nurec_data is not None else None
    return V4SceneCache(
        token,
        cache.log_name,
        cache.scene_type,
        cache.timepoint.time_s,
        ego_state_to_state_array(cache.ego_state),
        cache.ego_state.time_point.time_us,
        dict(model_features or {}),
        get_trajectory_as_array(cache.trajectory, sampling, cache.ego_state.time_point),
        None if cache.human_trajectory is None else np.asarray(cache.human_trajectory.poses, np.float64),
        PackedMapProxy(_pack_polygon_map(cache.drivable_area_map)),
        indices,
        np.asarray(cache.centerline.linestring.coords, np.float64),
        pack_observation(cache.observation, horizon, "cpu"),
        extract_history_states(cache.past_human_trajectory),
        vehicle_params=vehicle_params,
        nurec_data=nurec_data,
    )


def save_atomic(obj, path: Path) -> None:
    """torch.save through a temporary file + rename, so an interrupted build never leaves a partial record."""
    path = Path(path)
    temporary = path.with_suffix(f".pt.tmp.{os.getpid()}")
    torch.save(obj, temporary)
    os.replace(temporary, path)
