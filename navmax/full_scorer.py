"""CUDA implementations of the remaining NAVSIM-v2 PDM metrics.

The module keeps scene objects on the host only long enough to pack their immutable polygon and
metadata representation.  Proposal geometry, intersections, collision/TTC decisions, progress,
comfort and aggregation are evaluated in float64 Torch tensors on CUDA.  Cache decompression and
unpickling are host I/O and are intentionally handled by the asynchronous loader below.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import os
import time
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import savgol_filter
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

from navmax.map_scorer import (
    GPUPDMMapMetrics, score_map_metrics, score_map_metrics_batch, state_array_to_coords_torch)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_states_to_state_array)


@dataclass(frozen=True)
class PackedObservation:
    vertices: torch.Tensor       # [T,O,V,2]
    centroids: torch.Tensor      # [T,O,2], exact Shapely polygon centroids
    vertex_valid: torch.Tensor   # [T,O,V]
    object_valid: torch.Tensor   # [T,O]
    token_index: torch.Tensor    # [T,O]
    red_light: torch.Tensor      # [T,O]
    is_agent: torch.Tensor       # [K]
    stopped: torch.Tensor        # [K]
    heading: torch.Tensor        # [K]
    initially_ignored: torch.Tensor  # [K]


@dataclass(frozen=True)
class RaggedPackedObservation:
    """Lossless disk representation without `[T,O,max_vertices]` host padding."""

    vertices: torch.Tensor          # [sum(vertices),2]
    vertex_offsets: torch.Tensor    # [T,O+1], global offsets into vertices
    centroids: torch.Tensor
    object_valid: torch.Tensor
    token_index: torch.Tensor
    red_light: torch.Tensor
    is_agent: torch.Tensor
    stopped: torch.Tensor
    heading: torch.Tensor
    initially_ignored: torch.Tensor
    max_vertices: int


def dense_observation_to_ragged(packed: PackedObservation) -> RaggedPackedObservation:
    """Convert a CPU packed observation into compact lossless storage."""
    lengths = packed.vertex_valid.sum(-1).to(torch.int64)
    offsets = torch.zeros((*lengths.shape[:-1], lengths.shape[-1] + 1), dtype=torch.int64)
    pieces = []
    cursor = 0
    for time_idx in range(lengths.shape[0]):
        offsets[time_idx, 0] = cursor
        for object_idx in range(lengths.shape[1]):
            count = int(lengths[time_idx, object_idx])
            if count:
                pieces.append(packed.vertices[time_idx, object_idx, :count].contiguous())
                cursor += count
            offsets[time_idx, object_idx + 1] = cursor
    vertices = (torch.cat(pieces, dim=0) if pieces else
                torch.zeros((0, 2), dtype=packed.vertices.dtype))
    return RaggedPackedObservation(
        vertices, offsets, packed.centroids, packed.object_valid, packed.token_index,
        packed.red_light, packed.is_agent, packed.stopped, packed.heading,
        packed.initially_ignored, int(lengths.max()) if lengths.numel() else 0,
    )


def packed_observation_to(packed: Union[PackedObservation, RaggedPackedObservation],
                          device: torch.device | str) -> PackedObservation:
    if isinstance(packed, RaggedPackedObservation):
        resolved = torch.device(device)
        width = max(4, int(packed.max_vertices))
        offsets = packed.vertex_offsets.to(resolved, non_blocking=True)
        lengths = offsets[:, 1:] - offsets[:, :-1]
        slots = lengths.numel()
        slot_ids = torch.repeat_interleave(
            torch.arange(slots, device=resolved), lengths.reshape(-1))
        starts = offsets[:, :-1].reshape(-1)
        local = torch.arange(len(packed.vertices), device=resolved) - \
            torch.repeat_interleave(starts, lengths.reshape(-1))
        vertices = torch.zeros((*lengths.shape, width, 2),
                               dtype=packed.vertices.dtype, device=resolved)
        valid = torch.zeros((*lengths.shape, width),
                            dtype=torch.bool, device=resolved)
        if len(packed.vertices):
            flat_vertices = vertices.reshape(slots, width, 2)
            flat_valid = valid.reshape(slots, width)
            flat_vertices[slot_ids, local] = packed.vertices.to(resolved, non_blocking=True)
            flat_valid[slot_ids, local] = True
        return PackedObservation(
            vertices, packed.centroids.to(resolved, non_blocking=True), valid,
            packed.object_valid.to(resolved, non_blocking=True),
            packed.token_index.to(resolved, non_blocking=True),
            packed.red_light.to(resolved, non_blocking=True),
            packed.is_agent.to(resolved, non_blocking=True),
            packed.stopped.to(resolved, non_blocking=True),
            packed.heading.to(resolved, non_blocking=True),
            packed.initially_ignored.to(resolved, non_blocking=True),
        )
    return PackedObservation(*(value.to(device=device, non_blocking=True)
                               for value in packed.__dict__.values()))


@dataclass(frozen=True)
class TorchPDMResult:
    multi_metrics: torch.Tensor       # [4,G]: NC, DAC, TLC, DDC
    weighted_metrics: torch.Tensor    # [5,G]: EP, TTC, LK, HC, EC placeholder
    progress_raw: torch.Tensor
    collision_time_idcs: torch.Tensor
    ttc_time_idcs: torch.Tensor
    scores: torch.Tensor
    # Optional dense supervision retained for online sampler training.  Evaluation callers may
    # ignore these fields; exposing them avoids running the CPU scorer again for TwDAC/PwNC.
    non_drivable_area: Optional[torch.Tensor] = None  # [G,T]
    ego_coords: Optional[torch.Tensor] = None         # [G,T,5,2]
    fault_severity: Optional[torch.Tensor] = None     # [G,T,O], values 0/.5/1


def prefetch_metric_caches(loader, tokens: Sequence[str], workers: int = 8,
                            depth: int = 32) -> Iterator[Tuple[str, object]]:
    """Overlap XZ decompression/pickle I/O with CUDA scoring while preserving token order."""
    if workers <= 0:
        for token in tokens:
            yield token, loader.get_from_token(token)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        source = iter(enumerate(tokens))
        for _ in range(min(depth, len(tokens))):
            try:
                i, token = next(source)
            except StopIteration:
                break
            pending[i] = (token, pool.submit(loader.get_from_token, token))
        next_idx = 0
        while pending:
            token, future = pending.pop(next_idx)
            yield token, future.result()
            try:
                i, new_token = next(source)
                pending[i] = (new_token, pool.submit(loader.get_from_token, new_token))
            except StopIteration:
                pass
            next_idx += 1


def _polygon_vertices(geometry) -> np.ndarray:
    # Observation geometry consists of oriented boxes and red-light lane polygons.  Shapely's
    # closing coordinate is removed; holes are absent from both sources.
    if geometry.geom_type != "Polygon":
        geometry = geometry.convex_hull
    # Keep Shapely's repeated closing vertex.  It makes the final real edge contiguous even after
    # variable-length polygons are padded in a dense tensor.
    return np.asarray(geometry.exterior.coords, dtype=np.float64)


def pack_observation(observation, horizon: int, device: torch.device | str) -> PackedObservation:
    """Pack the already-prepared PDM observation into dense CUDA arrays."""
    frames = [observation[t] for t in range(horizon)]
    all_tokens = sorted(set(token for frame in frames for token in frame.tokens))
    token_to_idx = {token: i for i, token in enumerate(all_tokens)}
    max_objects = max(1, max(len(frame.tokens) for frame in frames))
    max_vertices = max(4, max((len(_polygon_vertices(g)) for f in frames for g in f._geometries), default=4))
    vertices = np.zeros((horizon, max_objects, max_vertices, 2), np.float64)
    centroids = np.zeros((horizon, max_objects, 2), np.float64)
    vertex_valid = np.zeros((horizon, max_objects, max_vertices), bool)
    object_valid = np.zeros((horizon, max_objects), bool)
    token_index = np.zeros((horizon, max_objects), np.int64)
    red = np.zeros((horizon, max_objects), bool)
    for t, frame in enumerate(frames):
        for j, (token, geometry) in enumerate(zip(frame.tokens, frame._geometries)):
            xy = _polygon_vertices(geometry)
            vertices[t, j, :len(xy)] = xy
            centroids[t, j] = (geometry.centroid.x, geometry.centroid.y)
            vertex_valid[t, j, :len(xy)] = True
            object_valid[t, j] = True
            token_index[t, j] = token_to_idx[token]
            red[t, j] = token.startswith(observation.red_light_token)

    k = len(all_tokens)
    is_agent, stopped, heading, ignored = (np.zeros(k, bool), np.ones(k, bool),
                                            np.zeros(k, np.float64), np.zeros(k, bool))
    ignored_tokens = set(observation.collided_track_ids)
    for token, i in token_to_idx.items():
        ignored[i] = token in ignored_tokens
        if token in observation.unique_objects:
            obj = observation.unique_objects[token]
            is_agent[i] = obj.tracked_object_type in AGENT_TYPES
            heading[i] = obj.box.center.heading
            # nuPlan treats every non-Agent as stopped.
            velocity = getattr(obj, "velocity", None)
            stopped[i] = velocity is None or float(velocity.magnitude()) <= 5e-2

    def tensor(x, dtype=None):
        return torch.as_tensor(x, dtype=dtype, device=device)
    return PackedObservation(tensor(vertices, torch.float64), tensor(centroids, torch.float64), tensor(vertex_valid),
                             tensor(object_valid), tensor(token_index, torch.long), tensor(red),
                             tensor(is_agent), tensor(stopped), tensor(heading, torch.float64),
                             tensor(ignored))


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _points_in_polygon(points: torch.Tensor, polygon: torch.Tensor,
                       valid: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Boundary-inclusive even/odd containment, broadcast over leading dimensions."""
    nxt = torch.roll(polygon, -1, dims=-2)
    edge_valid = valid & torch.roll(valid, -1, dims=-1)
    px, py = points[..., 0, None], points[..., 1, None]
    ax, ay, bx, by = polygon[..., 0], polygon[..., 1], nxt[..., 0], nxt[..., 1]
    dx, dy = bx - ax, by - ay
    cross = (px - ax) * dy - (py - ay) * dx
    within = ((px >= torch.minimum(ax, bx) - eps) & (px <= torch.maximum(ax, bx) + eps) &
              (py >= torch.minimum(ay, by) - eps) & (py <= torch.maximum(ay, by) + eps))
    boundary = ((cross.abs() <= eps * torch.maximum(dx.abs(), dy.abs()).clamp_min(1.0)) &
                within & edge_valid).any(-1)
    crosses = ((ay > py) != (by > py)) & edge_valid
    x_at_y = ax + (py - ay) * dx / torch.where(dy == 0, torch.ones_like(dy), dy)
    inside = (crosses & (px < x_at_y)).sum(-1).remainder(2).bool()
    return inside | boundary


def _polygon_intersections_dense(ego: torch.Tensor, obj: torch.Tensor, vv: torch.Tensor,
                                 object_valid: torch.Tensor, eps: float) -> torch.Tensor:
    """Dense bounded-size intersection kernel."""
    ea, eb = ego, torch.roll(ego, -1, dims=2)
    oa, ob = obj, torch.roll(obj, -1, dims=2)
    ov = vv & torch.roll(vv, -1, dims=2)
    p = ea[:, :, None, :, None]
    r = (eb - ea)[:, :, None, :, None]
    q = oa[None, :, :, None]
    s = (ob - oa)[None, :, :, None]
    rxs = _cross(r, s)
    qmp = q - p
    qmpxr, qmpxs = _cross(qmp, r), _cross(qmp, s)
    nonparallel = rxs.abs() > eps
    u = qmpxr / torch.where(nonparallel, rxs, torch.ones_like(rxs))
    v = qmpxs / torch.where(nonparallel, rxs, torch.ones_like(rxs))
    edge_hit = (nonparallel & (u >= -eps) & (u <= 1 + eps) &
                (v >= -eps) & (v <= 1 + eps) & ov[None, :, :, None]).any(dim=(-1, -2))
    # Object vertex inside ego rectangle.
    ego_valid = torch.ones(ego.shape[:3], dtype=torch.bool, device=ego.device)
    ego_contains_obj = _points_in_polygon(obj[..., 0, :][None], ego[:, :, None],
                                          ego_valid[:, :, None])
    # Ego corner inside an arbitrary observation polygon.
    obj_contains_ego = _points_in_polygon(ego[..., 0, :][:, :, None], obj[None], vv[None])
    return (edge_hit | ego_contains_obj | obj_contains_ego) & object_valid[None]


def polygon_intersections(ego: torch.Tensor, packed: PackedObservation,
                          eps: float = 1e-10) -> torch.Tensor:
    """Return `[G,T,O]` rectangle/polygon intersection flags on CUDA.

    Observation polygons are convex oriented boxes or lane-connector polygons in NAVSIM caches.
    The edge test plus mutual containment matches Shapely's boundary-inclusive ``intersects``.
    """
    # Nearly every observation object is a four-corner box.  Keep that common case dense, but do
    # not pad it to the vertex count of a potentially huge red-light lane polygon.
    obj, vv = packed.vertices, packed.vertex_valid
    counts = vv.sum(-1)
    small_valid = packed.object_valid & (counts <= 9)
    result = _polygon_intersections_dense(ego, obj[..., :9, :], vv[..., :9], small_valid, eps)
    # Large polygons are rare.  Score each separately so memory is O(G*T*V), never O(G*T*O*V).
    for ti, oj in ((counts > 9) & packed.object_valid).nonzero(as_tuple=False).tolist():
        local = _polygon_intersections_dense(
            ego[:, ti:ti+1], obj[ti:ti+1, oj:oj+1], vv[ti:ti+1, oj:oj+1],
            packed.object_valid[ti:ti+1, oj:oj+1], eps)
        result[:, ti, oj] = local[:, 0, 0]
    return result


def polygon_intersections_batch(egos: Sequence[torch.Tensor],
                                observations: Sequence[PackedObservation],
                                eps: float = 1e-10) -> List[torch.Tensor]:
    """Fuse the common small-polygon intersection path across multiple scenes."""
    if not egos:
        return []
    counts = [ego.shape[0] for ego in egos]
    max_g = max(counts)
    max_o = max(item.vertices.shape[1] for item in observations)
    # Tracked objects are closed four-corner boxes (five stored vertices).  Irregular polygons
    # are handled below without padding every box operation to their vertex count.
    box_vertices = 5
    padded_ego, vertices, vertex_valid, object_valid = [], [], [], []
    for ego, item in zip(egos, observations):
        padded_ego.append(F.pad(ego, (0, 0, 0, 0, 0, 0, 0, max_g - ego.shape[0])))
        small_v = min(box_vertices, item.vertices.shape[2])
        vertices.append(F.pad(item.vertices[..., :small_v, :],
                              (0, 0, 0, box_vertices-small_v, 0, max_o-item.vertices.shape[1])))
        vertex_valid.append(F.pad(item.vertex_valid[..., :small_v],
                                  (0, box_vertices-small_v, 0, max_o-item.vertices.shape[1])))
        valid = item.object_valid & (item.vertex_valid.sum(-1) == box_vertices)
        object_valid.append(F.pad(valid, (0, max_o-item.vertices.shape[1])))
    ego_batch = torch.stack(padded_ego)
    vertex_batch = torch.stack(vertices)
    vv_batch = torch.stack(vertex_valid)
    ov_batch = torch.stack(object_valid)
    dense = torch.vmap(_polygon_intersections_dense, in_dims=(0, 0, 0, 0, None))(
        ego_batch, vertex_batch, vv_batch, ov_batch, eps)
    output = []
    irregular_work = []
    for i, (g, item) in enumerate(zip(counts, observations)):
        local = dense[i, :g, :, :item.vertices.shape[1]]
        vertex_counts = item.vertex_valid.sum(-1)
        irregular = (vertex_counts != box_vertices) & item.object_valid
        irregular_indices = irregular.nonzero(as_tuple=False).tolist()
        vertex_counts_host = vertex_counts.cpu().numpy()
        for ti, oj in irregular_indices:
            vertex_count = int(vertex_counts_host[ti, oj])
            # Power-of-two buckets bound padding while reducing thousands of red-light polygon
            # launches to a small number of cross-scene vmap calls.
            bucket = 1 << max(0, vertex_count - 1).bit_length()
            irregular_work.append((bucket, i, ti, oj, vertex_count))
        output.append(local)
    buckets = {}
    for work in irregular_work:
        buckets.setdefault(work[0], []).append(work)
    for bucket, work_items in buckets.items():
        # Bounding each group avoids a single very large temporary for complex lane polygons.
        for lo in range(0, len(work_items), 256):
            group = work_items[lo:lo + 256]
            group_ego, group_obj, group_vv, group_valid = [], [], [], []
            for _, scene_i, ti, oj, vertex_count in group:
                ego = egos[scene_i][:, ti:ti+1]
                group_ego.append(F.pad(ego, (0, 0, 0, 0, 0, 0, 0, max_g-ego.shape[0])))
                vertices = observations[scene_i].vertices[ti:ti+1, oj:oj+1, :vertex_count]
                valid = observations[scene_i].vertex_valid[ti:ti+1, oj:oj+1, :vertex_count]
                group_obj.append(F.pad(vertices, (0, 0, 0, bucket-vertex_count)))
                group_vv.append(F.pad(valid, (0, bucket-vertex_count)))
                group_valid.append(observations[scene_i].object_valid[ti:ti+1, oj:oj+1])
            hits = torch.vmap(_polygon_intersections_dense, in_dims=(0, 0, 0, 0, None))(
                torch.stack(group_ego), torch.stack(group_obj), torch.stack(group_vv),
                torch.stack(group_valid), eps)[:, :, 0, 0]
            for row, (_, scene_i, ti, oj, _) in enumerate(group):
                output[scene_i][:, ti, oj] = hits[row, :counts[scene_i]]
    return output


def mark_initial_ego_intersections(packed: PackedObservation,
                                   initial_ego_polygon: torch.Tensor) -> PackedObservation:
    """Apply LogReplayTrafficAgents' initial-overlap filter without rebuilding observations.

    Log replay removes every tracked object intersecting the initial ego box from every future
    frame.  Keeping the polygons and marking their tokens ignored has identical scoring semantics.
    Red-light polygons are not tracked objects and are excluded from this token mask.
    """
    first = PackedObservation(
        packed.vertices[:1], packed.centroids[:1], packed.vertex_valid[:1],
        packed.object_valid[:1], packed.token_index[:1], packed.red_light[:1],
        packed.is_agent, packed.stopped, packed.heading, packed.initially_ignored)
    hits = polygon_intersections(initial_ego_polygon.reshape(1, 1, 4, 2), first)[0, 0]
    hits &= first.object_valid[0] & ~first.red_light[0]
    ignored = packed.initially_ignored.clone()
    ignored[packed.token_index[0, hits]] = True
    return PackedObservation(
        packed.vertices, packed.centroids, packed.vertex_valid, packed.object_valid,
        packed.token_index, packed.red_light, packed.is_agent, packed.stopped,
        packed.heading, ignored)


def _relative_angle(ego_xyh: torch.Tensor, track_xy: torch.Tensor) -> torch.Tensor:
    direction = torch.atan2(track_xy[..., 1] - ego_xyh[..., 1],
                            track_xy[..., 0] - ego_xyh[..., 0])
    delta = torch.atan2(torch.sin(direction - ego_xyh[..., 2]),
                        torch.cos(direction - ego_xyh[..., 2])).abs()
    return delta


def _first_event_per_token(hits: torch.Tensor, packed: PackedObservation) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return earliest flattened (time, object) event for every `[proposal, token]`."""
    g, t, o = hits.shape
    k = packed.is_agent.numel()
    event = torch.arange(t * o, device=hits.device, dtype=torch.long).reshape(1, t, o).expand(g, -1, -1)
    token = packed.token_index.reshape(1, t, o).expand(g, -1, -1)
    sentinel = t * o
    values = torch.where(hits, event, torch.full_like(event, sentinel)).reshape(g, -1)
    token = token.reshape(g, -1)
    first = torch.full((g, k), sentinel, dtype=torch.long, device=hits.device)
    first.scatter_reduce_(1, token, values, reduce="amin", include_self=True)
    return first, first < sentinel


def _gather_event(values: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Gather `[G,T,O,...]` at `[G,K]` flattened event indices."""
    g = values.shape[0]
    tail = values.shape[3:]
    flat = values.reshape(g, -1, *tail)
    index = event.clamp_max(flat.shape[1] - 1)
    index = index.reshape(g, *index.shape[1:], *([1] * len(tail))).expand(g, *event.shape[1:], *tail)
    return torch.gather(flat, 1, index)


def _front_segment_hits(front: torch.Tensor, packed: PackedObservation, eps: float = 1e-10) -> torch.Tensor:
    """Boundary-inclusive front-bumper/polygon intersections `[G,T,O]`."""
    # front [G,T,2,2]
    p, r = front[..., 0, :], front[..., 1, :] - front[..., 0, :]
    obj, vv = packed.vertices, packed.vertex_valid
    counts = vv.sum(-1)
    def dense(poly, valid, object_valid):
        a, b = poly, torch.roll(poly, -1, 2)
        edge_valid = valid & torch.roll(valid, -1, 2)
        q, s = a[None], (b-a)[None]
        pp, rr = p[:, :, None, None], r[:, :, None, None]
        rxs = _cross(rr, s)
        qmp = q - pp
        nonparallel = rxs.abs() > eps
        u = _cross(qmp, rr) / torch.where(nonparallel, rxs, torch.ones_like(rxs))
        v = _cross(qmp, s) / torch.where(nonparallel, rxs, torch.ones_like(rxs))
        edge_hit = (nonparallel & (u >= -eps) & (u <= 1+eps) &
                    (v >= -eps) & (v <= 1+eps) & edge_valid[None]).any(-1)
        endpoint_inside = (_points_in_polygon(front[..., 0, :][:, :, None], poly[None], valid[None]) |
                           _points_in_polygon(front[..., 1, :][:, :, None], poly[None], valid[None]))
        return (edge_hit | endpoint_inside) & object_valid[None]
    # At-fault collision bookkeeping explicitly excludes red-light lane polygons.  All remaining
    # tracked objects are closed four-corner boxes, so evaluate only their five stored vertices.
    small_valid = packed.object_valid & ~packed.red_light & (counts == 5)
    out = dense(obj[..., :5, :], vv[..., :5], small_valid)
    # Retain exact support for any future non-box, non-red collision object.
    irregular = packed.object_valid & ~packed.red_light & (counts != 5)
    for ti, oj in irregular.nonzero(as_tuple=False).tolist():
        local_front = front[:, ti:ti+1]
        local_obj, local_v = obj[ti:ti+1, oj:oj+1], vv[ti:ti+1, oj:oj+1]
        out[:, ti, oj] = dense(local_obj, local_v,
                               packed.object_valid[ti:ti+1, oj:oj+1])[:, 0, 0]
    return out


def collision_tlc_ttc(states: torch.Tensor, coords: torch.Tensor, areas: GPUPDMMapMetrics,
                      packed: PackedObservation, interval: float, stopped_speed: float,
                      future_window: float, collision_hits: Optional[torch.Tensor] = None,
                      projected_hits: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
    """CUDA port of NC, TLC and TTC, including token-order bookkeeping."""
    g, t = states.shape[:2]
    ego_poly = coords[..., :4, :]
    hits = collision_hits if collision_hits is not None else polygon_intersections(ego_poly, packed)
    tlc = (~(hits & packed.red_light[None]).any(dim=(1, 2))).to(torch.float64)
    if packed.is_agent.numel() == 0:
        ones = torch.ones(g, dtype=torch.float64, device=states.device)
        never = torch.full((g,), torch.inf, dtype=torch.float64, device=states.device)
        empty_fault = torch.zeros_like(hits, dtype=torch.float64)
        return ones, tlc, ones.clone(), never, never.clone(), empty_fault
    speeds = torch.linalg.vector_norm(states[..., 3:5], dim=-1)
    area_bad = areas.multiple_lanes | areas.non_drivable_area
    eligible = hits & ~packed.red_light[None]
    eligible &= ~packed.initially_ignored[packed.token_index][None]
    first, valid = _first_event_per_token(eligible, packed)
    o = packed.vertices.shape[1]
    ti, oj = first // o, first % o
    ti_safe, oj_safe = ti.clamp_max(t-1), oj.clamp_max(o-1)
    batch = torch.arange(g, device=states.device)[:, None]
    token = torch.arange(packed.is_agent.numel(), device=states.device)[None].expand(g, -1)
    centroid = packed.centroids[ti_safe, oj_safe]
    event_state = states[batch, ti_safe]
    angle = _relative_angle(event_state[..., :3], centroid)
    behind = angle > torch.deg2rad(torch.tensor(150.0, device=states.device))
    front_hits = _front_segment_hits(ego_poly[..., [0, 3], :], packed)
    flat_front = front_hits.reshape(g, -1)
    front = torch.gather(flat_front, 1, first.clamp_max(flat_front.shape[1]-1))
    bad_area = area_bad[batch, ti_safe]
    ego_stopped = speeds[batch, ti_safe] <= 5e-2
    at_fault = valid & ~ego_stopped & (packed.stopped[token] | front | (bad_area & ~behind & ~front))
    agent_fault, static_fault = at_fault & packed.is_agent[token], at_fault & ~packed.is_agent[token]
    nc = torch.where(agent_fault.any(1), torch.zeros(g, dtype=torch.float64, device=states.device),
                     torch.where(static_fault.any(1), torch.full((g,), .5, dtype=torch.float64,
                     device=states.device), torch.ones(g, dtype=torch.float64, device=states.device)))
    collision_time = torch.where(at_fault, ti_safe.to(torch.float64), torch.inf).min(1).values

    # Pairwise supervision needs every at-fault contact, including repeated contacts with a token
    # after its first at-fault event.  Mirror the reference scorer's time-ordered bookkeeping on
    # CUDA: a non-fault contact adds the token to the ignore set, while an at-fault contact remains
    # eligible at later timesteps.
    dynamic_ignored = packed.initially_ignored[None].expand(g, -1).clone()
    fault_severity = torch.zeros_like(hits, dtype=torch.float64)
    for time_idx in range(t):
        token_at_t = packed.token_index[time_idx]
        valid_hit = hits[:, time_idx] & ~packed.red_light[time_idx][None]
        valid_hit &= ~torch.gather(dynamic_ignored, 1, token_at_t[None].expand(g, -1))
        centroid_t = packed.centroids[time_idx][None].expand(g, -1, -1)
        state_t = states[:, time_idx, None, :3].expand(-1, centroid_t.shape[1], -1)
        behind_t = _relative_angle(state_t, centroid_t) > torch.deg2rad(
            torch.tensor(150.0, device=states.device))
        condition = (packed.stopped[token_at_t][None] | front_hits[:, time_idx] |
                     ((area_bad[:, time_idx, None] & ~behind_t) & ~front_hits[:, time_idx]))
        fault = valid_hit & (speeds[:, time_idx, None] > 5e-2) & condition
        severity = torch.where(packed.is_agent[token_at_t],
                               torch.ones_like(token_at_t, dtype=torch.float64),
                               torch.full_like(token_at_t, .5, dtype=torch.float64))
        fault_severity[:, time_idx] = fault.to(torch.float64) * severity[None]
        non_fault = valid_hit & ~fault
        if non_fault.any():
            dynamic_ignored.scatter_(1, token_at_t[None].expand(g, -1),
                                     torch.gather(dynamic_ignored, 1, token_at_t[None].expand(g, -1)) |
                                     non_fault)

    future = torch.arange(0, int(future_window * 10), 3, device=states.device)
    eval_steps = t - int(future.max())
    base = torch.arange(eval_steps, device=states.device)[:, None].expand(-1, len(future)).reshape(-1)
    offsets = future[None].expand(eval_steps, -1).reshape(-1)
    current = base + offsets
    shift = torch.stack((states[:, base, 2].cos() * speeds[:, base],
                         states[:, base, 2].sin() * speeds[:, base]), -1) * (offsets[None, :, None] * interval)
    projected = ego_poly[:, base] + shift[:, :, None]
    projected_packed = PackedObservation(
        packed.vertices[current], packed.centroids[current], packed.vertex_valid[current], packed.object_valid[current],
        packed.token_index[current], packed.red_light[current], packed.is_agent, packed.stopped,
        packed.heading, packed.initially_ignored)
    if projected_hits is None:
        projected_hits = polygon_intersections(projected, projected_packed)
    eligible = projected_hits & ~projected_packed.red_light[None]
    eligible &= speeds[:, base, None] >= stopped_speed
    eligible &= ~packed.initially_ignored[projected_packed.token_index][None]
    first, valid = _first_event_per_token(eligible, projected_packed)
    e, o = projected.shape[1], packed.vertices.shape[1]
    ei, oj = first // o, first % o
    ei_safe, oj_safe = ei.clamp_max(e-1), oj.clamp_max(o-1)
    base_event = base[ei_safe]
    current_event = current[ei_safe]
    centroid = packed.centroids[current_event, oj_safe]
    event_state = states[batch, base_event]
    angle = _relative_angle(event_state[..., :3], centroid)
    ahead = angle < torch.deg2rad(torch.tensor(30.0, device=states.device))
    behind = angle > torch.deg2rad(torch.tensor(150.0, device=states.device))
    bad = area_bad[batch, base_event] | areas.in_intersection[batch, base_event]
    violation = valid & (ahead | (bad & ~behind))
    ttc = (~violation.any(1)).to(torch.float64)
    ttc_time = torch.where(violation, base_event.to(torch.float64), torch.inf).min(1).values
    return nc, tlc, ttc, collision_time, ttc_time, fault_severity


def _ttc_projected_geometry(states: torch.Tensor, coords: torch.Tensor,
                            packed: PackedObservation, interval: float,
                            future_window: float) -> Tuple[torch.Tensor, PackedObservation]:
    speeds = torch.linalg.vector_norm(states[..., 3:5], dim=-1)
    future = torch.arange(0, int(future_window * 10), 3, device=states.device)
    eval_steps = states.shape[1] - int(future.max())
    base = torch.arange(eval_steps, device=states.device)[:, None].expand(-1, len(future)).reshape(-1)
    offsets = future[None].expand(eval_steps, -1).reshape(-1)
    current = base + offsets
    shift = torch.stack((states[:, base, 2].cos() * speeds[:, base],
                         states[:, base, 2].sin() * speeds[:, base]), -1) * \
            (offsets[None, :, None] * interval)
    projected = coords[..., :4, :][:, base] + shift[:, :, None]
    projected_packed = PackedObservation(
        packed.vertices[current], packed.centroids[current], packed.vertex_valid[current],
        # Red-light lane polygons participate in TLC at the current ego pose, but the official
        # TTC path explicitly excludes them.  Masking them before projected intersections avoids
        # evaluating hundreds of lane-polygon edges only to discard those hits below.
        packed.object_valid[current] & ~packed.red_light[current],
        packed.token_index[current], packed.red_light[current],
        packed.is_agent, packed.stopped, packed.heading, packed.initially_ignored)
    return projected, projected_packed


def progress_on_centerline(coords: torch.Tensor, centerline) -> torch.Tensor:
    xy = torch.as_tensor(np.asarray(centerline.linestring.coords, np.float64),
                         dtype=torch.float64, device=coords.device)
    a, b = xy[:-1], xy[1:]
    ab = b - a
    length = torch.linalg.vector_norm(ab, dim=-1)
    cumulative = torch.cat((torch.zeros(1, dtype=torch.float64, device=coords.device),
                            length.cumsum(0)))
    denom = (ab * ab).sum(-1).clamp_min(torch.finfo(torch.float64).tiny)
    points = torch.stack((coords[:, 0, 4], coords[:, -1, 4]), dim=1)
    delta = points[:, :, None] - a
    u = ((delta * ab).sum(-1) / denom).clamp(0, 1)
    projection = a + u[..., None] * ab
    distance2 = ((points[:, :, None] - projection) ** 2).sum(-1)
    seg = distance2.argmin(-1)
    along = cumulative[seg] + u.gather(-1, seg[..., None]).squeeze(-1) * length[seg]
    return (along[:, 1] - along[:, 0]).clamp_min(0)


def progress_on_centerlines_batch(coords: Sequence[torch.Tensor], centerlines: Sequence) -> List[torch.Tensor]:
    """Project all scene proposals in one padded CUDA operation."""
    if not coords:
        return []
    device = coords[0].device
    def coordinates(centerline):
        return np.asarray(centerline if isinstance(centerline, np.ndarray)
                          else centerline.linestring.coords, np.float64)
    centerline_xy = [coordinates(centerline) for centerline in centerlines]
    segment_counts = [len(xy) - 1 for xy in centerline_xy]
    max_segments = max(segment_counts)
    batch = len(coords)
    a = torch.zeros((batch, max_segments, 2), dtype=torch.float64, device=device)
    b = torch.zeros_like(a)
    valid = torch.zeros((batch, max_segments), dtype=torch.bool, device=device)
    for i, (host_xy, count) in enumerate(zip(centerline_xy, segment_counts)):
        xy = torch.as_tensor(host_xy, dtype=torch.float64, device=device)
        a[i, :count], b[i, :count], valid[i, :count] = xy[:-1], xy[1:], True
    ab = b - a
    length = torch.linalg.vector_norm(ab, dim=-1)
    cumulative = torch.cat((torch.zeros((batch, 1), dtype=torch.float64, device=device),
                            length.cumsum(-1)), dim=-1)
    denom = (ab * ab).sum(-1).clamp_min(torch.finfo(torch.float64).tiny)
    counts = [item.shape[0] for item in coords]
    max_proposals = max(counts)
    points = torch.zeros((batch, max_proposals, 2, 2), dtype=torch.float64, device=device)
    for i, item in enumerate(coords):
        points[i, :item.shape[0]] = torch.stack((item[:, 0, 4], item[:, -1, 4]), dim=1)
    delta = points[..., None, :] - a[:, None, None]
    u = ((delta * ab[:, None, None]).sum(-1) / denom[:, None, None]).clamp(0, 1)
    projection = a[:, None, None] + u[..., None] * ab[:, None, None]
    distance2 = ((points[..., None, :] - projection) ** 2).sum(-1)
    distance2 = distance2.masked_fill(~valid[:, None, None], torch.inf)
    seg = distance2.argmin(-1)
    along = (cumulative[:, None, :].expand(-1, max_proposals, -1).gather(2, seg) +
             u.gather(-1, seg[..., None]).squeeze(-1) *
             length[:, None, :].expand(-1, max_proposals, -1).gather(2, seg))
    progress = (along[..., 1] - along[..., 0]).clamp_min(0)
    return [progress[i, :count] for i, count in enumerate(counts)]


@lru_cache(maxsize=64)
def _savgol_matrix_numpy(n: int, window: int, poly: int, deriv: int,
                         delta: float) -> np.ndarray:
    """Build each SciPy filter operator once while preserving its exact coefficients."""
    eye = np.eye(n, dtype=np.float64)
    # Rows contain filtered basis vectors, so y @ matrix reproduces scipy's axis=-1 filter.
    matrix = savgol_filter(eye, min(window, n), polyorder=poly, deriv=deriv,
                           delta=delta, axis=-1, mode="interp")
    matrix.setflags(write=False)
    return matrix


_SAVGOL_DEVICE_CACHE = {}


def _savgol_matrix(n: int, window: int, poly: int, deriv: int = 0,
                   delta: float = 1.0, device=None) -> torch.Tensor:
    resolved = torch.device(device) if device is not None else torch.device("cpu")
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    key = (n, window, poly, deriv, float(delta), str(resolved))
    matrix = _SAVGOL_DEVICE_CACHE.get(key)
    if matrix is None:
        host = _savgol_matrix_numpy(n, window, poly, deriv, float(delta))
        matrix = torch.tensor(host, dtype=torch.float64, device=resolved)
        _SAVGOL_DEVICE_CACHE[key] = matrix
    return matrix


def _filtered(values: torch.Tensor, window: int, poly: int, deriv: int = 0,
              delta: float = 1.0) -> torch.Tensor:
    return values @ _savgol_matrix(values.shape[-1], window, poly, deriv, delta, values.device)


def _history_comfort_from_padded(padded: torch.Tensor) -> torch.Tensor:
    vehicle = get_pacifica_parameters()
    accel = padded[..., 5:7].clone()
    # Literal port of state_array_to_center_state_array/get_acceleration_shifted.
    accel[..., 0] += vehicle.rear_axle_to_center * padded[..., 9].square()
    accel[..., 0] += vehicle.rear_axle_to_center * padded[..., 10]
    ax = torch.round(_filtered(accel[..., 0], 8, 2) * 1e8) / 1e8
    ay = torch.round(_filtered(accel[..., 1], 8, 2) * 1e8) / 1e8
    amag = torch.round(_filtered(torch.linalg.vector_norm(padded[..., 5:7], dim=-1), 8, 2) * 1e8) / 1e8
    jerk = torch.round(_filtered(amag, 15, 2, 1, 0.1) * 1e8) / 1e8
    lon_jerk = torch.round(_filtered(ax, 15, 2, 1, 0.1) * 1e8) / 1e8
    heading = padded[..., 2]
    diff = torch.diff(heading, dim=-1)
    adjust = torch.zeros_like(heading)
    adjust[..., 1:] = torch.cumsum(torch.round(diff / (2 * torch.pi)), dim=-1)
    unwrapped = heading - 2 * torch.pi * adjust
    # Literal NAVSIM behavior: _extract_ego_yaw_rate's window_length argument is not forwarded to
    # _approximate_derivatives, whose default window is 5.
    yaw_rate = torch.round(_filtered(unwrapped, 5, 2, 1, 0.1) * 1e8) / 1e8
    yaw_acc = torch.round(_filtered(unwrapped, 5, 3, 2, 0.1) * 1e8) / 1e8
    checks = ((ax > -4.05) & (ax < 2.40)).all(-1)
    checks &= ((ay > -4.89) & (ay < 4.89)).all(-1)
    checks &= ((jerk > -8.37) & (jerk < 8.37)).all(-1)
    checks &= ((lon_jerk > -4.13) & (lon_jerk < 4.13)).all(-1)
    checks &= ((yaw_acc > -1.93) & (yaw_acc < 1.93)).all(-1)
    checks &= ((yaw_rate > -0.95) & (yaw_rate < 0.95)).all(-1)
    return checks.to(torch.float64)


def history_comfort(states: torch.Tensor, history_states: Optional[np.ndarray]) -> torch.Tensor:
    g = states.shape[0]
    if history_states is None:
        return torch.ones(g, dtype=torch.float64, device=states.device)
    history = torch.as_tensor(history_states, dtype=torch.float64, device=states.device)
    padded = torch.cat((history[None].expand(g, -1, -1), states), dim=1)
    return _history_comfort_from_padded(padded)


def history_comfort_batch(states: Sequence[torch.Tensor],
                          histories: Sequence[Optional[np.ndarray]]) -> List[torch.Tensor]:
    """Evaluate equal-length scene histories together and retain support for missing histories."""
    output: List[Optional[torch.Tensor]] = [None] * len(states)
    groups = {}
    for i, (scene, history) in enumerate(zip(states, histories)):
        if history is None:
            output[i] = torch.ones(scene.shape[0], dtype=torch.float64, device=scene.device)
        else:
            groups.setdefault((scene.shape[1], len(history)), []).append(i)
    for indices in groups.values():
        padded, counts = [], []
        for i in indices:
            history = torch.as_tensor(histories[i], dtype=torch.float64, device=states[i].device)
            counts.append(states[i].shape[0])
            padded.append(torch.cat((history[None].expand(states[i].shape[0], -1, -1), states[i]), dim=1))
        scored = _history_comfort_from_padded(torch.cat(padded, dim=0))
        for i, value in zip(indices, scored.split(counts)):
            output[i] = value
    return output  # type: ignore[return-value]


def _extended_comfort_features(states: torch.Tensor, interval: float) -> Tuple[torch.Tensor, ...]:
    """Exact Torch port of ``pdm_comfort_metrics.extract_features``."""
    acceleration = torch.linalg.vector_norm(states[..., 5:7], dim=-1)
    acceleration = torch.round(_filtered(acceleration, 8, 2) * 1e8) / 1e8
    jerk = torch.round(_filtered(acceleration, 15, 2, 1, interval) * 1e8) / 1e8
    heading = states[..., 2]
    diff = torch.diff(heading, dim=-1)
    adjust = torch.zeros_like(heading)
    adjust[..., 1:] = torch.cumsum(torch.round(diff / (2 * torch.pi)), dim=-1)
    unwrapped = heading - 2 * torch.pi * adjust
    # NAVSIM's yaw helper leaves _approximate_derivatives at its default five-point window.
    yaw_rate = torch.round(_filtered(unwrapped, 5, 2, 1, interval) * 1e8) / 1e8
    # Extended comfort's extract_features uses the yaw helper's default poly_order=2.  This differs
    # from the single-frame comfort check above, which explicitly requests poly_order=3.
    yaw_accel = torch.round(_filtered(unwrapped, 5, 2, 2, interval) * 1e8) / 1e8
    return acceleration, jerk, yaw_rate, yaw_accel


def two_frame_extended_comfort_gpu(current: torch.Tensor, previous: torch.Tensor,
                                   interval: float = 0.1) -> torch.Tensor:
    """Calculate NAVSIM two-frame extended comfort for aligned state windows on CUDA."""
    if current.shape != previous.shape or current.ndim != 3:
        raise ValueError(f"expected equal [N,T,11] arrays, got {current.shape} and {previous.shape}")
    now_features = _extended_comfort_features(current.to(torch.float64), interval)
    prev_features = _extended_comfort_features(previous.to(torch.float64), interval)
    rms = [torch.sqrt(torch.mean((now - prev).square(), dim=-1))
           for now, prev in zip(now_features, prev_features)]
    return ((rms[0] <= 0.7) & (rms[1] <= 0.5) &
            (rms[2] <= 0.1) & (rms[3] <= 0.1)).to(torch.float64)


def adjacent_extended_comfort_gpu(states: Sequence[Union[np.ndarray, torch.Tensor]],
                                  current_indices: Sequence[int],
                                  previous_indices: Sequence[int],
                                  overlaps: Sequence[int], device: torch.device | str = "cuda",
                                  interval: float = 0.1) -> torch.Tensor:
    """Batch all adjacent-frame EC pairs, grouping only by overlap/window length."""
    if not (len(current_indices) == len(previous_indices) == len(overlaps)):
        raise ValueError("adjacent-frame index arrays must have equal length")
    output = torch.empty(len(overlaps), dtype=torch.float64, device=device)
    groups = {}
    for pair_idx, overlap in enumerate(overlaps):
        groups.setdefault(int(overlap), []).append(pair_idx)
    for overlap, pair_indices in groups.items():
        if overlap < 1:
            raise ValueError(f"invalid adjacent-frame overlap {overlap}")
        current = torch.stack([
            torch.as_tensor(states[current_indices[i]], dtype=torch.float64, device=device)[:-overlap]
            for i in pair_indices])
        previous = torch.stack([
            torch.as_tensor(states[previous_indices[i]], dtype=torch.float64, device=device)[overlap:]
            for i in pair_indices])
        output[torch.as_tensor(pair_indices, dtype=torch.long, device=device)] = \
            two_frame_extended_comfort_gpu(current, previous, interval)
    return output


def extract_history_states(past_trajectory) -> Optional[np.ndarray]:
    if past_trajectory is None:
        return None
    from nuplan.common.actor_state.state_representation import TimePoint
    start, end = past_trajectory.start_time.time_us, past_trajectory.end_time.time_us
    times = np.arange(start, end, int(0.1 * 1e6), dtype=np.int64)
    points = [TimePoint(int(x)) for x in times[:-1]]
    return ego_states_to_state_array(past_trajectory.get_state_at_times(points))


def aggregate_gpu(multi: torch.Tensor, weighted: torch.Tensor, progress_raw: torch.Tensor,
                  weights: torch.Tensor, progress_threshold: float = 5.0) -> torch.Tensor:
    gate = multi.prod(dim=0)
    masked = progress_raw * gate
    norm = masked.max()
    progress = torch.where(norm > progress_threshold,
                           (progress_raw / norm).clamp(0, 1), torch.ones_like(progress_raw))
    weighted = weighted.clone(); weighted[0] = progress
    keep = torch.ones(len(weights), dtype=torch.bool, device=weights.device); keep[4] = False
    return gate * (weighted[keep] * weights[keep, None]).sum(0) / weights[keep].sum()


def score_scene_full_gpu(states: torch.Tensor, metric_cache, config,
                         map_metrics: Optional[GPUPDMMapMetrics] = None,
                         human_proposal_index: Optional[int] = None,
                         progress_result: Optional[torch.Tensor] = None,
                         comfort_result: Optional[torch.Tensor] = None,
                         packed_result: Optional[PackedObservation] = None,
                         collision_hits: Optional[torch.Tensor] = None,
                         projected_hits: Optional[torch.Tensor] = None) -> TorchPDMResult:
    """Score one scene end to end after its simulated states are resident on CUDA."""
    states = states.to(dtype=torch.float64)
    coords = state_array_to_coords_torch(states)
    maps = map_metrics or score_map_metrics(states, metric_cache,
        interval_length=0.1,
        driving_direction_horizon=config.driving_direction_horizon,
        ddc_compliance_threshold=config.driving_direction_compliance_threshold,
        ddc_violation_threshold=config.driving_direction_violation_threshold,
        lane_deviation_limit=config.lane_keeping_deviation_limit,
        lane_horizon_window=config.lane_keeping_horizon_window)
    packed = packed_result or pack_observation(metric_cache.observation, states.shape[1], states.device)
    if packed_result is None:
        packed = mark_initial_ego_intersections(packed, coords[0, 0, :4])
    nc, tlc, ttc, collision_time, ttc_time, fault_severity = collision_tlc_ttc(
        states, coords, maps, packed, 0.1, config.stopped_speed_threshold,
        config.future_collision_horizon_window, collision_hits, projected_hits)
    progress = (progress_result if progress_result is not None else
                progress_on_centerline(coords, metric_cache.centerline))
    history = (comfort_result if comfort_result is not None else
               history_comfort(states, extract_history_states(metric_cache.past_human_trajectory)))
    multi = torch.stack((nc, maps.drivable_area_compliance, tlc,
                         maps.driving_direction_compliance))
    weighted = torch.stack((torch.zeros_like(progress), ttc, maps.lane_keeping,
                            history, torch.zeros_like(progress)))
    weights = torch.as_tensor(config.weighted_metrics_array, dtype=torch.float64,
                              device=states.device)
    # Install normalized progress in the public metric array.
    gate = multi.prod(0); norm = (progress * gate).max()
    weighted[0] = torch.where(norm > config.progress_distance_threshold,
                              (progress / norm).clamp(0, 1), torch.ones_like(progress))
    keep = torch.ones(len(weights), dtype=torch.bool, device=weights.device); keep[4] = False
    scores = multi.prod(0) * (weighted[keep] * weights[keep, None]).sum(0) / weights[keep].sum()
    if config.human_penalty_filter and human_proposal_index is not None:
        if not 0 <= human_proposal_index < states.shape[0]:
            raise IndexError("human_proposal_index outside proposal batch")
        multi = torch.where((multi[:, human_proposal_index] == 0)[:, None],
                            torch.ones_like(multi), multi)
        # The official evaluator scores the human in a separate one-proposal call without past
        # history. Its normalized progress and history comfort therefore cannot trigger the
        # penalty filter; EC is attached only after adjacent-frame aggregation.
        human_weighted = weighted[:, human_proposal_index].clone()
        human_weighted[0] = 1.0
        human_weighted[3:] = 1.0
        weighted = torch.where((human_weighted == 0)[:, None],
                               torch.ones_like(weighted), weighted)
        scores = multi.prod(0) * (weighted[keep] * weights[keep, None]).sum(0) / weights[keep].sum()
    return TorchPDMResult(multi, weighted, progress, collision_time, ttc_time, scores,
                          maps.non_drivable_area, coords, fault_severity)


def score_scenes_full_gpu(states: Sequence[torch.Tensor], metric_caches: Sequence,
                          config, scene_batch_size: int = 16,
                          human_proposal_indices: Optional[Sequence[Optional[int]]] = None,
                          parallel_streams: int = 1,
                          ) -> List[TorchPDMResult]:
    """Score several CUDA-resident scenes, sharing the expensive map geometry kernels."""
    if len(states) != len(metric_caches):
        raise ValueError("states and metric_caches must have equal length")
    if human_proposal_indices is None:
        human_proposal_indices = [None] * len(states)
    if len(human_proposal_indices) != len(states):
        raise ValueError("human_proposal_indices and states must have equal length")
    profile = os.environ.get("GPU_PDM_PROFILE") == "1"
    profile_times = []
    profile_last = time.perf_counter()
    def profile_mark(name):
        nonlocal profile_last
        if profile:
            torch.cuda.synchronize(states[0].device)
            now = time.perf_counter()
            profile_times.append((name, now - profile_last))
            profile_last = now
    maps = score_map_metrics_batch(states, metric_caches, scene_batch_size=scene_batch_size)
    profile_mark("map")
    coords = [state_array_to_coords_torch(scene.to(dtype=torch.float64)) for scene in states]
    progress = progress_on_centerlines_batch(coords, [cache.centerline for cache in metric_caches])
    histories = [(cache.packed_history_states if hasattr(cache, "packed_history_states") else
                  extract_history_states(cache.past_human_trajectory)) for cache in metric_caches]
    comfort = history_comfort_batch(states, histories)
    packed = [mark_initial_ego_intersections(
        (packed_observation_to(cache.packed_observation, scene.device)
         if hasattr(cache, "packed_observation") else
         pack_observation(cache.observation, scene.shape[1], scene.device)), coord[0, 0, :4])
        for scene, coord, cache in zip(states, coords, metric_caches)]
    profile_mark("progress_comfort_pack")
    collision_hits = []
    for lo in range(0, len(states), scene_batch_size):
        hi = min(lo + scene_batch_size, len(states))
        collision_hits.extend(polygon_intersections_batch(
            [coord[..., :4, :] for coord in coords[lo:hi]], packed[lo:hi]))
    profile_mark("collision_geometry")
    projected = [_ttc_projected_geometry(scene, coord, item, 0.1,
                 config.future_collision_horizon_window)
                 for scene, coord, item in zip(states, coords, packed)]
    projected_hits = []
    for lo in range(0, len(states), scene_batch_size):
        hi = min(lo + scene_batch_size, len(states))
        projected_hits.extend(polygon_intersections_batch(
            [item[0] for item in projected[lo:hi]], [item[1] for item in projected[lo:hi]]))
    profile_mark("ttc_geometry")
    if parallel_streams <= 1 or not states or states[0].device.type != "cuda":
        output = [score_scene_full_gpu(scene, cache, config, map_result, human_idx, progress_result,
                                     comfort_result, packed_result, hit_result, projected_hit_result)
                for scene, cache, map_result, human_idx, progress_result, comfort_result,
                    packed_result, hit_result, projected_hit_result in
                zip(states, metric_caches, maps, human_proposal_indices, progress, comfort,
                    packed, collision_hits, projected_hits)]
        profile_mark("reductions")
        if profile:
            print("GPU_PDM_PROFILE " + " ".join(f"{name}={seconds:.4f}s"
                  for name, seconds in profile_times), flush=True)
        return output
    # These metric tensors are small.  Several CUDA streams avoid serializing thousands of small
    # geometry/reduction kernels while bounding live scene memory.
    origin = torch.cuda.current_stream(states[0].device)
    output: List[TorchPDMResult] = []
    for lo in range(0, len(states), parallel_streams):
        hi = min(lo + parallel_streams, len(states))
        streams = [torch.cuda.Stream(device=states[0].device) for _ in range(hi - lo)]
        group = []
        for offset, stream in enumerate(streams):
            i = lo + offset
            stream.wait_stream(origin)
            with torch.cuda.stream(stream):
                group.append(score_scene_full_gpu(states[i], metric_caches[i], config,
                                                   maps[i], human_proposal_indices[i], progress[i], comfort[i],
                                                   packed[i], collision_hits[i], projected_hits[i]))
        for stream in streams:
            origin.wait_stream(stream)
        output.extend(group)
    profile_mark("reductions")
    if profile:
        print("GPU_PDM_PROFILE " + " ".join(f"{name}={seconds:.4f}s"
              for name, seconds in profile_times), flush=True)
    return output


def apply_human_filter_and_aggregate_gpu(candidate_multi: torch.Tensor,
                                         candidate_weighted: torch.Tensor,
                                         human_multi: torch.Tensor,
                                         human_weighted: torch.Tensor,
                                         weights: torch.Tensor) -> torch.Tensor:
    """Corrected EPDMS aggregation entirely on CUDA."""
    multi = torch.where(human_multi == 0, torch.ones_like(candidate_multi), candidate_multi)
    weighted = torch.where(human_weighted == 0, torch.ones_like(candidate_weighted), candidate_weighted)
    keep = torch.ones(len(weights), dtype=torch.bool, device=weights.device); keep[4] = False
    return multi.prod(0) * (weighted[keep] * weights[keep, None]).sum(0) / weights[keep].sum()
