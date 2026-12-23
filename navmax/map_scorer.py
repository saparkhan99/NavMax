"""Parity-first CUDA implementation of NAVSIM's map-derived PDM metrics.

This module deliberately consumes the *simulated* 41-state trajectories produced by the
reference PDM simulator.  It accelerates the scorer without changing simulation.  Polygon rings
come directly from the metric cache; there is no rasterisation, SDF, or learned approximation.

The first supported metrics are DAC, DDC, and LK.  Together they exercise the shared `_ego_areas`
logic that dominates the Shapely path in :class:`PDMScorer`.  The CPU scorer remains the semantic
reference and `tools/validate/validate_map_metrics.py` is the required parity gate.
"""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex, MultiMetricIndex, WeightedMetricIndex


@dataclass(frozen=True)
class GPUPDMMapMetrics:
    drivable_area_compliance: torch.Tensor
    driving_direction_compliance: torch.Tensor
    lane_keeping: torch.Tensor
    multiple_lanes: torch.Tensor
    non_drivable_area: torch.Tensor
    oncoming_traffic: torch.Tensor
    in_intersection: torch.Tensor


def _geometry_parts(geometry) -> Iterable:
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type == "MultiPolygon":
        yield from geometry.geoms
    else:
        raise TypeError(f"unsupported drivable-map geometry: {geometry.geom_type}")


def _ring_contains(points: torch.Tensor, coords: Sequence, boundary_eps: float) -> torch.Tensor:
    """Shapely-compatible strict containment for one closed linear ring.

    Uses even/odd ray crossing in float64.  Points on a boundary are explicitly excluded because
    `shapely.vectorized.contains`, used by PDMDrivableMap, is false on polygon boundaries.
    """
    ring = torch.as_tensor(np.asarray(coords, dtype=np.float64), device=points.device)
    if ring.shape[0] < 4:
        return torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    a, b = ring[:-1], ring[1:]
    px, py = points[:, 0:1], points[:, 1:2]
    ax, ay = a[:, 0], a[:, 1]
    bx, by = b[:, 0], b[:, 1]

    dx, dy = bx - ax, by - ay
    cross = (px - ax) * dy - (py - ay) * dx
    scale = torch.maximum(dx.abs(), dy.abs()).clamp_min(1.0)
    on_line = cross.abs() <= boundary_eps * scale
    within = ((px >= torch.minimum(ax, bx) - boundary_eps)
              & (px <= torch.maximum(ax, bx) + boundary_eps)
              & (py >= torch.minimum(ay, by) - boundary_eps)
              & (py <= torch.maximum(ay, by) + boundary_eps))
    on_boundary = (on_line & within).any(dim=1)

    crosses_y = (ay > py) != (by > py)
    x_intersection = ax + (py - ay) * dx / torch.where(
        dy == 0, torch.ones_like(dy), dy)
    inside = (crosses_y & (px < x_intersection)).sum(dim=1).remainder(2).bool()
    return inside & ~on_boundary


def points_in_map_polygons(
    points: torch.Tensor, drivable_area_map, boundary_eps: float = 1e-10, point_chunk: int = 512
) -> torch.Tensor:
    """Return `[num_points, num_polygons]` strict-containment flags on the input device.

    All polygon edges are packed into one tensor.  Chunking is over points only, so the hot path
    launches a fixed number of kernels rather than one group per Shapely polygon.
    """
    if points.dtype != torch.float64:
        points = points.to(torch.float64)
    starts, ends, edge_ring = [], [], []
    components: List[Tuple[int, int, Tuple[int, ...]]] = []
    ring_count = 0
    for polygon_idx, geometry in enumerate(drivable_area_map._geometries):
        for polygon in _geometry_parts(geometry):
            component_rings = []
            for coords in (polygon.exterior.coords, *(hole.coords for hole in polygon.interiors)):
                ring = np.asarray(coords, dtype=np.float64)
                starts.append(ring[:-1]); ends.append(ring[1:])
                edge_ring.append(np.full(len(ring) - 1, ring_count, dtype=np.int64))
                component_rings.append(ring_count); ring_count += 1
            components.append((polygon_idx, component_rings[0], tuple(component_rings[1:])))
    a = torch.as_tensor(np.concatenate(starts), dtype=torch.float64, device=points.device)
    b = torch.as_tensor(np.concatenate(ends), dtype=torch.float64, device=points.device)
    edge_ring_t = torch.as_tensor(np.concatenate(edge_ring), dtype=torch.int64, device=points.device)
    dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    scale = torch.maximum(dx.abs(), dy.abs()).clamp_min(1.0)
    num_polygons = len(drivable_area_map._geometries)
    outputs = []
    for lo in range(0, points.shape[0], point_chunk):
        p = points[lo:lo + point_chunk]
        px, py = p[:, 0:1], p[:, 1:2]
        cross = (px - a[:, 0]) * dy - (py - a[:, 1]) * dx
        within = ((px >= torch.minimum(a[:, 0], b[:, 0]) - boundary_eps)
                  & (px <= torch.maximum(a[:, 0], b[:, 0]) + boundary_eps)
                  & (py >= torch.minimum(a[:, 1], b[:, 1]) - boundary_eps)
                  & (py <= torch.maximum(a[:, 1], b[:, 1]) + boundary_eps))
        on_edge = (cross.abs() <= boundary_eps * scale) & within
        crosses_y = (a[:, 1] > py) != (b[:, 1] > py)
        x_intersection = a[:, 0] + (py - a[:, 1]) * dx / torch.where(
            dy == 0, torch.ones_like(dy), dy)
        crossings = (crosses_y & (px < x_intersection)).to(torch.int16)
        ring_index = edge_ring_t.unsqueeze(0).expand(len(p), -1)
        ring_crossings = torch.zeros((len(p), ring_count), dtype=torch.int16, device=points.device)
        ring_crossings.scatter_add_(1, ring_index, crossings)
        ring_boundary = torch.zeros((len(p), ring_count), dtype=torch.int16, device=points.device)
        ring_boundary.scatter_add_(1, ring_index, on_edge.to(torch.int16))
        ring_inside = ring_crossings.remainder(2).bool()
        ring_boundary = ring_boundary.bool()
        polygon_inside = torch.zeros((len(p), num_polygons), dtype=torch.bool, device=points.device)
        for polygon_idx, exterior, holes in components:
            component_inside = ring_inside[:, exterior] & ~ring_boundary[:, exterior]
            if holes:
                hole_idx = list(holes)
                component_inside &= ~ring_inside[:, hole_idx].any(dim=1)
                component_inside &= ~ring_boundary[:, hole_idx].any(dim=1)
            polygon_inside[:, polygon_idx] |= component_inside
        outputs.append(polygon_inside)
    return torch.cat(outputs, dim=0)


@dataclass(frozen=True)
class _PackedPolygonMap:
    starts: np.ndarray
    ends: np.ndarray
    edge_ring: np.ndarray
    ring_component: np.ndarray
    component_polygon: np.ndarray
    component_exterior_ring: np.ndarray
    ring_is_hole: np.ndarray
    num_rings: int
    num_components: int
    num_polygons: int


def _pack_polygon_map(drivable_area_map) -> _PackedPolygonMap:
    """Convert Shapely objects to flat immutable arrays once on the host."""
    starts, ends, edge_ring = [], [], []
    ring_component, component_polygon, component_exterior = [], [], []
    ring_is_hole = []
    ring_idx = component_idx = 0
    for polygon_idx, geometry in enumerate(drivable_area_map._geometries):
        for polygon in _geometry_parts(geometry):
            component_polygon.append(polygon_idx)
            component_exterior.append(ring_idx)
            rings = (polygon.exterior.coords, *(hole.coords for hole in polygon.interiors))
            for local_ring, coords in enumerate(rings):
                ring = np.asarray(coords, dtype=np.float64)
                starts.append(ring[:-1]); ends.append(ring[1:])
                edge_ring.append(np.full(len(ring) - 1, ring_idx, dtype=np.int64))
                ring_component.append(component_idx)
                ring_is_hole.append(local_ring != 0)
                ring_idx += 1
            component_idx += 1
    return _PackedPolygonMap(
        np.concatenate(starts), np.concatenate(ends), np.concatenate(edge_ring),
        np.asarray(ring_component, np.int64), np.asarray(component_polygon, np.int64),
        np.asarray(component_exterior, np.int64), np.asarray(ring_is_hole, bool),
        ring_idx, component_idx, len(drivable_area_map._geometries))


def points_in_map_polygons_batch(
    points: Sequence[torch.Tensor], drivable_maps: Sequence, boundary_eps: float = 1e-10,
    point_chunk: int = 256,
) -> List[torch.Tensor]:
    """Exact containment for several maps in shared CUDA kernels.

    Geometry is padded only inside this call.  The batch dimension therefore parallelizes scenes,
    while the point dimension parallelizes every candidate and timestep in each scene.
    """
    if len(points) != len(drivable_maps) or not points:
        if points or drivable_maps:
            raise ValueError("points and drivable_maps must have equal nonzero length")
        return []
    device = points[0].device
    packed = [getattr(m, "_gpu_packed_polygon_map", None) or _pack_polygon_map(m)
              for m in drivable_maps]
    batch, max_points = len(points), max(len(p) for p in points)
    max_edges = max(len(m.starts) for m in packed)
    max_rings = max(m.num_rings for m in packed)
    max_components = max(m.num_components for m in packed)
    max_polygons = max(m.num_polygons for m in packed)

    host_a = np.zeros((batch, max_edges, 2), np.float64)
    host_b = np.zeros_like(host_a)
    host_er = np.zeros((batch, max_edges), np.int64)
    host_ev = np.zeros((batch, max_edges), bool)
    host_rc = np.zeros((batch, max_rings), np.int64)
    host_rh = np.zeros((batch, max_rings), bool)
    host_rv = np.zeros((batch, max_rings), bool)
    host_cp = np.zeros((batch, max_components), np.int64)
    host_ce = np.zeros((batch, max_components), np.int64)
    host_cv = np.zeros((batch, max_components), bool)
    for i, m in enumerate(packed):
        ne, nr, nc = len(m.starts), m.num_rings, m.num_components
        host_a[i, :ne], host_b[i, :ne] = m.starts, m.ends
        host_er[i, :ne], host_ev[i, :ne] = m.edge_ring, True
        host_rc[i, :nr], host_rh[i, :nr], host_rv[i, :nr] = m.ring_component, m.ring_is_hole, True
        host_cp[i, :nc], host_ce[i, :nc], host_cv[i, :nc] = \
            m.component_polygon, m.component_exterior_ring, True
    def tensor(x, dtype=None):
        return torch.as_tensor(x, dtype=dtype, device=device)
    a, b = tensor(host_a), tensor(host_b)
    edge_ring, edge_valid = tensor(host_er), tensor(host_ev)
    ring_component, ring_hole, ring_valid = tensor(host_rc), tensor(host_rh), tensor(host_rv)
    component_polygon, component_exterior, component_valid = \
        tensor(host_cp), tensor(host_ce), tensor(host_cv)
    point_pad = torch.zeros((batch, max_points, 2), dtype=torch.float64, device=device)
    point_valid = torch.zeros((batch, max_points), dtype=torch.bool, device=device)
    for i, p in enumerate(points):
        point_pad[i, :len(p)] = p.to(torch.float64)
        point_valid[i, :len(p)] = True
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    scale = torch.maximum(dx.abs(), dy.abs()).clamp_min(1.0)
    all_outputs = []
    for lo in range(0, max_points, point_chunk):
        p = point_pad[:, lo:lo + point_chunk]
        px, py = p[..., 0, None], p[..., 1, None]
        cross = (px - a[:, None, :, 0]) * dy[:, None] - (py - a[:, None, :, 1]) * dx[:, None]
        within = ((px >= torch.minimum(a[..., 0], b[..., 0])[:, None] - boundary_eps)
                  & (px <= torch.maximum(a[..., 0], b[..., 0])[:, None] + boundary_eps)
                  & (py >= torch.minimum(a[..., 1], b[..., 1])[:, None] - boundary_eps)
                  & (py <= torch.maximum(a[..., 1], b[..., 1])[:, None] + boundary_eps))
        on_edge = (cross.abs() <= boundary_eps * scale[:, None]) & within & edge_valid[:, None]
        crosses_y = ((a[..., 1][:, None] > py) != (b[..., 1][:, None] > py)) & edge_valid[:, None]
        x_intersection = a[..., 0][:, None] + (py - a[..., 1][:, None]) * dx[:, None] / \
            torch.where(dy[:, None] == 0, torch.ones_like(dy[:, None]), dy[:, None])
        crossing = (crosses_y & (px < x_intersection)).to(torch.int16)
        ring_index = edge_ring[:, None].expand(-1, len(p[0]), -1)
        ring_cross = torch.zeros((batch, len(p[0]), max_rings), dtype=torch.int16, device=device)
        ring_bound = torch.zeros_like(ring_cross)
        ring_cross.scatter_add_(2, ring_index, crossing)
        ring_bound.scatter_add_(2, ring_index, on_edge.to(torch.int16))
        ring_inside = ring_cross.remainder(2).bool() & ~ring_bound.bool() & ring_valid[:, None]
        # A component is inside its exterior and outside every hole.  Scatter the hole flags to
        # components, then OR components belonging to the same original map polygon.
        exterior = torch.gather(ring_inside, 2, component_exterior[:, None].expand(-1, len(p[0]), -1))
        hole_hit = torch.zeros((batch, len(p[0]), max_components), dtype=torch.int16, device=device)
        hole_or_boundary = (ring_inside | ring_bound.bool()) & ring_hole[:, None] & ring_valid[:, None]
        hole_hit.scatter_add_(2, ring_component[:, None].expand(-1, len(p[0]), -1),
                              hole_or_boundary.to(torch.int16))
        component_inside = exterior & ~hole_hit.bool() & component_valid[:, None]
        polygon_count = torch.zeros((batch, len(p[0]), max_polygons), dtype=torch.int16, device=device)
        polygon_count.scatter_add_(2, component_polygon[:, None].expand(-1, len(p[0]), -1),
                                   component_inside.to(torch.int16))
        all_outputs.append(polygon_count.bool())
    merged = torch.cat(all_outputs, dim=1)
    return [merged[i, :len(points[i]), :packed[i].num_polygons] for i in range(batch)]


def state_array_to_coords_torch(states: torch.Tensor, vehicle_params=None) -> torch.Tensor:
    """Torch equivalent of NAVSIM `state_array_to_coords_array`, returning `[G,T,5,2]`."""
    if vehicle_params is not None:
        width, length, rear_axle_to_center = float(vehicle_params[0]), float(vehicle_params[1]), float(vehicle_params[2])
        half_length, half_width = length * 0.5, width * 0.5
    else:
        vehicle = get_pacifica_parameters()
        half_length, half_width, rear_axle_to_center = vehicle.half_length, vehicle.half_width, vehicle.rear_axle_to_center
    heading = states[..., 2]
    c, s = heading.cos(), heading.sin()
    center = states[..., :2] + rear_axle_to_center * torch.stack((c, s), dim=-1)

    def offset(lon: float, lat: float) -> torch.Tensor:
        return center + torch.stack((lon * c - lat * s, lon * s + lat * c), dim=-1)

    # BBCoordsIndex order: FL, RL, RR, FR, CENTER.
    return torch.stack(
        (offset(half_length, half_width),
         offset(-half_length, half_width),
         offset(-half_length, -half_width),
         offset(half_length, -half_width), center), dim=2)


def _indices(types: Sequence, wanted: Sequence) -> List[int]:
    wanted = set(wanted)
    return [i for i, value in enumerate(types) if value in wanted]


def _distance_to_polyline(points: torch.Tensor, coordinates: np.ndarray, chunk: int = 2048) -> torch.Tensor:
    """Exact Euclidean point-to-LineString distance, evaluated in bounded CUDA chunks."""
    xy = torch.as_tensor(np.asarray(coordinates, dtype=np.float64), device=points.device)
    a, b = xy[:-1], xy[1:]
    ab = b - a
    denom = (ab * ab).sum(-1).clamp_min(torch.finfo(torch.float64).tiny)
    result = []
    for lo in range(0, points.shape[0], chunk):
        p = points[lo:lo + chunk, None, :]
        u = ((p - a) * ab).sum(-1).div(denom).clamp(0.0, 1.0)
        projection = a + u[..., None] * ab
        result.append(torch.linalg.vector_norm(p - projection, dim=-1).min(dim=1).values)
    return torch.cat(result)


def score_map_metrics(
    states: torch.Tensor,
    metric_cache,
    interval_length: float = 0.1,
    driving_direction_horizon: float = 1.0,
    ddc_compliance_threshold: float = 2.0,
    ddc_violation_threshold: float = 6.0,
    lane_deviation_limit: float = 0.5,
    lane_horizon_window: float = 2.0,
    _precomputed_inside: Optional[torch.Tensor] = None,
) -> GPUPDMMapMetrics:
    """Compute DAC, DDC, and LK with the reference scorer's exact decision rules."""
    if states.ndim != 3 or states.shape[-1] != 11:
        raise ValueError(f"expected states [G,T,11], got {tuple(states.shape)}")
    states = states.to(dtype=torch.float64)
    coords = state_array_to_coords_torch(states)
    g, t, _, _ = coords.shape
    flat = coords.reshape(-1, 2)
    inside = (_precomputed_inside if _precomputed_inside is not None else
              points_in_map_polygons(flat, metric_cache.drivable_area_map)).reshape(g, t, 5, -1)
    if hasattr(metric_cache, "map_polygon_indices"):
        lane_idx = metric_cache.map_polygon_indices["lane"]
        drivable_idx = metric_cache.map_polygon_indices["drivable"]
        intersection_idx = metric_cache.map_polygon_indices["intersection"]
        on_route_idx = metric_cache.map_polygon_indices["on_route"]
    else:
        types = metric_cache.drivable_area_map.map_types
        tokens = metric_cache.drivable_area_map.tokens
        lane_idx = _indices(types, (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR))
        drivable_idx = _indices(types, (SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                                        SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA))
        intersection_idx = _indices(types, (SemanticMapLayer.INTERSECTION,))
        route_ids = set(metric_cache.route_lane_ids)
        on_route_idx = [i for i in lane_idx if tokens[i] in route_ids]

    corners = inside[:, :, :4]
    lane_corner_counts = corners[..., lane_idx].sum(dim=2) if lane_idx else torch.zeros(
        (g, t, 0), dtype=torch.int64, device=states.device)
    multiple = ((lane_corner_counts > 0).sum(dim=-1) > 1) & ((lane_corner_counts != 4).all(dim=-1))
    drivable_corner_covered = (corners[..., drivable_idx].sum(dim=-1) > 0).sum(dim=2)
    non_drivable = drivable_corner_covered < 4
    center_inside = inside[:, :, 4]
    oncoming = (center_inside[..., on_route_idx].sum(dim=-1) == 0) if on_route_idx else torch.ones(
        (g, t), dtype=torch.bool, device=states.device)
    in_intersection = (center_inside[..., intersection_idx].any(dim=-1) if intersection_idx else
                       torch.zeros((g, t), dtype=torch.bool, device=states.device))

    dac = (~non_drivable.any(dim=1)).to(torch.float64)

    center = coords[:, :, 4]
    distance = torch.zeros((g, t), dtype=torch.float64, device=states.device)
    distance[:, 1:] = torch.linalg.vector_norm(center[:, 1:] - center[:, :-1], dim=-1)
    oncoming_distance = torch.where(oncoming & ~in_intersection, distance, 0.0)
    horizon = int(driving_direction_horizon / interval_length)
    prefix = torch.cat((torch.zeros((g, 1), dtype=torch.float64, device=states.device),
                        oncoming_distance.cumsum(dim=1)), dim=1)
    indices = torch.arange(t, device=states.device)
    starts = (indices - horizon).clamp_min(0)
    rolling = prefix[:, indices + 1] - prefix[:, starts]
    maximum = rolling.max(dim=1).values
    ddc = torch.where(maximum < ddc_compliance_threshold, 1.0,
                      torch.where(maximum < ddc_violation_threshold, 0.5, 0.0))

    line = np.asarray(metric_cache.centerline if isinstance(metric_cache.centerline, np.ndarray)
                      else metric_cache.centerline.linestring.coords, dtype=np.float64)
    lateral = _distance_to_polyline(center.reshape(-1, 2), line).reshape(g, t)
    exceeds = lateral > lane_deviation_limit
    needed = int(np.ceil(lane_horizon_window / interval_length))
    consecutive = torch.zeros(g, dtype=torch.int64, device=states.device)
    failed = torch.zeros(g, dtype=torch.bool, device=states.device)
    # The CPU implementation `continue`s in intersections: it neither increments nor resets.
    for step in range(t):
        active = ~in_intersection[:, step]
        consecutive = torch.where(active & exceeds[:, step], consecutive + 1,
                                  torch.where(active, torch.zeros_like(consecutive), consecutive))
        failed |= consecutive >= needed
    lk = (~failed).to(torch.float64)

    return GPUPDMMapMetrics(dac, ddc, lk, multiple, non_drivable, oncoming, in_intersection)


def score_map_metrics_batch(
    states: Sequence[torch.Tensor], metric_caches: Sequence, num_streams: int = 4,
    scene_batch_size: int = 16,
) -> List[GPUPDMMapMetrics]:
    """Score many scenes in shared kernels, including every candidate and timestep."""
    if len(states) != len(metric_caches):
        raise ValueError("states and metric_caches must have equal length")
    if not states:
        return []
    outputs: List[GPUPDMMapMetrics] = []
    # Padding a whole split to its largest map wastes memory.  Microbatch scenes while retaining
    # the much larger candidate/time/edge parallel dimensions within every CUDA launch.
    for lo in range(0, len(states), scene_batch_size):
        scene_states = states[lo:lo + scene_batch_size]
        scene_caches = metric_caches[lo:lo + scene_batch_size]
        coords = [state_array_to_coords_torch(s.to(torch.float64)) for s in scene_states]
        flat = [c.reshape(-1, 2) for c in coords]
        inside = points_in_map_polygons_batch(flat, [c.drivable_area_map for c in scene_caches])
        outputs.extend(score_map_metrics(s, c, _precomputed_inside=contained)
                       for s, c, contained in zip(scene_states, scene_caches, inside))
    return outputs


class HybridGPUPDMScorer(PDMScorer):
    """Drop-in PDMScorer using CUDA for exact map predicates and their three metrics.

    NC, TLC, EP, TTC, and HC intentionally remain on the unmodified reference path.  This makes
    the class useful now while ensuring an unsupported GPU metric can never silently alter PDMS.
    """

    def __init__(self, *args, device: str = "cuda", **kwargs):
        super().__init__(*args, **kwargs)
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("HybridGPUPDMScorer requested CUDA but CUDA is unavailable")
        self._gpu_device = torch.device(device)
        self._gpu_map_result = None

    def _install_map_result(self, result: GPUPDMMapMetrics) -> None:
        """Copy one packed result to the exact NumPy slots used by the reference scorer."""
        self._gpu_map_result = result
        g, t = self._num_proposals, self.proposal_sampling.num_poses + 1
        packed = torch.cat((result.multiple_lanes.reshape(-1),
                            result.non_drivable_area.reshape(-1),
                            result.oncoming_traffic.reshape(-1),
                            result.drivable_area_compliance.reshape(-1),
                            result.driving_direction_compliance.reshape(-1),
                            result.lane_keeping.reshape(-1))).cpu().numpy()
        area_n = g * t
        self._gpu_multiple = packed[0:area_n].reshape(g, t).astype(bool)
        self._gpu_non_drivable = packed[area_n:2 * area_n].reshape(g, t).astype(bool)
        self._gpu_oncoming = packed[2 * area_n:3 * area_n].reshape(g, t).astype(bool)
        self._gpu_dac = packed[3 * area_n:3 * area_n + g]
        self._gpu_ddc = packed[3 * area_n + g:3 * area_n + 2 * g]
        self._gpu_lk = packed[3 * area_n + 2 * g:3 * area_n + 3 * g]
        self._ego_areas[..., EgoAreaIndex.MULTIPLE_LANES] = self._gpu_multiple
        self._ego_areas[..., EgoAreaIndex.NON_DRIVABLE_AREA] = self._gpu_non_drivable
        self._ego_areas[..., EgoAreaIndex.ONCOMING_TRAFFIC] = self._gpu_oncoming

    def _calculate_ego_area(self) -> None:
        states = torch.from_numpy(np.asarray(self._states)).to(self._gpu_device)
        # Build the minimal cache-like view expected by `score_map_metrics` without copying any
        # map objects. Keeping this adapter local avoids changing the public PDMScorer interface.
        class Inputs:
            pass
        inputs = Inputs()
        inputs.drivable_area_map = self._drivable_area_map
        inputs.route_lane_ids = self._route_lane_ids
        inputs.centerline = self._centerline
        result = score_map_metrics(
            states, inputs,
            interval_length=self.proposal_sampling.interval_length,
            driving_direction_horizon=self._config.driving_direction_horizon,
            ddc_compliance_threshold=self._config.driving_direction_compliance_threshold,
            ddc_violation_threshold=self._config.driving_direction_violation_threshold,
            lane_deviation_limit=self._config.lane_keeping_deviation_limit,
            lane_horizon_window=self._config.lane_keeping_horizon_window,
        )
        self._install_map_result(result)

    def _calculate_drivable_area_compliance(self) -> None:
        self._multi_metrics[MultiMetricIndex.DRIVABLE_AREA] = \
            self._gpu_dac

    def _calculate_driving_direction_compliance(self) -> None:
        self._multi_metrics[MultiMetricIndex.DRIVING_DIRECTION] = \
            self._gpu_ddc

    def _calculate_lane_keeping(self) -> None:
        self._weighted_metrics[WeightedMetricIndex.LANE_KEEPING] = \
            self._gpu_lk


def score_proposals_batch_hybrid(
    proposal_sampling, config, scene_arguments: Sequence[Tuple], device: str = "cuda",
    scene_batch_size: int = 16,
):
    """Run full reference scoring while batching exact map work across scenes.

    Each tuple has the positional arguments of ``PDMScorer.score_proposals``. Collision, traffic
    lights, progress, TTC, comfort, and final aggregation stay in NAVSIM's CPU implementation.
    """
    if not scene_arguments:
        return []
    tensors = [(args[0].to(device=device, dtype=torch.float64) if torch.is_tensor(args[0]) else
                torch.as_tensor(np.asarray(args[0]), device=device, dtype=torch.float64))
               for args in scene_arguments]

    class Inputs:
        pass
    caches = []
    for args in scene_arguments:
        x = Inputs()
        x.centerline, x.route_lane_ids, x.drivable_area_map = args[2], args[3], args[4]
        caches.append(x)
    maps = score_map_metrics_batch(tensors, caches, scene_batch_size=scene_batch_size)
    results = []
    for args, map_result in zip(scene_arguments, maps):
        scorer = HybridGPUPDMScorer(proposal_sampling, config, device=device)
        # Suppress the per-scene GPU path: install the batch result after reset, then call the
        # unchanged reference metric sequence explicitly.
        states, observation, centerline, route_ids, drivable_map = args[:5]
        if torch.is_tensor(states):
            states = states.detach().cpu().numpy()
        map_parameters = args[5] if len(args) > 5 else None
        tracks = args[6] if len(args) > 6 else None
        past = args[7] if len(args) > 7 else None
        if tracks is not None:
            observation.update_detections_tracks(detection_tracks=tracks)
        scorer._reset(states, observation, centerline, route_ids, drivable_map, past)
        scorer._install_map_result(map_result)
        scorer._calculate_no_at_fault_collision()
        scorer._calculate_drivable_area_compliance()
        scorer._calculate_traffic_light_compliance()
        scorer._calculate_driving_direction_compliance()
        scorer._calculate_progress()
        scorer._calculate_ttc()
        scorer._calculate_lane_keeping()
        scorer._calculate_history_comfort()
        scorer._gpu_pdm_scores = scorer._aggregate_pdm_scores()
        # Reuse the public method's result construction without recomputing by temporarily making
        # its map hook a no-op is fragile; return the scorer, whose arrays are the canonical output.
        results.append(scorer)
    return results
