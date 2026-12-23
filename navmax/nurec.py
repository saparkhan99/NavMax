"""GPU-accelerated NuRec / AlpaSim scoring rules for NavMax.

Implements the four NuRec/AlpaSim-specific extensions on top of vanilla NAVSIM v2.2:
1. Per-scene vehicle parameters (body dimensions & wheelbase from the recorded rig).
2. AlpaSim bumper-based at-fault collision (`_bumper_collision`), with exact
   Minkowski-sum rounded-rectangle intersection on GPU.
3. Road-edge drivable area compliance (`_road_edge_compliance`), with 3D road-level
   resolution (overpasses/decks) and nearby-lane containment rescue.
4. GT-path 4 m corridor progress (`_gt_progress`), with first-contact and lateral
   corridor cutoffs and 80% full-mark normalization.

Vanilla NAVSIM scenes carry ``nurec_data = None`` and bypass this module completely.

Performance architecture:
- `NuRecGPUData` pre-packs road edges, road surfaces, GT polylines (with extension),
  actor radii, compact box-only observations, and lane boundary edges once per scene
  on GPU (LRU-cached in `_nurec_gpu_cache`, eagerly populated by `ResidentReader`).
- Cross-scene batched scoring (`score_nurec_batch_gpu`) eliminates per-scene Python
  loops, `.item()` sync stalls, and 41-step Python height-tracking loops.
- Float64 Triton kernels accelerate box-box intersections (zero huge intermediates),
  road-edge AABB+distance screening, surface distance queries, and the 41-step level
  scan, with exact PyTorch fallbacks for CPU execution.
- Single-lane rounded-body containment is proven directly on GPU; Shapely is reserved
  exclusively for rare multi-lane-union or within-1e-6 boundary corner cases.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

def _triton_available() -> bool:
    import os
    import shutil
    cc = os.environ.get("CC")
    if cc and shutil.which(cc):
        return True
    if shutil.which("gcc") or shutil.which("cc") or shutil.which("clang"):
        return True
    # Check if Triton's host driver module is already compiled in its cache
    cache_dir = os.environ.get("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))
    if os.path.isdir(cache_dir):
        for root, _, files in os.walk(cache_dir):
            if any(f.startswith("cuda_utils") and f.endswith(".so") for f in files):
                return True
    return False


try:
    import triton
    import triton.language as tl
    _HAS_TRITON = _triton_available()
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

VEHICLE_CORNER_ROUNDNESS = 0.5
ROAD_EDGE_CONTACT_M = 1e-3
ROAD_EDGE_ELEVATION_GATE_M = 3.0
NEAR_SURFACE_FOR_LEVEL_M = 25.0
NEARBY_LANE_RADIUS_M = 6.0
GT_LATERAL_LIMIT_M = 4.0
GT_LONGITUDINAL_FREE_M = 4.0
PROGRESS_FULL_MARK_RATIO = 0.8

NUREC_CACHE_SIZE = 1024
_nurec_gpu_cache: "OrderedDict[Tuple[int, str], Tuple[object, NuRecGPUData]]" = OrderedDict()
_nurec_cache_lock = threading.Lock()
_ERODE_SIGN_CACHE: Dict[Tuple[torch.dtype, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _resolve_device(device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


@dataclass(frozen=True)
class NuRecSceneData:
    """Compact tensor-ready NuRec geometry extracted from a NuRec MetricCache."""

    # Packed road-edge polylines
    edge_coords: np.ndarray        # [E_pts, 2] float64
    edge_offsets: np.ndarray       # [E + 1] int64
    edge_z: np.ndarray             # [E_pts] float64 (NaN where profile missing)
    edge_has_profile: np.ndarray   # [E] bool
    # Packed road-surface polylines (for 3D overpass level resolution)
    surf_coords: np.ndarray        # [S_pts, 2] float64
    surf_offsets: np.ndarray       # [S + 1] int64
    surf_z: np.ndarray             # [S_pts] float64 (NaN where profile missing)
    surf_has_profile: np.ndarray   # [S] bool
    # Per-observation-token rounding radius (aligned with PackedObservation token_index [K])
    obs_actor_radius: np.ndarray   # [K] float64
    # GT recorded path in world coordinates [K_gt, 2] and final world heading
    gt_path: Optional[np.ndarray]
    gt_end_heading: Optional[float]


@dataclass
class NuRecGPUData:
    """Pre-packed GPU-resident NuRec scene geometry (built once per scene & device)."""

    device: torch.device
    ego_radius: float
    vehicle_params: Optional[Tuple[float, float, float, float]]

    # Road edges (flat segments)
    e_a: torch.Tensor              # [E, 2] float64
    e_b: torch.Tensor              # [E, 2] float64
    e_ab: torch.Tensor             # [E, 2] float64
    e_l2: torch.Tensor             # [E] float64
    e_za: torch.Tensor             # [E] float64
    e_zb: torch.Tensor             # [E] float64
    e_xmin: torch.Tensor           # [E] float64
    e_xmax: torch.Tensor           # [E] float64
    e_ymin: torch.Tensor           # [E] float64
    e_ymax: torch.Tensor           # [E] float64
    num_edge_segs: int
    needs_level_check: bool

    # Road surfaces (contiguous segments per surface polyline; empty if not needs_level_check)
    s_a: torch.Tensor              # [S, 2] float64
    s_b: torch.Tensor              # [S, 2] float64
    s_za: torch.Tensor             # [S] float64
    s_zb: torch.Tensor             # [S] float64
    surf_seg_starts: torch.Tensor  # [N_surf] int32
    surf_seg_ends: torch.Tensor    # [N_surf] int32
    num_surfs: int

    # Observation actor rounding radii + compact non-red-light box-only observation
    obs_actor_radius: torch.Tensor  # [K] float64
    box_vertices: torch.Tensor      # [T, O_box, 5, 2] float64
    box_valid: torch.Tensor         # [T, O_box] bool
    box_token_idx: torch.Tensor     # [T, O_box] int64
    has_non_box_non_red: bool
    obs_t: int
    obs_o_box: int

    # Pre-extended GT progress polyline
    has_gt: bool
    gt_a: torch.Tensor              # [S_gt, 2] float64
    gt_ab: torch.Tensor             # [S_gt, 2] float64
    gt_l2: torch.Tensor             # [S_gt] float64
    gt_len: torch.Tensor            # [S_gt] float64
    gt_cum: torch.Tensor            # [S_gt + 1] float64
    gt_total_len: float
    ext_a: torch.Tensor             # [S_ext, 2] float64
    ext_ab: torch.Tensor            # [S_ext, 2] float64
    ext_l2: torch.Tensor            # [S_ext] float64
    ext_len: torch.Tensor           # [S_ext] float64
    ext_cum: torch.Tensor           # [S_ext + 1] float64
    ext_total_len: float

    # Lane polygons for GPU 8-point & single-lane containment rescue
    lane_idx: torch.Tensor          # [L] int64
    lane_edge_a: torch.Tensor       # [E_l, 2] float64
    lane_edge_b: torch.Tensor       # [E_l, 2] float64
    lane_seg_starts: torch.Tensor   # [L] int64
    lane_seg_ends: torch.Tensor     # [L] int64
    # Lazy CPU Shapely cache (populated only if multi-lane union / boundary fallback triggers)
    shapely_lanes: Optional[Tuple[List[Polygon], np.ndarray]] = None
    shapely_prep_lanes: Optional[List] = None
    shapely_union_cache: Optional[Dict[Tuple[int, ...], object]] = None


def _pack_polylines(lines: Sequence, profiles: Optional[Sequence]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coords_list: List[np.ndarray] = []
    z_list: List[np.ndarray] = []
    offsets = [0]
    has_prof = []
    for i, line in enumerate(lines or ()):
        pts = np.asarray(line.coords, dtype=np.float64)[:, :2]
        if len(pts) < 2:
            continue
        coords_list.append(pts)
        offsets.append(offsets[-1] + len(pts))
        prof = profiles[i] if (profiles is not None and i < len(profiles)) else None
        if prof is not None and len(prof) == 2 and len(prof[0]) > 0:
            st_p, z_p = np.asarray(prof[0], dtype=np.float64), np.asarray(prof[1], dtype=np.float64)
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            z_v = np.interp(cum, st_p, z_p)
            z_list.append(z_v)
            has_prof.append(True)
        else:
            z_list.append(np.full(len(pts), np.nan, dtype=np.float64))
            has_prof.append(False)
    if coords_list:
        return (
            np.concatenate(coords_list, axis=0),
            np.asarray(offsets, dtype=np.int64),
            np.concatenate(z_list, axis=0),
            np.asarray(has_prof, dtype=bool),
        )
    return (
        np.zeros((0, 2), dtype=np.float64),
        np.zeros((1,), dtype=np.int64),
        np.zeros((0,), dtype=np.float64),
        np.zeros((0,), dtype=bool),
    )


def extract_vehicle_params(cache) -> Tuple[float, float, float, float]:
    """Return (width, length, rear_axle_to_center, wheel_base) from a MetricCache."""
    vp = cache.ego_state.car_footprint.vehicle_parameters
    return (
        float(vp.width),
        float(vp.length),
        float(vp.rear_axle_to_center),
        float(vp.wheel_base),
    )


def extract_nurec_scene_data(cache, horizon: int) -> Optional[NuRecSceneData]:
    """Extract NuRec road-edge, road-level, actor-radius, and GT-path data from a MetricCache.

    Returns None for vanilla NAVSIM metric caches (no ``road_edges`` attribute).
    """
    road_edges = getattr(cache, "road_edges", None)
    if road_edges is None:
        return None

    edge_coords, edge_offsets, edge_z, edge_has_prof = _pack_polylines(
        road_edges, getattr(cache, "road_edge_profiles", None)
    )
    surf_coords, surf_offsets, surf_z, surf_has_prof = _pack_polylines(
        getattr(cache, "road_surfaces", None), getattr(cache, "road_surface_profiles", None)
    )

    obs = cache.observation
    all_tokens = sorted(set(tok for t in range(horizon) for tok in obs[t].tokens))
    radii = []
    unique_objects = getattr(obs, "unique_objects", {})
    red_light_token = getattr(obs, "red_light_token", "red_light")
    for tok in all_tokens:
        if red_light_token in tok or tok not in unique_objects:
            radii.append(0.0)
        else:
            box = unique_objects[tok].box
            radii.append(VEHICLE_CORNER_ROUNDNESS * min(float(box.length), float(box.width)) / 2.0)

    gt_path = None
    gt_end_heading = None
    human_traj = getattr(cache, "human_trajectory", None)
    poses = getattr(human_traj, "poses", None)
    if poses is not None:
        rel = np.asarray(poses, dtype=np.float64)
        if rel.ndim == 2 and rel.shape[0] >= 1 and rel.shape[1] >= 2:
            origin = cache.ego_state.rear_axle
            c, s = np.cos(origin.heading), np.sin(origin.heading)
            world = np.stack(
                [origin.x + rel[:, 0] * c - rel[:, 1] * s, origin.y + rel[:, 0] * s + rel[:, 1] * c],
                axis=-1,
            )
            gt_path = np.vstack([[origin.x, origin.y], world])
            if rel.shape[1] >= 3:
                gt_end_heading = float(origin.heading + rel[-1, 2])

    return NuRecSceneData(
        edge_coords=edge_coords,
        edge_offsets=edge_offsets,
        edge_z=edge_z,
        edge_has_profile=edge_has_prof,
        surf_coords=surf_coords,
        surf_offsets=surf_offsets,
        surf_z=surf_z,
        surf_has_profile=surf_has_prof,
        obs_actor_radius=np.asarray(radii, dtype=np.float64),
        gt_path=gt_path,
        gt_end_heading=gt_end_heading,
    )


def _segments_numpy(coords: np.ndarray, offsets: np.ndarray, z: np.ndarray):
    """Unpack packed polylines into flat segment arrays + per-polyline segment ranges."""
    num_lines = max(0, len(offsets) - 1)
    if num_lines == 0 or len(coords) < 2:
        e2 = np.zeros((0, 2), dtype=np.float64)
        e1 = np.zeros((0,), dtype=np.float64)
        ei = np.zeros((0,), dtype=np.int32)
        return e2, e2, e1, e1, ei, ei, 0
    counts = np.diff(offsets)
    seg_counts = np.maximum(counts - 1, 0)
    total_segs = int(seg_counts.sum())
    if total_segs == 0:
        e2 = np.zeros((0, 2), dtype=np.float64)
        e1 = np.zeros((0,), dtype=np.float64)
        ei = np.zeros((num_lines,), dtype=np.int32)
        return e2, e2, e1, e1, ei, ei, num_lines
    is_end = np.zeros(len(coords), dtype=bool)
    non_empty = counts > 0
    is_end[offsets[1:][non_empty] - 1] = True
    idx = np.flatnonzero(~is_end)
    seg_ends = np.cumsum(seg_counts, dtype=np.int32)
    seg_starts = seg_ends - seg_counts.astype(np.int32)
    return coords[idx], coords[idx + 1], z[idx], z[idx + 1], seg_starts, seg_ends, num_lines


def _pack_box_observation(packed_obs, device: torch.device):
    """Unpack Ragged/Dense observation once into compact non-red-light 5-vertex boxes on `device`."""
    from navmax.full_scorer import RaggedPackedObservation

    if isinstance(packed_obs, RaggedPackedObservation):
        offs = packed_obs.vertex_offsets.cpu().numpy()       # [T, O+1]
        verts_flat = packed_obs.vertices.cpu().numpy()       # [V_tot, 2]
        obj_valid = packed_obs.object_valid.cpu().numpy()    # [T, O]
        red_light = packed_obs.red_light.cpu().numpy()       # [T, O]
        tok_idx = packed_obs.token_index.cpu().numpy()       # [T, O]
        lens = offs[:, 1:] - offs[:, :-1]
        nr_valid = obj_valid & (~red_light)
        is_box = nr_valid & (lens == 5)
        has_non_box = bool((nr_valid & (lens != 5)).any())
        T = obj_valid.shape[0]
        max_o_box = int(is_box.sum(axis=1).max()) if T > 0 else 0
        if max_o_box == 0:
            return (
                torch.zeros((T, 0, 5, 2), dtype=torch.float64, device=device),
                torch.zeros((T, 0), dtype=torch.bool, device=device),
                torch.zeros((T, 0), dtype=torch.int64, device=device),
                has_non_box,
            )
        box_v = np.zeros((T, max_o_box, 5, 2), dtype=np.float64)
        box_ok = np.zeros((T, max_o_box), dtype=bool)
        box_tok = np.zeros((T, max_o_box), dtype=np.int64)
        # Vectorized gather per timestep (T=41, fast in NumPy)
        for t in range(T):
            cols = np.flatnonzero(is_box[t])
            k = len(cols)
            if k == 0:
                continue
            starts = offs[t, cols]
            v_idx = starts[:, None] + np.arange(5, dtype=np.int64)[None, :]
            box_v[t, :k] = verts_flat[v_idx]
            box_ok[t, :k] = True
            box_tok[t, :k] = tok_idx[t, cols]
        return (
            torch.as_tensor(box_v, dtype=torch.float64, device=device),
            torch.as_tensor(box_ok, dtype=torch.bool, device=device),
            torch.as_tensor(box_tok, dtype=torch.int64, device=device),
            has_non_box,
        )
    else:
        # Dense PackedObservation
        vv = packed_obs.vertex_valid.cpu().numpy()
        verts = packed_obs.vertices.cpu().numpy()
        obj_valid = packed_obs.object_valid.cpu().numpy()
        red_light = packed_obs.red_light.cpu().numpy()
        tok_idx = packed_obs.token_index.cpu().numpy()
        lens = vv.sum(axis=-1)
        nr_valid = obj_valid & (~red_light)
        is_box = nr_valid & (lens == 5)
        has_non_box = bool((nr_valid & (lens != 5)).any())
        T = obj_valid.shape[0]
        max_o_box = int(is_box.sum(axis=1).max()) if T > 0 else 0
        if max_o_box == 0:
            return (
                torch.zeros((T, 0, 5, 2), dtype=torch.float64, device=device),
                torch.zeros((T, 0), dtype=torch.bool, device=device),
                torch.zeros((T, 0), dtype=torch.int64, device=device),
                has_non_box,
            )
        box_v = np.zeros((T, max_o_box, 5, 2), dtype=np.float64)
        box_ok = np.zeros((T, max_o_box), dtype=bool)
        box_tok = np.zeros((T, max_o_box), dtype=np.int64)
        for t in range(T):
            cols = np.flatnonzero(is_box[t])
            k = len(cols)
            if k == 0:
                continue
            box_v[t, :k] = verts[t, cols, :5]
            box_ok[t, :k] = True
            box_tok[t, :k] = tok_idx[t, cols]
        return (
            torch.as_tensor(box_v, dtype=torch.float64, device=device),
            torch.as_tensor(box_ok, dtype=torch.bool, device=device),
            torch.as_tensor(box_tok, dtype=torch.int64, device=device),
            has_non_box,
        )


def _pack_lane_edges(cache, device: torch.device):
    """Extract lane polygon boundary edges grouped by local lane index [0..L-1]."""
    lane_indices = list(cache.map_polygon_indices.get("lane", ()))
    L = len(lane_indices)
    if L == 0:
        return (
            torch.zeros((0,), dtype=torch.int64, device=device),
            torch.zeros((0, 2), dtype=torch.float64, device=device),
            torch.zeros((0, 2), dtype=torch.float64, device=device),
            torch.zeros((0,), dtype=torch.int64, device=device),
            torch.zeros((0,), dtype=torch.int64, device=device),
        )
    pm = cache.drivable_area_map._gpu_packed_polygon_map
    if len(pm.edge_ring) == 0:
        return (
            torch.as_tensor(lane_indices, dtype=torch.int64, device=device),
            torch.zeros((0, 2), dtype=torch.float64, device=device),
            torch.zeros((0, 2), dtype=torch.float64, device=device),
            torch.zeros((L,), dtype=torch.int64, device=device),
            torch.zeros((L,), dtype=torch.int64, device=device),
        )
    poly_to_local = np.full(pm.num_polygons, -1, dtype=np.int64)
    poly_to_local[np.asarray(lane_indices, dtype=np.int64)] = np.arange(L, dtype=np.int64)
    edge_poly = pm.component_polygon[pm.ring_component[pm.edge_ring]]
    edge_local = poly_to_local[edge_poly]
    keep = edge_local >= 0
    if not keep.any():
        return (
            torch.as_tensor(lane_indices, dtype=torch.int64, device=device),
            torch.zeros((0, 2), dtype=torch.float64, device=device),
            torch.zeros((0, 2), dtype=torch.float64, device=device),
            torch.zeros((L,), dtype=torch.int64, device=device),
            torch.zeros((L,), dtype=torch.int64, device=device),
        )
    el = edge_local[keep]
    ea = np.asarray(pm.starts, dtype=np.float64)[keep]
    eb = np.asarray(pm.ends, dtype=np.float64)[keep]
    order = np.argsort(el, kind="stable")
    el, ea, eb = el[order], ea[order], eb[order]
    counts = np.bincount(el, minlength=L)
    seg_ends = np.cumsum(counts, dtype=np.int64)
    seg_starts = seg_ends - counts
    return (
        torch.as_tensor(lane_indices, dtype=torch.int64, device=device),
        torch.as_tensor(ea, dtype=torch.float64, device=device),
        torch.as_tensor(eb, dtype=torch.float64, device=device),
        torch.as_tensor(seg_starts, dtype=torch.int64, device=device),
        torch.as_tensor(seg_ends, dtype=torch.int64, device=device),
    )


def _pack_gt_poly(poly_np: Optional[np.ndarray], device: torch.device):
    if poly_np is None or len(poly_np) < 2:
        e2 = torch.zeros((0, 2), dtype=torch.float64, device=device)
        e1 = torch.zeros((0,), dtype=torch.float64, device=device)
        c1 = torch.zeros((1,), dtype=torch.float64, device=device)
        return e2, e2, e1, e1, c1, 0.0
    a = poly_np[:-1]
    ab = poly_np[1:] - a
    l2 = (ab * ab).sum(axis=-1)
    seg_len = np.sqrt(np.maximum(l2, 0.0))
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    return (
        torch.as_tensor(a, dtype=torch.float64, device=device),
        torch.as_tensor(ab, dtype=torch.float64, device=device),
        torch.as_tensor(l2, dtype=torch.float64, device=device),
        torch.as_tensor(seg_len, dtype=torch.float64, device=device),
        torch.as_tensor(cum, dtype=torch.float64, device=device),
        total,
    )


def _build_nurec_gpu_data(cache, device: torch.device) -> NuRecGPUData:
    nd: NuRecSceneData = cache.nurec_data
    vp = getattr(cache, "vehicle_params", None)
    if vp is not None:
        width, length = float(vp[0]), float(vp[1])
    else:
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        p = get_pacifica_parameters()
        width, length = float(p.width), float(p.length)
    ego_radius = VEHICLE_CORNER_ROUNDNESS * min(length, width) / 2.0

    # Road edges
    ea_np, eb_np, eza_np, ezb_np, _, _, _ = _segments_numpy(
        nd.edge_coords, nd.edge_offsets, nd.edge_z
    )
    e_a = torch.as_tensor(ea_np, dtype=torch.float64, device=device)
    e_b = torch.as_tensor(eb_np, dtype=torch.float64, device=device)
    e_ab = e_b - e_a
    e_l2 = (e_ab * e_ab).sum(-1).clamp_min(1e-24)
    e_za = torch.as_tensor(eza_np, dtype=torch.float64, device=device)
    e_zb = torch.as_tensor(ezb_np, dtype=torch.float64, device=device)
    e_xmin = torch.minimum(e_a[:, 0], e_b[:, 0]) if len(e_a) else torch.zeros((0,), dtype=torch.float64, device=device)
    e_xmax = torch.maximum(e_a[:, 0], e_b[:, 0]) if len(e_a) else torch.zeros((0,), dtype=torch.float64, device=device)
    e_ymin = torch.minimum(e_a[:, 1], e_b[:, 1]) if len(e_a) else torch.zeros((0,), dtype=torch.float64, device=device)
    e_ymax = torch.maximum(e_a[:, 1], e_b[:, 1]) if len(e_a) else torch.zeros((0,), dtype=torch.float64, device=device)

    valid_ez = nd.edge_z[np.isfinite(nd.edge_z)]
    valid_sz = nd.surf_z[np.isfinite(nd.surf_z)]
    if len(valid_ez) and len(valid_sz):
        z_min = min(float(valid_ez.min()), float(valid_sz.min()))
        z_max = max(float(valid_ez.max()), float(valid_sz.max()))
        needs_level_check = (z_max - z_min) > ROAD_EDGE_ELEVATION_GATE_M
    else:
        needs_level_check = False

    # Road surfaces
    if needs_level_check:
        sa_np, sb_np, sza_np, szb_np, s_starts_np, s_ends_np, num_surfs = _segments_numpy(
            nd.surf_coords, nd.surf_offsets, nd.surf_z
        )
        s_a = torch.as_tensor(sa_np, dtype=torch.float64, device=device)
        s_b = torch.as_tensor(sb_np, dtype=torch.float64, device=device)
        s_za = torch.as_tensor(sza_np, dtype=torch.float64, device=device)
        s_zb = torch.as_tensor(szb_np, dtype=torch.float64, device=device)
        surf_seg_starts = torch.as_tensor(s_starts_np, dtype=torch.int32, device=device)
        surf_seg_ends = torch.as_tensor(s_ends_np, dtype=torch.int32, device=device)
    else:
        s_a = torch.zeros((0, 2), dtype=torch.float64, device=device)
        s_b = s_a
        s_za = torch.zeros((0,), dtype=torch.float64, device=device)
        s_zb = s_za
        surf_seg_starts = torch.zeros((0,), dtype=torch.int32, device=device)
        surf_seg_ends = surf_seg_starts
        num_surfs = 0

    # Actor radii & compact box observation
    obs_actor_radius = torch.as_tensor(np.asarray(nd.obs_actor_radius, dtype=np.float64), dtype=torch.float64, device=device)
    box_v, box_ok, box_tok, has_non_box = _pack_box_observation(cache.packed_observation, device)

    # Pre-extended GT polyline
    has_gt = nd.gt_path is not None and len(nd.gt_path) >= 2
    if has_gt:
        gt_np = np.asarray(nd.gt_path, dtype=np.float64)
        if nd.gt_end_heading is not None:
            u = np.array([np.cos(nd.gt_end_heading), np.sin(nd.gt_end_heading)], dtype=np.float64)
            ext_np = np.vstack([gt_np, gt_np[-1] + u * GT_LONGITUDINAL_FREE_M])
        else:
            d = gt_np[-1] - gt_np[-2]
            n = float(np.linalg.norm(d))
            if n > 1e-9:
                ext_np = np.vstack([gt_np, gt_np[-1] + (d / n) * GT_LONGITUDINAL_FREE_M])
            else:
                ext_np = gt_np
    else:
        gt_np = None
        ext_np = None
    gt_a, gt_ab, gt_l2, gt_len, gt_cum, gt_total = _pack_gt_poly(gt_np, device)
    ext_a, ext_ab, ext_l2, ext_len, ext_cum, ext_total = _pack_gt_poly(ext_np, device)

    # Lane edges
    lane_idx, lane_ea, lane_eb, lane_ss, lane_se = _pack_lane_edges(cache, device)

    return NuRecGPUData(
        device=device,
        ego_radius=ego_radius,
        vehicle_params=vp,
        e_a=e_a, e_b=e_b, e_ab=e_ab, e_l2=e_l2,
        e_za=e_za, e_zb=e_zb,
        e_xmin=e_xmin, e_xmax=e_xmax, e_ymin=e_ymin, e_ymax=e_ymax,
        num_edge_segs=len(e_a),
        needs_level_check=needs_level_check,
        s_a=s_a, s_b=s_b, s_za=s_za, s_zb=s_zb,
        surf_seg_starts=surf_seg_starts, surf_seg_ends=surf_seg_ends,
        num_surfs=num_surfs,
        obs_actor_radius=obs_actor_radius,
        box_vertices=box_v, box_valid=box_ok, box_token_idx=box_tok,
        has_non_box_non_red=has_non_box,
        obs_t=int(box_v.shape[0]), obs_o_box=int(box_v.shape[1]),
        has_gt=has_gt,
        gt_a=gt_a, gt_ab=gt_ab, gt_l2=gt_l2, gt_len=gt_len, gt_cum=gt_cum, gt_total_len=gt_total,
        ext_a=ext_a, ext_ab=ext_ab, ext_l2=ext_l2, ext_len=ext_len, ext_cum=ext_cum, ext_total_len=ext_total,
        lane_idx=lane_idx, lane_edge_a=lane_ea, lane_edge_b=lane_eb,
        lane_seg_starts=lane_ss, lane_seg_ends=lane_se,
        shapely_lanes=None,
    )


def get_nurec_gpu_data(cache, device) -> NuRecGPUData:
    """Return LRU-cached `NuRecGPUData` for `cache` on `device` (pins `cache.nurec_data`)."""
    resolved = _resolve_device(device)
    nd = cache.nurec_data
    key = (id(nd), str(resolved))
    with _nurec_cache_lock:
        hit = _nurec_gpu_cache.get(key)
        if hit is not None and hit[0] is nd:
            _nurec_gpu_cache.move_to_end(key)
            return hit[1]
    data = _build_nurec_gpu_data(cache, resolved)
    with _nurec_cache_lock:
        _nurec_gpu_cache[key] = (nd, data)
        _nurec_gpu_cache.move_to_end(key)
        while len(_nurec_gpu_cache) > NUREC_CACHE_SIZE:
            _nurec_gpu_cache.popitem(last=False)
    return data


def evict_nurec_gpu_cache(nd) -> None:
    """Drop cached GPU entries for `nd` (used by `HybridReader`)."""
    nd_id = id(nd)
    with _nurec_cache_lock:
        for k in [k for k in _nurec_gpu_cache if k[0] == nd_id and _nurec_gpu_cache[k][0] is nd]:
            _nurec_gpu_cache.pop(k, None)


# --------------------------------------------------------------------------------------------------------------------
# Exact GPU geometric primitives (float64)
# --------------------------------------------------------------------------------------------------------------------

def _seg_to_seg_dist2(a0: torch.Tensor, a1: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance between pairs of 2D line segments (broadcastable [..., 2])."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    denom = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    w_x_v = w[..., 0] * v[..., 1] - w[..., 1] * v[..., 0]
    w_x_u = w[..., 0] * u[..., 1] - w[..., 1] * u[..., 0]
    non_par = denom.abs() > 1e-12
    safe_d = torch.where(non_par, denom, torch.ones_like(denom))
    s_int = -w_x_v / safe_d
    t_int = -w_x_u / safe_d
    intersects = non_par & (s_int >= 0.0) & (s_int <= 1.0) & (t_int >= 0.0) & (t_int <= 1.0)

    def _pt_seg_d2(p, s0, s1):
        d = s1 - s0
        l2 = (d * d).sum(-1).clamp_min(1e-24)
        t = ((p - s0) * d).sum(-1).div(l2).clamp(0.0, 1.0)
        proj = s0 + t[..., None] * d
        diff = p - proj
        return (diff * diff).sum(-1)

    d2 = torch.minimum(
        torch.minimum(_pt_seg_d2(a0, b0, b1), _pt_seg_d2(a1, b0, b1)),
        torch.minimum(_pt_seg_d2(b0, a0, a1), _pt_seg_d2(b1, a0, a1)),
    )
    return torch.where(intersects, torch.zeros_like(d2), d2)


def _point_in_convex_quad(pts: torch.Tensor, quad: torch.Tensor) -> torch.Tensor:
    """Whether 2D points [..., 2] lie inside convex quads [..., 4, 2] (CW or CCW)."""
    e = torch.roll(quad, -1, dims=-2) - quad
    d = pts[..., None, :] - quad
    cross = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]
    return (cross >= -1e-12).all(-1) | (cross <= 1e-12).all(-1)


def _seg_to_quad_dist(s0: torch.Tensor, s1: torch.Tensor, quad: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean distance between segments [..., 2] and convex quads [..., 4, 2]."""
    q0 = quad
    q1 = torch.roll(quad, -1, dims=-2)
    d2 = _seg_to_seg_dist2(s0[..., None, :], s1[..., None, :], q0, q1).min(dim=-1).values
    inside = _point_in_convex_quad(s0, quad) | _point_in_convex_quad(s1, quad)
    return torch.where(inside, torch.zeros_like(d2), d2.clamp_min(0.0).sqrt())


def _quad_to_quad_dist(quad_a: torch.Tensor, quad_b: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean distance between pairs of convex quads [..., 4, 2]."""
    a0, a1 = quad_a, torch.roll(quad_a, -1, dims=-2)
    b0, b1 = quad_b, torch.roll(quad_b, -1, dims=-2)
    d2 = _seg_to_seg_dist2(
        a0[..., :, None, :], a1[..., :, None, :],
        b0[..., None, :, :], b1[..., None, :, :],
    ).amin(dim=(-2, -1))
    in_b = _point_in_convex_quad(quad_a[..., 0, :], quad_b)
    in_a = _point_in_convex_quad(quad_b[..., 0, :], quad_a)
    return torch.where(in_a | in_b, torch.zeros_like(d2), d2.clamp_min(0.0).sqrt())


def _get_erode_signs(dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (dtype, str(_resolve_device(device)))
    hit = _ERODE_SIGN_CACHE.get(key)
    if hit is not None:
        return hit
    s0 = torch.tensor([-1.0, 1.0, 1.0, -1.0], dtype=dtype, device=device)
    s1 = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=dtype, device=device)
    _ERODE_SIGN_CACHE[key] = (s0, s1)
    return s0, s1


def _erode_rect_coords(coords4: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Erode oriented rectangles [..., 4, 2] inward by ``radius`` [...] (exact Minkowski inner rect)."""
    c = coords4.mean(dim=-2, keepdim=True)
    e0 = coords4[..., 1, :] - coords4[..., 0, :]
    e1 = coords4[..., 3, :] - coords4[..., 0, :]
    h0 = torch.linalg.vector_norm(e0, dim=-1, keepdim=True).clamp_min(1e-12) * 0.5
    h1 = torch.linalg.vector_norm(e1, dim=-1, keepdim=True).clamp_min(1e-12) * 0.5
    u0 = e0 / (2.0 * h0)
    u1 = e1 / (2.0 * h1)
    r = radius[..., None]
    h0_in = (h0 - r).clamp_min(0.0)
    h1_in = (h1 - r).clamp_min(0.0)
    s0, s1 = _get_erode_signs(coords4.dtype, coords4.device)
    return c + s0[:, None] * (h0_in * u0)[..., None, :] + s1[:, None] * (h1_in * u1)[..., None, :]


# --------------------------------------------------------------------------------------------------------------------
# Float64 Triton kernels (CUDA fast path)
# --------------------------------------------------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _seg_seg_d2_tl(ax, ay, bx, by, cx, cy, dx, dy):
        ux = bx - ax
        uy = by - ay
        vx = dx - cx
        vy = dy - cy
        wx = ax - cx
        wy = ay - cy
        denom = ux * vy - uy * vx
        wxv = wx * vy - wy * vx
        wxu = wx * uy - wy * ux
        non_par = tl.abs(denom) > 1e-12
        safe_d = tl.where(non_par, denom, 1.0)
        s_int = -wxv / safe_d
        t_int = -wxu / safe_d
        hit = non_par & (s_int >= 0.0) & (s_int <= 1.0) & (t_int >= 0.0) & (t_int <= 1.0)

        # a -> cd
        v_l2 = tl.maximum(vx * vx + vy * vy, 1e-24)
        ta = tl.minimum(tl.maximum(((ax - cx) * vx + (ay - cy) * vy) / v_l2, 0.0), 1.0)
        dax = ax - (cx + ta * vx)
        day = ay - (cy + ta * vy)
        d2 = dax * dax + day * day

        # b -> cd
        tb = tl.minimum(tl.maximum(((bx - cx) * vx + (by - cy) * vy) / v_l2, 0.0), 1.0)
        dbx = bx - (cx + tb * vx)
        dby = by - (cy + tb * vy)
        d2 = tl.minimum(d2, dbx * dbx + dby * dby)

        # c -> ab
        u_l2 = tl.maximum(ux * ux + uy * uy, 1e-24)
        tc = tl.minimum(tl.maximum(((cx - ax) * ux + (cy - ay) * uy) / u_l2, 0.0), 1.0)
        dcx = cx - (ax + tc * ux)
        dcy = cy - (ay + tc * uy)
        d2 = tl.minimum(d2, dcx * dcx + dcy * dcy)

        # d -> ab
        td = tl.minimum(tl.maximum(((dx - ax) * ux + (dy - ay) * uy) / u_l2, 0.0), 1.0)
        ddx = dx - (ax + td * ux)
        ddy = dy - (ay + td * uy)
        d2 = tl.minimum(d2, ddx * ddx + ddy * ddy)

        return tl.where(hit, 0.0, d2)

    @triton.jit
    def _pt_in_quad_tl(px, py, q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y):
        c0 = (q1x - q0x) * (py - q0y) - (q1y - q0y) * (px - q0x)
        c1 = (q2x - q1x) * (py - q1y) - (q2y - q1y) * (px - q1x)
        c2 = (q3x - q2x) * (py - q2y) - (q3y - q2y) * (px - q2x)
        c3 = (q0x - q3x) * (py - q3y) - (q0y - q3y) * (px - q3x)
        pos = (c0 >= -1e-12) & (c1 >= -1e-12) & (c2 >= -1e-12) & (c3 >= -1e-12)
        neg = (c0 <= 1e-12) & (c1 <= 1e-12) & (c2 <= 1e-12) & (c3 <= 1e-12)
        return pos | neg

    @triton.jit
    def _road_edge_hit_triton_kernel(
        quads_ptr,           # [B, G_max, T, 4, 2] contiguous float64
        scene_g_ptr,         # [B] int32
        scene_thresh_ptr,    # [B] float64
        e_a_ptr,             # [E_tot, 2] float64
        e_b_ptr,             # [E_tot, 2] float64
        e_xmin_ptr,          # [E_tot] float64
        e_xmax_ptr,          # [E_tot] float64
        e_ymin_ptr,          # [E_tot] float64
        e_ymax_ptr,          # [E_tot] float64
        scene_e_start_ptr,   # [B] int32
        scene_e_end_ptr,     # [B] int32
        out_hit_ptr,         # [B, G_max, T] int8
        out_first_seg_ptr,   # [B, G_max, T] int32
        out_hit_count_ptr,   # [B, G_max, T] int32
        G_max,
        T,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        b = tl.program_id(1)
        g_cnt = tl.load(scene_g_ptr + b)
        n_valid = g_cnt * T
        offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < n_valid
        e_start = tl.load(scene_e_start_ptr + b)
        e_end = tl.load(scene_e_end_ptr + b)

        base_idx = b * G_max * T + offs
        if e_start >= e_end:
            tl.store(out_hit_ptr + base_idx, tl.zeros([BLOCK_N], dtype=tl.int8), mask=mask)
            tl.store(out_first_seg_ptr + base_idx, tl.full([BLOCK_N], -1, dtype=tl.int32), mask=mask)
            tl.store(out_hit_count_ptr + base_idx, tl.zeros([BLOCK_N], dtype=tl.int32), mask=mask)
            return

        thresh = tl.load(scene_thresh_ptr + b)
        thresh2 = thresh * thresh
        qbase = base_idx * 8
        q0x = tl.load(quads_ptr + qbase + 0, mask=mask, other=0.0)
        q0y = tl.load(quads_ptr + qbase + 1, mask=mask, other=0.0)
        q1x = tl.load(quads_ptr + qbase + 2, mask=mask, other=0.0)
        q1y = tl.load(quads_ptr + qbase + 3, mask=mask, other=0.0)
        q2x = tl.load(quads_ptr + qbase + 4, mask=mask, other=0.0)
        q2y = tl.load(quads_ptr + qbase + 5, mask=mask, other=0.0)
        q3x = tl.load(quads_ptr + qbase + 6, mask=mask, other=0.0)
        q3y = tl.load(quads_ptr + qbase + 7, mask=mask, other=0.0)

        bx0 = tl.minimum(tl.minimum(q0x, q1x), tl.minimum(q2x, q3x)) - thresh
        bx1 = tl.maximum(tl.maximum(q0x, q1x), tl.maximum(q2x, q3x)) + thresh
        by0 = tl.minimum(tl.minimum(q0y, q1y), tl.minimum(q2y, q3y)) - thresh
        by1 = tl.maximum(tl.maximum(q0y, q1y), tl.maximum(q2y, q3y)) + thresh

        hit_cnt = tl.zeros([BLOCK_N], dtype=tl.int32)
        first_seg = tl.full([BLOCK_N], -1, dtype=tl.int32)

        for s in range(e_start, e_end):
            sxmin = tl.load(e_xmin_ptr + s)
            sxmax = tl.load(e_xmax_ptr + s)
            symin = tl.load(e_ymin_ptr + s)
            symax = tl.load(e_ymax_ptr + s)
            ov = mask & (sxmax >= bx0) & (sxmin <= bx1) & (symax >= by0) & (symin <= by1)
            if tl.sum(ov.to(tl.int32)) != 0:
                ax = tl.load(e_a_ptr + s * 2 + 0)
                ay = tl.load(e_a_ptr + s * 2 + 1)
                bx = tl.load(e_b_ptr + s * 2 + 0)
                by = tl.load(e_b_ptr + s * 2 + 1)
                d2 = _seg_seg_d2_tl(ax, ay, bx, by, q0x, q0y, q1x, q1y)
                d2 = tl.minimum(d2, _seg_seg_d2_tl(ax, ay, bx, by, q1x, q1y, q2x, q2y))
                d2 = tl.minimum(d2, _seg_seg_d2_tl(ax, ay, bx, by, q2x, q2y, q3x, q3y))
                d2 = tl.minimum(d2, _seg_seg_d2_tl(ax, ay, bx, by, q3x, q3y, q0x, q0y))
                in_q = (_pt_in_quad_tl(ax, ay, q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y) |
                        _pt_in_quad_tl(bx, by, q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y))
                close = ov & (in_q | (d2 < thresh2))
                first_seg = tl.where(close & (first_seg < 0), s, first_seg)
                hit_cnt = hit_cnt + close.to(tl.int32)

        tl.store(out_hit_ptr + base_idx, (hit_cnt > 0).to(tl.int8), mask=mask)
        tl.store(out_first_seg_ptr + base_idx, first_seg, mask=mask)
        tl.store(out_hit_count_ptr + base_idx, hit_cnt, mask=mask)

    @triton.jit
    def _check_multi_hits_on_level_triton_kernel(
        m_b_ptr, m_g_ptr, m_t_ptr, m_sz_ptr,  # [M]
        quads_ptr,                             # [B, G_max, T, 4, 2]
        centres_ptr,                           # [B, G_max, T, 2]
        scene_thresh_ptr,                      # [B]
        e_a_ptr, e_b_ptr, e_za_ptr, e_zb_ptr,
        e_xmin_ptr, e_xmax_ptr, e_ymin_ptr, e_ymax_ptr,
        scene_e_start_ptr, scene_e_end_ptr,
        out_on_lvl_ptr,                        # [M] int8
        M, G_max, T,
        GATE_M: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < M
        b = tl.load(m_b_ptr + offs, mask=mask, other=0)
        g = tl.load(m_g_ptr + offs, mask=mask, other=0)
        t = tl.load(m_t_ptr + offs, mask=mask, other=0)
        sz = tl.load(m_sz_ptr + offs, mask=mask, other=0.0)
        thresh = tl.load(scene_thresh_ptr + b, mask=mask, other=0.0)
        thresh2 = thresh * thresh

        flat = (b * G_max + g) * T + t
        qbase = flat * 8
        q0x = tl.load(quads_ptr + qbase + 0, mask=mask, other=0.0)
        q0y = tl.load(quads_ptr + qbase + 1, mask=mask, other=0.0)
        q1x = tl.load(quads_ptr + qbase + 2, mask=mask, other=0.0)
        q1y = tl.load(quads_ptr + qbase + 3, mask=mask, other=0.0)
        q2x = tl.load(quads_ptr + qbase + 4, mask=mask, other=0.0)
        q2y = tl.load(quads_ptr + qbase + 5, mask=mask, other=0.0)
        q3x = tl.load(quads_ptr + qbase + 6, mask=mask, other=0.0)
        q3y = tl.load(quads_ptr + qbase + 7, mask=mask, other=0.0)
        px = tl.load(centres_ptr + flat * 2 + 0, mask=mask, other=0.0)
        py = tl.load(centres_ptr + flat * 2 + 1, mask=mask, other=0.0)

        bx0 = tl.minimum(tl.minimum(q0x, q1x), tl.minimum(q2x, q3x)) - thresh
        bx1 = tl.maximum(tl.maximum(q0x, q1x), tl.maximum(q2x, q3x)) + thresh
        by0 = tl.minimum(tl.minimum(q0y, q1y), tl.minimum(q2y, q3y)) - thresh
        by1 = tl.maximum(tl.maximum(q0y, q1y), tl.maximum(q2y, q3y)) + thresh

        e_start = tl.load(scene_e_start_ptr + b, mask=mask, other=0)
        e_end = tl.load(scene_e_end_ptr + b, mask=mask, other=0)
        s_lo = tl.min(tl.where(mask, e_start, 2147483647), axis=0)
        s_hi = tl.max(tl.where(mask, e_end, 0), axis=0)

        found = tl.zeros([BLOCK_M], dtype=tl.int1)
        for s in range(s_lo, s_hi):
            in_sc = mask & (~found) & (s >= e_start) & (s < e_end)
            if tl.sum(in_sc.to(tl.int32)) != 0:
                sxmin = tl.load(e_xmin_ptr + s)
                sxmax = tl.load(e_xmax_ptr + s)
                symin = tl.load(e_ymin_ptr + s)
                symax = tl.load(e_ymax_ptr + s)
                ov = in_sc & (sxmax >= bx0) & (sxmin <= bx1) & (symax >= by0) & (symin <= by1)
                if tl.sum(ov.to(tl.int32)) != 0:
                    ax = tl.load(e_a_ptr + s * 2 + 0)
                    ay = tl.load(e_a_ptr + s * 2 + 1)
                    bx = tl.load(e_b_ptr + s * 2 + 0)
                    by = tl.load(e_b_ptr + s * 2 + 1)
                    d2 = _seg_seg_d2_tl(ax, ay, bx, by, q0x, q0y, q1x, q1y)
                    d2 = tl.minimum(d2, _seg_seg_d2_tl(ax, ay, bx, by, q1x, q1y, q2x, q2y))
                    d2 = tl.minimum(d2, _seg_seg_d2_tl(ax, ay, bx, by, q2x, q2y, q3x, q3y))
                    d2 = tl.minimum(d2, _seg_seg_d2_tl(ax, ay, bx, by, q3x, q3y, q0x, q0y))
                    in_q = (_pt_in_quad_tl(ax, ay, q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y) |
                            _pt_in_quad_tl(bx, by, q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y))
                    close = ov & (in_q | (d2 < thresh2))
                    if tl.sum(close.to(tl.int32)) != 0:
                        za = tl.load(e_za_ptr + s)
                        zb = tl.load(e_zb_ptr + s)
                        abx = bx - ax
                        aby = by - ay
                        l2 = tl.maximum(abx * abx + aby * aby, 1e-24)
                        u = tl.minimum(tl.maximum(((px - ax) * abx + (py - ay) * aby) / l2, 0.0), 1.0)
                        ez = za + u * (zb - za)
                        ez_ok = ((ez - ez) != 0.0) | (tl.abs(ez - sz) <= GATE_M)
                        found = found | (close & ez_ok)

        tl.store(out_on_lvl_ptr + offs, found.to(tl.int8), mask=mask)

    @triton.jit
    def _seg_edge_cross_tl(px, py, ax, ay, bx, by, eps):
        dx = bx - ax
        dy = by - ay
        cross = (px - ax) * dy - (py - ay) * dx
        scale = tl.maximum(tl.maximum(tl.abs(dx), tl.abs(dy)), 1.0)
        within = ((px >= tl.minimum(ax, bx) - eps) & (px <= tl.maximum(ax, bx) + eps) &
                  (py >= tl.minimum(ay, by) - eps) & (py <= tl.maximum(ay, by) + eps))
        on_b = (tl.abs(cross) <= eps * scale) & within
        cy = (ay > py) != (by > py)
        safe_dy = tl.where(dy == 0.0, 1.0, dy)
        x_int = ax + (py - ay) * dx / safe_dy
        cr = cy & (px < x_int)
        return cr.to(tl.int32), on_b

    @triton.jit
    def _pt_in_quad_inclusive_tl(px, py, q0x, q0y, q1x, q1y, q2x, q2y, q3x, q3y, eps):
        c0, b0 = _seg_edge_cross_tl(px, py, q0x, q0y, q1x, q1y, eps)
        c1, b1 = _seg_edge_cross_tl(px, py, q1x, q1y, q2x, q2y, eps)
        c2, b2 = _seg_edge_cross_tl(px, py, q2x, q2y, q3x, q3y, eps)
        c3, b3 = _seg_edge_cross_tl(px, py, q3x, q3y, q0x, q0y, eps)
        return (((c0 + c1 + c2 + c3) & 1) == 1) | b0 | b1 | b2 | b3

    @triton.jit
    def _box_intersect_triton_kernel(
        ego_ptr,        # [B, G_max, T, 4, 2] contiguous float64
        box_ptr,        # [B, T, O_max, 5, 2] contiguous float64
        box_valid_ptr,  # [B, T, O_max] int8/bool
        scene_g_ptr,    # [B] int32
        out_ptr,        # [B, G_max, T, O_max] int8/bool
        G_max, T, O_max,
        EPS: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        t = tl.program_id(1)
        b = tl.program_id(2)
        g_cnt = tl.load(scene_g_ptr + b)
        offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mask_g = offs_g < g_cnt
        if tl.sum(mask_g.to(tl.int32)) == 0:
            return

        ebase = ((b * G_max + offs_g) * T + t) * 8
        e0x = tl.load(ego_ptr + ebase + 0, mask=mask_g, other=0.0)
        e0y = tl.load(ego_ptr + ebase + 1, mask=mask_g, other=0.0)
        e1x = tl.load(ego_ptr + ebase + 2, mask=mask_g, other=0.0)
        e1y = tl.load(ego_ptr + ebase + 3, mask=mask_g, other=0.0)
        e2x = tl.load(ego_ptr + ebase + 4, mask=mask_g, other=0.0)
        e2y = tl.load(ego_ptr + ebase + 5, mask=mask_g, other=0.0)
        e3x = tl.load(ego_ptr + ebase + 6, mask=mask_g, other=0.0)
        e3y = tl.load(ego_ptr + ebase + 7, mask=mask_g, other=0.0)

        ex0 = tl.minimum(tl.minimum(e0x, e1x), tl.minimum(e2x, e3x)) - EPS
        ex1 = tl.maximum(tl.maximum(e0x, e1x), tl.maximum(e2x, e3x)) + EPS
        ey0 = tl.minimum(tl.minimum(e0y, e1y), tl.minimum(e2y, e3y)) - EPS
        ey1 = tl.maximum(tl.maximum(e0y, e1y), tl.maximum(e2y, e3y)) + EPS

        er0x = e1x - e0x; er0y = e1y - e0y
        er1x = e2x - e1x; er1y = e2y - e1y
        er2x = e3x - e2x; er2y = e3y - e2y
        er3x = e0x - e3x; er3y = e0y - e3y

        b_t_off = (b * T + t) * O_max
        for o in range(O_max):
            valid = tl.load(box_valid_ptr + b_t_off + o)
            out_idx = ((b * G_max + offs_g) * T + t) * O_max + o
            if valid == 0:
                tl.store(out_ptr + out_idx, tl.zeros([BLOCK_G], dtype=tl.int8), mask=mask_g)
            else:
                ob = (b_t_off + o) * 10
                o0x = tl.load(box_ptr + ob + 0)
                o0y = tl.load(box_ptr + ob + 1)
                o1x = tl.load(box_ptr + ob + 2)
                o1y = tl.load(box_ptr + ob + 3)
                o2x = tl.load(box_ptr + ob + 4)
                o2y = tl.load(box_ptr + ob + 5)
                o3x = tl.load(box_ptr + ob + 6)
                o3y = tl.load(box_ptr + ob + 7)
                ox0 = tl.minimum(tl.minimum(o0x, o1x), tl.minimum(o2x, o3x))
                ox1 = tl.maximum(tl.maximum(o0x, o1x), tl.maximum(o2x, o3x))
                oy0 = tl.minimum(tl.minimum(o0y, o1y), tl.minimum(o2y, o3y))
                oy1 = tl.maximum(tl.maximum(o0y, o1y), tl.maximum(o2y, o3y))
                ov = mask_g & (ox1 >= ex0) & (ox0 <= ex1) & (oy1 >= ey0) & (oy0 <= ey1)
                if tl.sum(ov.to(tl.int32)) == 0:
                    tl.store(out_ptr + out_idx, tl.zeros([BLOCK_G], dtype=tl.int8), mask=mask_g)
                else:
                    s0x = o1x - o0x; s0y = o1y - o0y
                    s1x = o2x - o1x; s1y = o2y - o1y
                    s2x = o3x - o2x; s2y = o3y - o2y
                    s3x = o0x - o3x; s3y = o0y - o3y

                    # Exact 4x4 edge-intersection test (matches _polygon_intersections_dense)
                    hit = tl.zeros([BLOCK_G], dtype=tl.int1)
                    # ego edge 0
                    hit = hit | _edge_pair_hit_tl(e0x, e0y, er0x, er0y, o0x, o0y, s0x, s0y, EPS)
                    hit = hit | _edge_pair_hit_tl(e0x, e0y, er0x, er0y, o1x, o1y, s1x, s1y, EPS)
                    hit = hit | _edge_pair_hit_tl(e0x, e0y, er0x, er0y, o2x, o2y, s2x, s2y, EPS)
                    hit = hit | _edge_pair_hit_tl(e0x, e0y, er0x, er0y, o3x, o3y, s3x, s3y, EPS)
                    # ego edge 1
                    hit = hit | _edge_pair_hit_tl(e1x, e1y, er1x, er1y, o0x, o0y, s0x, s0y, EPS)
                    hit = hit | _edge_pair_hit_tl(e1x, e1y, er1x, er1y, o1x, o1y, s1x, s1y, EPS)
                    hit = hit | _edge_pair_hit_tl(e1x, e1y, er1x, er1y, o2x, o2y, s2x, s2y, EPS)
                    hit = hit | _edge_pair_hit_tl(e1x, e1y, er1x, er1y, o3x, o3y, s3x, s3y, EPS)
                    # ego edge 2
                    hit = hit | _edge_pair_hit_tl(e2x, e2y, er2x, er2y, o0x, o0y, s0x, s0y, EPS)
                    hit = hit | _edge_pair_hit_tl(e2x, e2y, er2x, er2y, o1x, o1y, s1x, s1y, EPS)
                    hit = hit | _edge_pair_hit_tl(e2x, e2y, er2x, er2y, o2x, o2y, s2x, s2y, EPS)
                    hit = hit | _edge_pair_hit_tl(e2x, e2y, er2x, er2y, o3x, o3y, s3x, s3y, EPS)
                    # ego edge 3
                    hit = hit | _edge_pair_hit_tl(e3x, e3y, er3x, er3y, o0x, o0y, s0x, s0y, EPS)
                    hit = hit | _edge_pair_hit_tl(e3x, e3y, er3x, er3y, o1x, o1y, s1x, s1y, EPS)
                    hit = hit | _edge_pair_hit_tl(e3x, e3y, er3x, er3y, o2x, o2y, s2x, s2y, EPS)
                    hit = hit | _edge_pair_hit_tl(e3x, e3y, er3x, er3y, o3x, o3y, s3x, s3y, EPS)

                    # Mutual vertex containment
                    hit = hit | _pt_in_quad_inclusive_tl(o0x, o0y, e0x, e0y, e1x, e1y, e2x, e2y, e3x, e3y, EPS)
                    hit = hit | _pt_in_quad_inclusive_tl(e0x, e0y, o0x, o0y, o1x, o1y, o2x, o2y, o3x, o3y, EPS)
                    tl.store(out_ptr + out_idx, (ov & hit).to(tl.int8), mask=mask_g)

    @triton.jit
    def _edge_pair_hit_tl(px, py, rx, ry, qx, qy, sx, sy, eps):
        rxs = rx * sy - ry * sx
        nonpar = tl.abs(rxs) > eps
        safe_rxs = tl.where(nonpar, rxs, 1.0)
        qmpx = qx - px
        qmpy = qy - py
        u = (qmpx * ry - qmpy * rx) / safe_rxs
        v = (qmpx * sy - qmpy * sx) / safe_rxs
        return nonpar & (u >= -eps) & (u <= 1.0 + eps) & (v >= -eps) & (v <= 1.0 + eps)

    @triton.jit
    def _point_to_surfs_triton_kernel(
        pts_ptr,              # [N_pts, 2] float64
        pt_scene_ptr,         # [N_pts] int32
        s_a_ptr,              # [S_tot, 2] float64
        s_b_ptr,              # [S_tot, 2] float64
        s_za_ptr,             # [S_tot] float64
        s_zb_ptr,             # [S_tot] float64
        surf_seg_start_ptr,   # [N_surfs_tot] int32
        surf_seg_end_ptr,     # [N_surfs_tot] int32
        scene_surf_start_ptr, # [B] int32
        scene_surf_count_ptr, # [B] int32
        out_d_ptr,            # [N_pts, max_surfs] float64
        out_z_ptr,            # [N_pts, max_surfs] float64
        max_surfs,
        NEAR_M: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        pt_idx = tl.program_id(0)
        pid_s = tl.program_id(1)
        scene_id = tl.load(pt_scene_ptr + pt_idx)
        s_base = tl.load(scene_surf_start_ptr + scene_id)
        s_cnt = tl.load(scene_surf_count_ptr + scene_id)
        local_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask = local_s < s_cnt

        px = tl.load(pts_ptr + pt_idx * 2 + 0)
        py = tl.load(pts_ptr + pt_idx * 2 + 1)

        gs = s_base + local_s
        seg0 = tl.load(surf_seg_start_ptr + gs, mask=mask, other=0)
        seg1 = tl.load(surf_seg_end_ptr + gs, mask=mask, other=0)
        max_seg_len = tl.max(seg1 - seg0, axis=0)

        min_d = tl.full([BLOCK_S], float("inf"), dtype=tl.float64)
        best_z = tl.full([BLOCK_S], float("nan"), dtype=tl.float64)

        for k in range(max_seg_len):
            si = seg0 + k
            active = mask & (si < seg1)
            ax = tl.load(s_a_ptr + si * 2 + 0, mask=active, other=0.0)
            ay = tl.load(s_a_ptr + si * 2 + 1, mask=active, other=0.0)
            bx = tl.load(s_b_ptr + si * 2 + 0, mask=active, other=0.0)
            by = tl.load(s_b_ptr + si * 2 + 1, mask=active, other=0.0)
            za = tl.load(s_za_ptr + si, mask=active, other=0.0)
            zb = tl.load(s_zb_ptr + si, mask=active, other=0.0)
            abx = bx - ax
            aby = by - ay
            l2 = tl.maximum(abx * abx + aby * aby, 1e-24)
            t = tl.minimum(tl.maximum(((px - ax) * abx + (py - ay) * aby) / l2, 0.0), 1.0)
            projx = ax + t * abx
            projy = ay + t * aby
            dx = px - projx
            dy = py - projy
            dist = tl.sqrt(dx * dx + dy * dy)
            z_hit = za + t * (zb - za)
            # Match Satyam's code: <= NEAR_M, last tie wins on equal distance
            ok = active & (dist <= NEAR_M) & (dist <= min_d)
            min_d = tl.where(ok, dist, min_d)
            best_z = tl.where(ok, z_hit, best_z)

        out_off = pt_idx * max_surfs + local_s
        tl.store(out_d_ptr + out_off, min_d, mask=local_s < max_surfs)
        tl.store(out_z_ptr + out_off, best_z, mask=local_s < max_surfs)

    @triton.jit
    def _resolve_levels_scan_triton_kernel(
        all_d_ptr,            # [P_hit, T, max_surfs] float64
        all_z_ptr,            # [P_hit, T, max_surfs] float64
        ego_lvl_ptr,          # [P_hit] float64
        prop_ns_ptr,          # [P_hit] int32
        out_z_ptr,            # [P_hit, T] float64
        T,
        max_surfs,
        GATE_M: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        p = tl.program_id(0)
        ns = tl.load(prop_ns_ptr + p)
        lvl = tl.load(ego_lvl_ptr + p)
        inf64 = tl.full((), float("inf"), dtype=tl.float64)
        nan64 = tl.full((), float("nan"), dtype=tl.float64)
        pen64 = tl.full((), 1e6, dtype=tl.float64)
        zero64 = tl.full((), 0.0, dtype=tl.float64)

        for t in range(T):
            row_off = (p * T + t) * max_surfs
            lvl_fin = (lvl - lvl) == zero64
            best_score = inf64
            best_z = nan64

            for s0 in range(0, ns, BLOCK_S):
                offs = s0 + tl.arange(0, BLOCK_S)
                mask = offs < ns
                md = tl.load(all_d_ptr + row_off + offs, mask=mask, other=inf64)
                mz = tl.load(all_z_ptr + row_off + offs, mask=mask, other=nan64)
                valid = mask & ((md - md) == zero64)
                mz_fin = (mz - mz) == zero64
                wrong = lvl_fin & mz_fin & (tl.abs(mz - lvl) > GATE_M)
                score = tl.where(valid, md + tl.where(wrong, pen64, zero64), inf64)
                tile_min = tl.min(score, axis=0)
                if tile_min < best_score:
                    is_min = (score == tile_min) & valid
                    cand_s = tl.min(tl.where(is_min, offs, ns), axis=0)
                    best_score = tile_min
                    best_z = tl.load(all_z_ptr + row_off + cand_s)

            picked = tl.where((best_score - best_score) == zero64, best_z, nan64)
            tl.store(out_z_ptr + p * T + t, picked)
            lvl = tl.where((picked - picked) == zero64, picked, lvl)


# --------------------------------------------------------------------------------------------------------------------
# Fast box-only observation intersection (batched across scenes)
# --------------------------------------------------------------------------------------------------------------------

def _nurec_box_intersections_batch(
    egos: Sequence[torch.Tensor],
    gpu_nds: Sequence[NuRecGPUData],
    eps: float = 1e-10,
) -> List[torch.Tensor]:
    """Exact box-only `[G, T, O_box]` intersections across `B` NuRec scenes.

    Uses the float64 Triton kernel on CUDA (O(B*G*T*O) bool memory instead of
    O(B*G*T*O*16*2) float64 intermediates), with exact PyTorch vmap fallback on CPU.
    """
    B = len(egos)
    if B == 0:
        return []
    device = egos[0].device
    counts = [int(e.shape[0]) for e in egos]
    max_g = max(counts)
    max_t = max(int(e.shape[1]) for e in egos)
    max_o = max(gnd.obs_o_box for gnd in gpu_nds)

    if max_o == 0:
        return [torch.zeros((counts[i], egos[i].shape[1], 0), dtype=torch.bool, device=device) for i in range(B)]

    ego_pad = torch.zeros((B, max_g, max_t, 4, 2), dtype=torch.float64, device=device)
    box_pad = torch.zeros((B, max_t, max_o, 5, 2), dtype=torch.float64, device=device)
    bv_pad = torch.zeros((B, max_t, max_o), dtype=torch.bool, device=device)
    for i in range(B):
        gi, ti = counts[i], int(egos[i].shape[1])
        ego_pad[i, :gi, :ti] = egos[i]
        oi = gpu_nds[i].obs_o_box
        if oi > 0:
            bt = min(ti, gpu_nds[i].obs_t)
            box_pad[i, :bt, :oi] = gpu_nds[i].box_vertices[:bt]
            bv_pad[i, :bt, :oi] = gpu_nds[i].box_valid[:bt]

    if _HAS_TRITON and device.type == "cuda":
        out = torch.empty((B, max_g, max_t, max_o), dtype=torch.int8, device=device)
        scene_g = torch.tensor(counts, dtype=torch.int32, device=device)
        BLOCK_G = 128 if max_g >= 128 else 64
        grid = (triton.cdiv(max_g, BLOCK_G), max_t, B)
        _box_intersect_triton_kernel[grid](
            ego_pad, box_pad, bv_pad.view(torch.int8), scene_g, out,
            max_g, max_t, max_o,
            EPS=eps, BLOCK_G=BLOCK_G,
        )
        out_bool = out.bool()
    else:
        from navmax.full_scorer import _polygon_intersections_dense
        out_bool = torch.vmap(_polygon_intersections_dense, in_dims=(0, 0, 0, 0, None))(
            ego_pad, box_pad,
            torch.ones((B, max_t, max_o, 5), dtype=torch.bool, device=device),
            bv_pad, eps,
        )

    return [out_bool[i, :counts[i], :egos[i].shape[1], :gpu_nds[i].obs_o_box] for i in range(B)]


# --------------------------------------------------------------------------------------------------------------------
# Rule 2: AlpaSim bumper collision (GPU, single-scene & cross-scene batched)
# --------------------------------------------------------------------------------------------------------------------

_SHAPELY_ROUND_COS = float(np.cos(np.pi / 64.0))  # GEOS buffer(quad_segs=16) chord sagitta bound


def _round_corners_shapely(polygon, radius: float):
    """Exact match to AXE ``_round_corners`` (Shapely join_style=2 erode, join_style=1 dilate)."""
    if radius <= 0.0:
        return polygon
    eroded = polygon.buffer(-radius, join_style=2)
    return polygon if eroded.is_empty else eroded.buffer(radius, join_style=1)


def _refine_bumper_collisions_shapely(
    ego_rect: torch.Tensor,
    other_rect: torch.Tensor,
    r_ego_t: torch.Tensor,
    r_other: torch.Tensor,
    body_dist: torch.Tensor,
    front_dist: torch.Tensor,
    rear_dist: torch.Tensor,
    touches: torch.Tensor,
    front_hit: torch.Tensor,
    rear_hit: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve the ~1.2 mm Shapely buffer(quad_segs=16) chord-approximation band exactly."""
    thr_b = r_ego_t + r_other
    ambig_touch = (body_dist <= thr_b + 1e-9) & (body_dist >= thr_b * _SHAPELY_ROUND_COS - 1e-9)
    ambig_front = touches & (front_dist <= r_other + 1e-9) & (front_dist >= r_other * _SHAPELY_ROUND_COS - 1e-9)
    ambig_rear = touches & (rear_dist <= r_other + 1e-9) & (rear_dist >= r_other * _SHAPELY_ROUND_COS - 1e-9)
    ambig_idx = (ambig_touch | ambig_front | ambig_rear).nonzero(as_tuple=False).squeeze(-1)
    if ambig_idx.numel() == 0:
        return touches, front_hit, rear_hit

    from shapely.geometry import LineString as _LS, Polygon as _Poly

    er_np = ego_rect[ambig_idx].detach().cpu().numpy()
    or_np = other_rect[ambig_idx].detach().cpu().numpy()
    re_np = r_ego_t[ambig_idx].detach().cpu().numpy()
    ro_np = r_other[ambig_idx].detach().cpu().numpy()

    t_fix = np.empty(len(er_np), dtype=bool)
    f_fix = np.empty(len(er_np), dtype=bool)
    r_fix = np.empty(len(er_np), dtype=bool)
    for k in range(len(er_np)):
        eb = _round_corners_shapely(_Poly(er_np[k]), float(re_np[k]))
        ob = _round_corners_shapely(_Poly(or_np[k]), float(ro_np[k]))
        tk = eb.intersects(ob)
        t_fix[k] = tk
        if tk:
            f_fix[k] = ob.intersects(_LS([er_np[k, 0], er_np[k, 3]]))
            r_fix[k] = ob.intersects(_LS([er_np[k, 1], er_np[k, 2]]))
        else:
            f_fix[k] = False
            r_fix[k] = False

    dev = touches.device
    touches = touches.clone()
    front_hit = front_hit.clone()
    rear_hit = rear_hit.clone()
    touches[ambig_idx] = torch.from_numpy(t_fix).to(dev)
    front_hit[ambig_idx] = torch.from_numpy(f_fix).to(dev)
    rear_hit[ambig_idx] = torch.from_numpy(r_fix).to(dev)
    return touches, front_hit, rear_hit


def score_bumper_collision_batch_gpu(
    ego_coords_pad: torch.Tensor,   # [B, G_max, T, 5, 2]
    hits_list: Sequence[torch.Tensor],  # list of [G_i, T, O_i] bool
    gpu_nds: Sequence[NuRecGPUData],
    counts: Sequence[int],
    box_only: bool = True,
    packed_obs_list: Optional[Sequence] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPU port of AXE ``PDMScorer._bumper_collision`` across `B` scenes.

    Returns (nc [B, G_max], contact_t [B, G_max], collision_t [B, G_max]).
    """
    device = ego_coords_pad.device
    B, G_max, T = ego_coords_pad.shape[:3]
    nc = torch.ones((B, G_max), dtype=torch.float64, device=device)
    contact_t = torch.full((B, G_max), float("inf"), dtype=torch.float64, device=device)
    collision_t = torch.full((B, G_max), float("inf"), dtype=torch.float64, device=device)

    # Collect valid hit pairs across ALL B scenes into flat lists, then do ONE nonzero
    scene_ego_r = torch.tensor([gnd.ego_radius for gnd in gpu_nds], dtype=torch.float64, device=device)

    max_o = max((int(h.shape[2]) for h in hits_list), default=0)
    if max_o == 0:
        return nc, contact_t, collision_t

    hits_pad = torch.zeros((B, G_max, T, max_o), dtype=torch.bool, device=device)
    for i in range(B):
        gi, oi = counts[i], int(hits_list[i].shape[2])
        if oi > 0:
            if box_only:
                hits_pad[i, :gi, :, :oi] = hits_list[i] & gpu_nds[i].box_valid[None]
            else:
                po = packed_obs_list[i]
                hits_pad[i, :gi, :, :oi] = hits_list[i] & po.object_valid[None] & (~po.red_light[None])

    idx = hits_pad.nonzero(as_tuple=False)  # ONE sync across the entire batch!
    if idx.shape[0] == 0:
        return nc, contact_t, collision_t

    b_idx, g_idx, t_idx, o_idx = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
    ego_rect = ego_coords_pad[b_idx, g_idx, t_idx, :4, :]  # [M, 4, 2]

    # Gather other_rect via padded scene arrays
    other_verts_pad = torch.zeros((B, T, max_o, 4, 2), dtype=torch.float64, device=device)
    for i in range(B):
        oi = int(hits_list[i].shape[2])
        if oi == 0:
            continue
        if box_only:
            other_verts_pad[i, :, :oi] = gpu_nds[i].box_vertices[:, :, :4, :]
        else:
            po = packed_obs_list[i]
            other_verts_pad[i, :, :oi] = po.vertices[:, :, :4, :]

    other_rect = other_verts_pad[b_idx, t_idx, o_idx]   # [M, 4, 2]
    # Compute corner-rounding radius directly from each actor rectangle's own
    # edge lengths so we never depend on obs_actor_radius token ordering in
    # cached .pt records.
    e0 = torch.linalg.norm(other_rect[:, 1, :] - other_rect[:, 0, :], dim=-1)
    e1 = torch.linalg.norm(other_rect[:, 2, :] - other_rect[:, 1, :], dim=-1)
    r_other = VEHICLE_CORNER_ROUNDNESS * torch.minimum(e0, e1) * 0.5
    r_ego_t = scene_ego_r[b_idx]

    inner_ego = _erode_rect_coords(ego_rect, r_ego_t)
    inner_other = _erode_rect_coords(other_rect, r_other)
    body_dist = _quad_to_quad_dist(inner_ego, inner_other)
    touches = body_dist <= (r_ego_t + r_other + 1e-9)

    # Front bumper = [FL, FR] = corners [0, 3]; Rear bumper = [RL, RR] = corners [1, 2]
    front_dist = _seg_to_quad_dist(ego_rect[:, 0, :], ego_rect[:, 3, :], inner_other)
    rear_dist = _seg_to_quad_dist(ego_rect[:, 1, :], ego_rect[:, 2, :], inner_other)
    front_hit = front_dist <= (r_other + 1e-9)
    rear_hit = rear_dist <= (r_other + 1e-9)
    touches, front_hit, rear_hit = _refine_bumper_collisions_shapely(
        ego_rect, other_rect, r_ego_t, r_other,
        body_dist, front_dist, rear_dist,
        touches, front_hit, rear_hit,
    )

    flat_bg = b_idx * G_max + g_idx
    inf_t = torch.full_like(t_idx, float("inf"), dtype=torch.float64)
    t_f64 = t_idx.to(torch.float64)

    contact_flat = contact_t.reshape(-1)
    contact_flat.scatter_reduce_(0, flat_bg, torch.where(touches, t_f64, inf_t), reduce="amin", include_self=True)

    at_fault = touches & (front_hit | (~rear_hit))

    coll_flat = collision_t.reshape(-1)
    coll_flat.scatter_reduce_(0, flat_bg, torch.where(at_fault, t_f64, inf_t), reduce="amin", include_self=True)
    nc_flat = nc.reshape(-1)
    nc_flat.scatter_reduce_(0, flat_bg, torch.where(at_fault, torch.zeros_like(t_f64), torch.ones_like(t_f64)), reduce="amin", include_self=True)

    return nc, contact_t, collision_t


def score_bumper_collision_gpu(
    ego_coords: torch.Tensor,
    packed_obs,
    collision_hits: torch.Tensor,
    ego_radius: float,
    obs_actor_radius: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-scene wrapper matching the original ``score_bumper_collision_gpu`` API."""
    device = ego_coords.device
    G, T = ego_coords.shape[:2]
    nc = torch.ones(G, dtype=torch.float64, device=device)
    contact_t = torch.full((G,), float("inf"), dtype=torch.float64, device=device)
    collision_t = torch.full((G,), float("inf"), dtype=torch.float64, device=device)

    valid_hits = collision_hits & packed_obs.object_valid[None] & (~packed_obs.red_light[None])
    idx = valid_hits.nonzero(as_tuple=False)
    if idx.shape[0] == 0:
        return nc, contact_t, collision_t

    g_idx, t_idx, o_idx = idx[:, 0], idx[:, 1], idx[:, 2]
    ego_rect = ego_coords[g_idx, t_idx, :4, :]
    other_rect = packed_obs.vertices[t_idx, o_idx, :4, :]
    # Compute corner-rounding radius directly from each actor rectangle's own
    # edge lengths so we never depend on obs_actor_radius token ordering in
    # cached .pt records.
    e0 = torch.linalg.norm(other_rect[:, 1, :] - other_rect[:, 0, :], dim=-1)
    e1 = torch.linalg.norm(other_rect[:, 2, :] - other_rect[:, 1, :], dim=-1)
    r_other = VEHICLE_CORNER_ROUNDNESS * torch.minimum(e0, e1) * 0.5
    r_ego_t = torch.full_like(r_other, ego_radius)

    inner_ego = _erode_rect_coords(ego_rect, r_ego_t)
    inner_other = _erode_rect_coords(other_rect, r_other)
    body_dist = _quad_to_quad_dist(inner_ego, inner_other)
    touches = body_dist <= (r_ego_t + r_other + 1e-9)

    front_dist = _seg_to_quad_dist(ego_rect[:, 0, :], ego_rect[:, 3, :], inner_other)
    rear_dist = _seg_to_quad_dist(ego_rect[:, 1, :], ego_rect[:, 2, :], inner_other)
    front_hit = front_dist <= (r_other + 1e-9)
    rear_hit = rear_dist <= (r_other + 1e-9)
    touches, front_hit, rear_hit = _refine_bumper_collisions_shapely(
        ego_rect, other_rect, r_ego_t, r_other,
        body_dist, front_dist, rear_dist,
        touches, front_hit, rear_hit,
    )

    inf_t = torch.full_like(t_idx, float("inf"), dtype=torch.float64)
    t_f64 = t_idx.to(torch.float64)
    contact_t.scatter_reduce_(0, g_idx, torch.where(touches, t_f64, inf_t), reduce="amin", include_self=True)

    at_fault = touches & (front_hit | (~rear_hit))
    collision_t.scatter_reduce_(0, g_idx, torch.where(at_fault, t_f64, inf_t), reduce="amin", include_self=True)
    nc.scatter_reduce_(0, g_idx, torch.where(at_fault, torch.zeros_like(t_f64), torch.ones_like(t_f64)), reduce="amin", include_self=True)
    return nc, contact_t, collision_t


# --------------------------------------------------------------------------------------------------------------------
# Rule 3: Road-edge DAC + 3D road levels (GPU, single-scene & cross-scene batched)
# --------------------------------------------------------------------------------------------------------------------

def _build_segment_arrays(coords: np.ndarray, offsets: np.ndarray, z: np.ndarray, has_prof: np.ndarray, device):
    """Unpack packed polylines into flat segment arrays in vectorized NumPy (no Python loops)."""
    num_lines = len(offsets) - 1
    if num_lines == 0 or len(coords) < 2:
        empty2 = torch.zeros((0, 2), dtype=torch.float64, device=device)
        empty1 = torch.zeros((0,), dtype=torch.float64, device=device)
        emptyi = torch.zeros((0,), dtype=torch.long, device=device)
        return empty2, empty2, empty1, empty1, emptyi
    counts = np.diff(offsets)
    seg_counts = np.maximum(counts - 1, 0)
    total_segs = int(seg_counts.sum())
    if total_segs == 0:
        empty2 = torch.zeros((0, 2), dtype=torch.float64, device=device)
        empty1 = torch.zeros((0,), dtype=torch.float64, device=device)
        emptyi = torch.zeros((0,), dtype=torch.long, device=device)
        return empty2, empty2, empty1, empty1, emptyi
    is_end = np.zeros(len(coords), dtype=bool)
    non_empty = counts > 0
    is_end[offsets[1:][non_empty] - 1] = True
    idx = np.flatnonzero(~is_end)
    lid = np.repeat(np.arange(num_lines, dtype=np.int64), seg_counts)
    return (
        torch.as_tensor(coords[idx], dtype=torch.float64, device=device),
        torch.as_tensor(coords[idx + 1], dtype=torch.float64, device=device),
        torch.as_tensor(z[idx], dtype=torch.float64, device=device),
        torch.as_tensor(z[idx + 1], dtype=torch.float64, device=device),
        torch.as_tensor(lid, dtype=torch.long, device=device),
    )


def _resolve_body_levels_gpu(
    centres: torch.Tensor,
    ego_t0_xy: torch.Tensor,
    s_a: torch.Tensor, s_b: torch.Tensor, s_za: torch.Tensor, s_zb: torch.Tensor, s_lid: torch.Tensor,
    num_surfs: int,
) -> torch.Tensor:
    """Vectorized GPU port of ``_body_level`` + ``_surface_height_under`` for [G_h, T, 2] centres."""
    device = centres.device
    G_h, T = centres.shape[:2]
    if len(s_a) == 0 or num_surfs == 0:
        return torch.full((G_h, T), float("nan"), dtype=torch.float64, device=device)

    ab = s_b - s_a
    l2 = (ab * ab).sum(-1).clamp_min(1e-24)
    dz = s_zb - s_za

    def _point_to_surfs(pts: torch.Tensor):
        N = pts.shape[0]
        surf_d = torch.full((N, num_surfs), float("inf"), dtype=torch.float64, device=device)
        surf_z = torch.full((N, num_surfs), float("nan"), dtype=torch.float64, device=device)
        chunk = max(1, min(N, 256))
        for lo in range(0, N, chunk):
            hi = min(lo + chunk, N)
            p = pts[lo:hi]
            d = p[:, None, :] - s_a[None, :, :]
            t = (d * ab[None, :, :]).sum(-1).div(l2[None, :]).clamp(0.0, 1.0)
            proj = s_a[None, :, :] + t[..., None] * ab[None, :, :]
            dist = torch.linalg.vector_norm(p[:, None, :] - proj, dim=-1)
            z_hit = s_za[None, :] + t * dz[None, :]
            inf = torch.full_like(dist, float("inf"))
            dist_m = torch.where(dist <= NEAR_SURFACE_FOR_LEVEL_M, dist, inf)
            idx_exp = s_lid[None, :].expand(hi - lo, -1)
            md = torch.full((hi - lo, num_surfs), float("inf"), dtype=torch.float64, device=device)
            md.scatter_reduce_(1, idx_exp, dist_m, reduce="amin", include_self=True)
            is_best = (dist_m == md.gather(1, idx_exp)) & torch.isfinite(dist_m)
            mz = torch.full((hi - lo, num_surfs), float("nan"), dtype=torch.float64, device=device)
            if is_best.any():
                b_rc = is_best.nonzero(as_tuple=False)
                mz[b_rc[:, 0], s_lid[b_rc[:, 1]]] = z_hit[b_rc[:, 0], b_rc[:, 1]]
            surf_d[lo:hi] = md
            surf_z[lo:hi] = mz
        return surf_d, surf_z

    def _pick_z(md: torch.Tensor, mz: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(md)
        has_exp = torch.isfinite(expected)[:, None]
        has_h = torch.isfinite(mz)
        wrong_lvl = has_exp & has_h & ((mz - expected[:, None]).abs() > ROAD_EDGE_ELEVATION_GATE_M)
        score = torch.where(valid, md + wrong_lvl.to(torch.float64) * 1e6, torch.full_like(md, float("inf")))
        best_s = score.argmin(dim=1)
        best_ok = torch.isfinite(score.gather(1, best_s[:, None]).squeeze(1))
        picked = mz.gather(1, best_s[:, None]).squeeze(1)
        return torch.where(best_ok, picked, torch.full_like(picked, float("nan")))

    d0, z0 = _point_to_surfs(ego_t0_xy[None, :])
    ego_lvl = _pick_z(d0, z0, torch.tensor([float("nan")], dtype=torch.float64, device=device)).expand(G_h)
    all_d, all_z = _point_to_surfs(centres.reshape(-1, 2))
    all_d = all_d.reshape(G_h, T, num_surfs)
    all_z = all_z.reshape(G_h, T, num_surfs)
    out_z = torch.empty((G_h, T), dtype=torch.float64, device=device)
    lvl = ego_lvl.clone()
    for t in range(T):
        res = _pick_z(all_d[:, t, :], all_z[:, t, :], lvl)
        out_z[:, t] = res
        lvl = torch.where(torch.isfinite(res), res, lvl)
    return out_z


def _pick_z_torch(md: torch.Tensor, mz: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(md)
    has_exp = torch.isfinite(expected)[:, None]
    has_h = torch.isfinite(mz)
    wrong_lvl = has_exp & has_h & ((mz - expected[:, None]).abs() > ROAD_EDGE_ELEVATION_GATE_M)
    score = torch.where(valid, md + wrong_lvl.to(torch.float64) * 1e6, torch.full_like(md, float("inf")))
    best_s = score.argmin(dim=1)
    best_ok = torch.isfinite(score.gather(1, best_s[:, None]).squeeze(1))
    picked = mz.gather(1, best_s[:, None]).squeeze(1)
    return torch.where(best_ok, picked, torch.full_like(picked, float("nan")))


def _resolve_levels_batch_gpu(
    prop_b: torch.Tensor,         # [P_hit] scene index
    prop_g: torch.Tensor,         # [P_hit] proposal index
    centres_pad: torch.Tensor,    # [B, G_max, T, 2]
    t0_xy_all: torch.Tensor,      # [B, 2]
    gpu_nds: Sequence[NuRecGPUData],
) -> torch.Tensor:
    """Resolve surface_z [P_hit, T] for all hit proposals across all 3D scenes in 2 Triton launches."""
    device = centres_pad.device
    P_hit = int(prop_b.shape[0])
    T = int(centres_pad.shape[2])
    if P_hit == 0:
        return torch.zeros((0, T), dtype=torch.float64, device=device)

    B = len(gpu_nds)
    # Build CSR surface tables only for scenes with surfaces needed
    s_a_list, s_b_list, s_za_list, s_zb_list = [], [], [], []
    ss_list, se_list = [], []
    scene_surf_start = []
    scene_surf_count = []
    cur_seg = 0
    cur_surf = 0
    for gnd in gpu_nds:
        scene_surf_start.append(cur_surf)
        if gnd.needs_level_check and gnd.num_surfs > 0 and len(gnd.s_a) > 0:
            scene_surf_count.append(gnd.num_surfs)
            s_a_list.append(gnd.s_a)
            s_b_list.append(gnd.s_b)
            s_za_list.append(gnd.s_za)
            s_zb_list.append(gnd.s_zb)
            ss_list.append(gnd.surf_seg_starts + cur_seg)
            se_list.append(gnd.surf_seg_ends + cur_seg)
            cur_seg += int(len(gnd.s_a))
            cur_surf += gnd.num_surfs
        else:
            scene_surf_count.append(0)

    max_surfs = max(scene_surf_count) if scene_surf_count else 0
    if max_surfs == 0 or cur_seg == 0:
        return torch.full((P_hit, T), float("nan"), dtype=torch.float64, device=device)

    if _HAS_TRITON and device.type == "cuda":
        s_a_all = torch.cat(s_a_list)
        s_b_all = torch.cat(s_b_list)
        s_za_all = torch.cat(s_za_list)
        s_zb_all = torch.cat(s_zb_list)
        ss_all = torch.cat(ss_list)
        se_all = torch.cat(se_list)
        sc_start_t = torch.tensor(scene_surf_start, dtype=torch.int32, device=device)
        sc_count_t = torch.tensor(scene_surf_count, dtype=torch.int32, device=device)

        # Evaluate t0 seed points (1 per scene) + all [P_hit * T] centres in ONE kernel launch
        prop_pts = centres_pad[prop_b, prop_g].reshape(P_hit * T, 2)
        all_pts = torch.cat([t0_xy_all, prop_pts], dim=0).contiguous()
        t0_scenes = torch.arange(B, dtype=torch.int32, device=device)
        prop_scenes = prop_b.to(torch.int32)[:, None].expand(P_hit, T).reshape(-1)
        pt_scenes = torch.cat([t0_scenes, prop_scenes], dim=0).contiguous()

        N_pts = int(all_pts.shape[0])
        out_d = torch.empty((N_pts, max_surfs), dtype=torch.float64, device=device)
        out_z = torch.empty((N_pts, max_surfs), dtype=torch.float64, device=device)
        BLOCK_S = 64
        grid = (N_pts, triton.cdiv(max_surfs, BLOCK_S))
        _point_to_surfs_triton_kernel[grid](
            all_pts, pt_scenes,
            s_a_all, s_b_all, s_za_all, s_zb_all,
            ss_all, se_all,
            sc_start_t, sc_count_t,
            out_d, out_z,
            max_surfs,
            NEAR_M=NEAR_SURFACE_FOR_LEVEL_M,
            BLOCK_S=BLOCK_S,
        )

        # Pick ego t0 seed levels [B] -> gather for [P_hit]
        nan_exp = torch.full((B,), float("nan"), dtype=torch.float64, device=device)
        t0_lvl = _pick_z_torch(out_d[:B], out_z[:B], nan_exp)
        ego_lvl = t0_lvl[prop_b].contiguous()
        prop_ns = sc_count_t[prop_b].contiguous()

        all_d = out_d[B:].reshape(P_hit, T, max_surfs)
        all_z = out_z[B:].reshape(P_hit, T, max_surfs)
        surf_z_out = torch.empty((P_hit, T), dtype=torch.float64, device=device)
        SCAN_BLOCK = 1024 if max_surfs > 512 else (512 if max_surfs > 256 else 256)
        _resolve_levels_scan_triton_kernel[(P_hit,)](
            all_d, all_z, ego_lvl, prop_ns, surf_z_out,
            T, max_surfs,
            GATE_M=ROAD_EDGE_ELEVATION_GATE_M,
            BLOCK_S=SCAN_BLOCK,
        )
        return surf_z_out

    # Exact PyTorch fallback (CPU)
    surf_z_out = torch.full((P_hit, T), float("nan"), dtype=torch.float64, device=device)
    for b_i in range(B):
        gnd = gpu_nds[b_i]
        if not gnd.needs_level_check or gnd.num_surfs == 0 or len(gnd.s_a) == 0:
            continue
        sel = (prop_b == b_i).nonzero(as_tuple=False).squeeze(-1)
        if sel.numel() == 0:
            continue
        counts = (gnd.surf_seg_ends - gnd.surf_seg_starts).to(torch.long)
        s_lid = torch.repeat_interleave(torch.arange(gnd.num_surfs, device=device), counts)
        surf_z_out[sel] = _resolve_body_levels_gpu(
            centres_pad[b_i, prop_g[sel]], t0_xy_all[b_i],
            gnd.s_a, gnd.s_b, gnd.s_za, gnd.s_zb, s_lid, gnd.num_surfs,
        )
    return surf_z_out


def _rounded_body_in_lanes(ego_rect_np: np.ndarray, ego_radius: float, lane_polys: List[Polygon],
                           lane_bboxes: np.ndarray,
                           prep_lanes: Optional[List] = None,
                           union_cache: Optional[Dict[Tuple[int, ...], object]] = None) -> bool:
    """Exact Shapely check for the rare bodies that hit an on-level road edge and need union/boundary check."""
    if not lane_polys:
        return False
    bx0, by0 = ego_rect_np[:, 0].min() - NEARBY_LANE_RADIUS_M, ego_rect_np[:, 1].min() - NEARBY_LANE_RADIUS_M
    bx1, by1 = ego_rect_np[:, 0].max() + NEARBY_LANE_RADIUS_M, ego_rect_np[:, 1].max() + NEARBY_LANE_RADIUS_M
    mask = (lane_bboxes[:, 2] >= bx0) & (lane_bboxes[:, 0] <= bx1) & (lane_bboxes[:, 3] >= by0) & (lane_bboxes[:, 1] <= by1)
    idxs = np.flatnonzero(mask)
    if len(idxs) == 0:
        return False
    rect = Polygon(ego_rect_np)
    if ego_radius > 0.0:
        eroded = rect.buffer(-ego_radius, join_style=2)
        body = rect if eroded.is_empty else eroded.buffer(ego_radius, join_style=1)
    else:
        body = rect
    buf = body.buffer(NEARBY_LANE_RADIUS_M)
    nearby_ids = [int(i) for i in idxs if lane_polys[i].intersects(buf)]
    if not nearby_ids:
        return False
    if prep_lanes is not None:
        if any(prep_lanes[i].contains(body) for i in nearby_ids):
            return True
    else:
        if any(lane_polys[i].contains(body) for i in nearby_ids):
            return True
    if len(nearby_ids) > 1:
        if union_cache is not None:
            key = tuple(nearby_ids)
            u_prep = union_cache.get(key)
            if u_prep is None:
                u_prep = prep(unary_union([lane_polys[i] for i in nearby_ids]))
                union_cache[key] = u_prep
            return bool(u_prep.contains(body))
        if unary_union([lane_polys[i] for i in nearby_ids]).contains(body):
            return True
    return False


def _extract_lane_polygons(cache) -> Tuple[List[Polygon], np.ndarray]:
    """Reconstruct Shapely lane polygons from V4SceneCache's packed polygon map (lazy, cached on NuRecGPUData)."""
    pm = cache.drivable_area_map._gpu_packed_polygon_map
    lane_indices = set(cache.map_polygon_indices.get("lane", ()))
    if not lane_indices:
        return [], np.zeros((0, 4), dtype=np.float64)

    wanted_rings = set()
    for r_idx in range(pm.num_rings):
        comp = int(pm.ring_component[r_idx])
        if int(pm.component_polygon[comp]) in lane_indices:
            wanted_rings.add(r_idx)
    if not wanted_rings:
        return [], np.zeros((0, 4), dtype=np.float64)

    ext_by_comp = {}
    holes_by_comp = {}
    er = pm.edge_ring
    starts = pm.starts
    if len(er) == 0:
        return [], np.zeros((0, 4), dtype=np.float64)
    change = np.flatnonzero(er[1:] != er[:-1]) + 1
    run_starts = np.concatenate([[0], change])
    run_ends = np.concatenate([change, [len(er)]])
    for rs, re in zip(run_starts, run_ends):
        r_idx = int(er[rs])
        if r_idx not in wanted_rings:
            continue
        pts = starts[rs:re]
        if len(pts) < 3:
            continue
        comp = int(pm.ring_component[r_idx])
        if pm.ring_is_hole[r_idx]:
            holes_by_comp.setdefault(comp, []).append(pts)
        else:
            ext_by_comp[comp] = pts

    polys = []
    bboxes = []
    for comp, ext in ext_by_comp.items():
        p = Polygon(ext, holes_by_comp.get(comp, ()))
        if not p.is_empty:
            polys.append(p)
            bboxes.append(p.bounds)
    if not bboxes:
        return [], np.zeros((0, 4), dtype=np.float64)
    return polys, np.asarray(bboxes, dtype=np.float64)


def _gpu_single_lane_contains_rescue(
    in_rects: torch.Tensor,          # [H_pass, 4, 2]
    corner_in_lanes: torch.Tensor,   # [H_pass, 4, L] bool
    gnd: NuRecGPUData,
) -> torch.Tensor:
    """Sufficient pure-GPU proof that a rounded body lies strictly inside a single lane polygon.

    If all 4 eroded inner-rect corners lie strictly inside lane `l` AND the minimum distance from
    the connected inner rect to every boundary edge (exterior + holes) of lane `l` exceeds
    `ego_radius + 1e-6`, then the Minkowski-sum rounded body is guaranteed strictly inside `l`.
    Never fails a body; returns bool [H_pass] (True = rescued on GPU).
    """
    H_pass = int(in_rects.shape[0])
    device = in_rects.device
    rescued = torch.zeros(H_pass, dtype=torch.int8, device=device)
    if H_pass == 0 or gnd.lane_edge_a.shape[0] == 0:
        return rescued.bool()
    cand = corner_in_lanes.all(dim=1)  # [H_pass, L]
    pairs = cand.nonzero(as_tuple=False)
    if pairs.shape[0] == 0:
        return rescued.bool()
    body_ids = pairs[:, 0]
    lane_ids = pairs[:, 1]
    starts = gnd.lane_seg_starts[lane_ids]
    ends = gnd.lane_seg_ends[lane_ids]
    lens = ends - starts
    max_len = int(lens.max().item())
    if max_len == 0:
        return rescued.bool()
    # Gather up to max_len lane edges per (body, lane) pair in vectorized GPU pass
    k = torch.arange(max_len, device=device)[None, :]
    valid_e = k < lens[:, None]
    e_idx = (starts[:, None] + k).clamp_max(gnd.lane_edge_a.shape[0] - 1)
    ea = gnd.lane_edge_a[e_idx]                                  # [P, max_len, 2]
    eb = gnd.lane_edge_b[e_idx]                                  # [P, max_len, 2]
    quads = in_rects[body_ids][:, None, :, :].expand(-1, max_len, -1, -1)
    dists = _seg_to_quad_dist(ea, eb, quads)                     # [P, max_len]
    dists = torch.where(valid_e, dists, torch.full_like(dists, float("inf")))
    min_d = dists.min(dim=1).values                              # [P]
    ok = min_d > (gnd.ego_radius + 1e-6)
    rescued.scatter_reduce_(0, body_ids, ok.to(torch.int8), reduce="amax", include_self=True)
    return rescued.bool()


def score_road_edge_dac_batch_gpu(
    states_pad: torch.Tensor,       # [B, G_max, T, 11]
    ego_coords_pad: torch.Tensor,   # [B, G_max, T, 5, 2]
    caches: Sequence,
    gpu_nds: Sequence[NuRecGPUData],
    counts: Sequence[int],
) -> torch.Tensor:
    """Batched GPU port of AXE ``PDMScorer._road_edge_compliance`` across `B` scenes."""
    from navmax.map_scorer import points_in_map_polygons_batch

    device = ego_coords_pad.device
    B, G_max, T = ego_coords_pad.shape[:3]
    dac = torch.ones((B, G_max), dtype=torch.float64, device=device)

    # Concatenate CSR road edges across all B scenes
    e_a_list, e_b_list, e_za_list, e_zb_list = [], [], [], []
    e_xmin_list, e_xmax_list, e_ymin_list, e_ymax_list = [], [], [], []
    scene_e_start, scene_e_end = [], []
    cur_e = 0
    for gnd in gpu_nds:
        scene_e_start.append(cur_e)
        if gnd.num_edge_segs > 0:
            e_a_list.append(gnd.e_a)
            e_b_list.append(gnd.e_b)
            e_za_list.append(gnd.e_za)
            e_zb_list.append(gnd.e_zb)
            e_xmin_list.append(gnd.e_xmin)
            e_xmax_list.append(gnd.e_xmax)
            e_ymin_list.append(gnd.e_ymin)
            e_ymax_list.append(gnd.e_ymax)
            cur_e += gnd.num_edge_segs
        scene_e_end.append(cur_e)

    if cur_e == 0:
        return dac

    e_a_all = torch.cat(e_a_list)
    e_b_all = torch.cat(e_b_list)
    e_za_all = torch.cat(e_za_list)
    e_zb_all = torch.cat(e_zb_list)
    e_xmin_all = torch.cat(e_xmin_list)
    e_xmax_all = torch.cat(e_xmax_list)
    e_ymin_all = torch.cat(e_ymin_list)
    e_ymax_all = torch.cat(e_ymax_list)

    ego_rects = ego_coords_pad[..., :4, :]  # [B, G_max, T, 4, 2]
    ego_r = torch.tensor([gnd.ego_radius for gnd in gpu_nds], dtype=torch.float64, device=device)
    inner_ego = _erode_rect_coords(ego_rects, ego_r[:, None, None].expand(B, G_max, T)).contiguous()

    scene_thresh = ego_r + ROAD_EDGE_CONTACT_M
    if _HAS_TRITON and device.type == "cuda":
        out_hit = torch.empty((B, G_max, T), dtype=torch.int8, device=device)
        out_first_seg = torch.empty((B, G_max, T), dtype=torch.int32, device=device)
        out_hit_count = torch.empty((B, G_max, T), dtype=torch.int32, device=device)
        scene_g_t = torch.tensor(counts, dtype=torch.int32, device=device)
        se_start_t = torch.tensor(scene_e_start, dtype=torch.int32, device=device)
        se_end_t = torch.tensor(scene_e_end, dtype=torch.int32, device=device)
        BLOCK_N = 128
        max_n = G_max * T
        grid = (triton.cdiv(max_n, BLOCK_N), B)
        _road_edge_hit_triton_kernel[grid](
            inner_ego, scene_g_t, scene_thresh,
            e_a_all, e_b_all, e_xmin_all, e_xmax_all, e_ymin_all, e_ymax_all,
            se_start_t, se_end_t,
            out_hit, out_first_seg, out_hit_count,
            G_max, T, BLOCK_N=BLOCK_N,
        )
        hit_idx = out_hit.nonzero(as_tuple=False)  # ONE sync across the entire batch!
        if hit_idx.shape[0] == 0:
            return dac
        hb, hg, ht = hit_idx[:, 0], hit_idx[:, 1], hit_idx[:, 2]
        h_first_seg = out_first_seg[hb, hg, ht].to(torch.long)
        h_cnt = out_hit_count[hb, hg, ht]
    else:
        # Exact PyTorch fallback (CPU)
        hb_l, hg_l, ht_l, hseg_l, hcnt_l = [], [], [], [], []
        for i in range(B):
            gnd = gpu_nds[i]
            if gnd.num_edge_segs == 0:
                continue
            gi = counts[i]
            thresh = float(scene_thresh[i].item())
            b_in = inner_ego[i, :gi].reshape(-1, 4, 2)
            N = b_in.shape[0]
            bx0 = b_in[:, :, 0].min(1).values - thresh
            bx1 = b_in[:, :, 0].max(1).values + thresh
            by0 = b_in[:, :, 1].min(1).values - thresh
            by1 = b_in[:, :, 1].max(1).values + thresh
            ov = ((gnd.e_xmax[None] >= bx0[:, None]) & (gnd.e_xmin[None] <= bx1[:, None]) &
                  (gnd.e_ymax[None] >= by0[:, None]) & (gnd.e_ymin[None] <= by1[:, None]))
            pairs = ov.nonzero(as_tuple=False)
            if pairs.shape[0] == 0:
                continue
            d = _seg_to_quad_dist(gnd.e_a[pairs[:, 1]], gnd.e_b[pairs[:, 1]], b_in[pairs[:, 0]])
            close = d < thresh
            if not close.any():
                continue
            cl_p = pairs[close]
            cnt_b = torch.zeros(N, dtype=torch.int32, device=device)
            cnt_b.scatter_add_(0, cl_p[:, 0], torch.ones(cl_p.shape[0], dtype=torch.int32, device=device))
            first_b = torch.full((N,), gnd.num_edge_segs, dtype=torch.long, device=device)
            first_b.scatter_reduce_(0, cl_p[:, 0], cl_p[:, 1], reduce="amin", include_self=True)
            ub = (cnt_b > 0).nonzero(as_tuple=False).squeeze(-1)
            hb_l.append(torch.full_like(ub, i))
            hg_l.append(ub // T)
            ht_l.append(ub % T)
            hseg_l.append(first_b[ub] + scene_e_start[i])
            hcnt_l.append(cnt_b[ub])
        if not hb_l:
            return dac
        hb = torch.cat(hb_l)
        hg = torch.cat(hg_l)
        ht = torch.cat(ht_l)
        h_first_seg = torch.cat(hseg_l)
        h_cnt = torch.cat(hcnt_l)

    # 3D road-level filter for hit bodies belonging to scenes with needs_level_check
    scene_needs_lvl = torch.tensor([gnd.needs_level_check for gnd in gpu_nds], dtype=torch.bool, device=device)
    need_lvl_mask = scene_needs_lvl[hb]
    if need_lvl_mask.any():
        lvl_sel = need_lvl_mask.nonzero(as_tuple=False).squeeze(-1)
        lb, lg, lt = hb[lvl_sel], hg[lvl_sel], ht[lvl_sel]
        # Unique (b, g) pairs among 3D hit bodies
        flat_bg = lb * G_max + lg
        uniq_bg, inv_bg = torch.unique(flat_bg, return_inverse=True)
        prop_b = uniq_bg // G_max
        prop_g = uniq_bg % G_max
        centres_pad = ego_coords_pad[..., 4, :]
        t0_xy_all = states_pad[:, 0, 0, :2]
        surf_z_p = _resolve_levels_batch_gpu(prop_b, prop_g, centres_pad, t0_xy_all, gpu_nds)  # [P_hit, T]

        h_surf_z = surf_z_p[inv_bg, lt]
        h_pt = centres_pad[lb, lg, lt]
        # Fast path: single-hit bodies evaluate their exact hitting segment directly
        fseg = h_first_seg[lvl_sel]
        ea_h, eb_h = e_a_all[fseg], e_b_all[fseg]
        ab_h = eb_h - ea_h
        l2_h = (ab_h * ab_h).sum(-1).clamp_min(1e-24)
        u_h = ((h_pt - ea_h) * ab_h).sum(-1).div(l2_h).clamp(0.0, 1.0)
        h_edge_z = e_za_all[fseg] + u_h * (e_zb_all[fseg] - e_za_all[fseg])
        on_level = (~torch.isfinite(h_surf_z)) | (~torch.isfinite(h_edge_z)) | \
                   ((h_edge_z - h_surf_z).abs() <= ROAD_EDGE_ELEVATION_GATE_M)

        # Exact multi-hit check: if a 3D body hit >1 edge segment and first_seg was off-level, check all hitting segs
        multi_off = (~on_level) & (h_cnt[lvl_sel] > 1)
        if multi_off.any():
            m_pos = multi_off.nonzero(as_tuple=False).squeeze(-1)
            if _HAS_TRITON and device.type == "cuda":
                M = int(m_pos.shape[0])
                out_mo = torch.empty(M, dtype=torch.int8, device=device)
                # Group by scene so each block's [s_lo, s_hi) covers only 1 scene's edges
                mb_all = lb[m_pos].to(torch.int32)
                order = torch.argsort(mb_all)
                m_pos_s = m_pos[order]
                BLOCK_M = 64
                _check_multi_hits_on_level_triton_kernel[(triton.cdiv(M, BLOCK_M),)](
                    lb[m_pos_s].to(torch.int32).contiguous(),
                    lg[m_pos_s].to(torch.int32).contiguous(),
                    lt[m_pos_s].to(torch.int32).contiguous(),
                    h_surf_z[m_pos_s].contiguous(),
                    inner_ego,
                    centres_pad.contiguous(),
                    scene_thresh,
                    e_a_all, e_b_all, e_za_all, e_zb_all,
                    e_xmin_all, e_xmax_all, e_ymin_all, e_ymax_all,
                    se_start_t, se_end_t,
                    out_mo,
                    M, G_max, T,
                    GATE_M=ROAD_EDGE_ELEVATION_GATE_M,
                    BLOCK_M=BLOCK_M,
                )
                on_level[m_pos_s] = on_level[m_pos_s] | out_mo.bool()
            else:
                for mp in m_pos.tolist():
                    bi = int(lb[mp].item())
                    gi = int(lg[mp].item())
                    ti = int(lt[mp].item())
                    gnd = gpu_nds[bi]
                    thresh = gnd.ego_radius + ROAD_EDGE_CONTACT_M
                    quad = inner_ego[bi, gi, ti]
                    bx0 = quad[:, 0].min() - thresh
                    bx1 = quad[:, 0].max() + thresh
                    by0 = quad[:, 1].min() - thresh
                    by1 = quad[:, 1].max() + thresh
                    ov = (gnd.e_xmax >= bx0) & (gnd.e_xmin <= bx1) & (gnd.e_ymax >= by0) & (gnd.e_ymin <= by1)
                    cands = ov.nonzero(as_tuple=False).squeeze(-1)
                    if cands.numel() == 0:
                        continue
                    dists = _seg_to_quad_dist(gnd.e_a[cands], gnd.e_b[cands], quad[None].expand(cands.numel(), -1, -1))
                    cl = cands[dists < thresh]
                    if cl.numel() == 0:
                        continue
                    pt = centres_pad[bi, gi, ti]
                    sz = h_surf_z[mp]
                    ea_c, eb_c = gnd.e_a[cl], gnd.e_b[cl]
                    ab_c = eb_c - ea_c
                    l2_c = (ab_c * ab_c).sum(-1).clamp_min(1e-24)
                    u_c = ((pt[None] - ea_c) * ab_c).sum(-1).div(l2_c).clamp(0.0, 1.0)
                    ez_c = gnd.e_za[cl] + u_c * (gnd.e_zb[cl] - gnd.e_za[cl])
                    if ((~torch.isfinite(ez_c)) | ((ez_c - sz).abs() <= ROAD_EDGE_ELEVATION_GATE_M)).any():
                        on_level[mp] = True

        keep = torch.ones(hb.shape[0], dtype=torch.bool, device=device)
        keep[lvl_sel] = on_level
        hb, hg, ht = hb[keep], hg[keep], ht[keep]
        if hb.shape[0] == 0:
            return dac

    # Group surviving on-level hit bodies by scene (only scenes that actually have hits!)
    hb_np = hb.cpu().numpy()
    by_scene: Dict[int, torch.Tensor] = {}
    for bi in np.unique(hb_np):
        sel = (hb == int(bi)).nonzero(as_tuple=False).squeeze(-1)
        by_scene[int(bi)] = sel

    # Batch points_in_map_polygons_batch across all scenes that have hits & lane polygons
    poly_scenes = []
    poly_pts = []
    poly_maps = []
    poly_sels = []
    for bi, sel in by_scene.items():
        gnd = gpu_nds[bi]
        if gnd.lane_idx.numel() == 0:
            dac[bi, hg[sel]] = 0.0
            continue
        r_hit = ego_rects[bi, hg[sel], ht[sel]]               # [H, 4, 2]
        in_hit = inner_ego[bi, hg[sel], ht[sel]]              # [H, 4, 2]
        mids = 0.5 * (r_hit + torch.roll(r_hit, -1, dims=1))  # [H, 4, 2]
        sample_pts = torch.cat([in_hit, mids], dim=1).reshape(-1, 2)
        poly_scenes.append(bi)
        poly_pts.append(sample_pts)
        poly_maps.append(caches[bi].drivable_area_map)
        poly_sels.append(sel)

    if not poly_scenes:
        return dac

    in_poly_list = points_in_map_polygons_batch(poly_pts, poly_maps)

    for bi, sel, in_poly in zip(poly_scenes, poly_sels, in_poly_list):
        gnd = gpu_nds[bi]
        H = int(sel.shape[0])
        in_lanes = in_poly[:, gnd.lane_idx].reshape(H, 8, -1)  # [H, 8, L]
        all_8_in = in_lanes.any(dim=2).all(dim=1)              # [H]

        def_fail_sel = sel[~all_8_in]
        if def_fail_sel.numel():
            dac[bi, hg[def_fail_sel]] = 0.0

        pass_local = all_8_in.nonzero(as_tuple=False).squeeze(-1)
        if pass_local.numel() == 0:
            continue
        pass_sel = sel[pass_local]
        alive = dac[bi, hg[pass_sel]] > 0.5
        if not alive.any():
            continue
        alive_idx = alive.nonzero(as_tuple=False).squeeze(-1)
        pass_local = pass_local[alive_idx]
        pass_sel = pass_sel[alive_idx]

        # Pure-GPU single-lane containment rescue (zero Shapely for single-lane bodies!)
        in_rects_pass = inner_ego[bi, hg[pass_sel], ht[pass_sel]]
        corner_in_lanes = in_lanes[pass_local, :4, :]
        rescued = _gpu_single_lane_contains_rescue(in_rects_pass, corner_in_lanes, gnd)
        rem_mask = ~rescued
        if not rem_mask.any():
            continue

        # Cached Shapely fallback for rare multi-lane-union / boundary-within-1e-6 bodies
        rem_sel = pass_sel[rem_mask]
        if gnd.shapely_lanes is None:
            lane_polys, lane_bboxes = _extract_lane_polygons(caches[bi])
            gnd.shapely_lanes = (lane_polys, lane_bboxes)
            gnd.shapely_prep_lanes = [prep(p) for p in lane_polys]
            gnd.shapely_union_cache = {}
        lane_polys, lane_bboxes = gnd.shapely_lanes
        prep_lanes = gnd.shapely_prep_lanes
        union_cache = gnd.shapely_union_cache
        rect_np = ego_rects[bi, hg[rem_sel], ht[rem_sel]].cpu().numpy()
        props_np = hg[rem_sel].cpu().numpy()
        failed_props = set()
        for r_np, prop_idx in zip(rect_np, props_np):
            pi = int(prop_idx)
            if pi in failed_props:
                continue
            if not _rounded_body_in_lanes(r_np, gnd.ego_radius, lane_polys, lane_bboxes, prep_lanes, union_cache):
                failed_props.add(pi)
        if failed_props:
            dac[bi, torch.tensor(sorted(failed_props), dtype=torch.long, device=device)] = 0.0

    return dac


def score_road_edge_dac_gpu(
    states: torch.Tensor,
    ego_coords: torch.Tensor,
    cache,
    ego_radius: float,
) -> torch.Tensor:
    """Single-scene wrapper matching the original ``score_road_edge_dac_gpu`` API."""
    gnd = get_nurec_gpu_data(cache, ego_coords.device)
    return score_road_edge_dac_batch_gpu(
        states[None], ego_coords[None], [cache], [gnd], [int(ego_coords.shape[0])]
    )[0]


# --------------------------------------------------------------------------------------------------------------------
# Rule 4: GT-path 4 m corridor progress (GPU, single-scene & cross-scene batched)
# --------------------------------------------------------------------------------------------------------------------

def _polyline_station_and_offset_torch(poly: torch.Tensor, pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized arc-length station and perpendicular offset on GPU (exact port of AXE)."""
    a = poly[:-1]
    ab = poly[1:] - a
    seg_len2 = (ab * ab).sum(-1)
    seg_len = seg_len2.clamp_min(0.0).sqrt()
    cum = torch.cat([torch.zeros(1, dtype=poly.dtype, device=poly.device), torch.cumsum(seg_len, dim=0)])
    flat = pts.reshape(-1, 2)
    d = flat[:, None, :] - a[None, :, :]
    t = (d * ab[None, :, :]).sum(-1) / seg_len2.clamp_min(1e-12)[None, :]
    t = t.clamp(0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * ab[None, :, :]
    dist = torch.linalg.vector_norm(flat[:, None, :] - proj, dim=-1)
    best = dist.argmin(dim=1)
    rows = torch.arange(flat.shape[0], device=poly.device)
    offset = dist[rows, best]
    station = cum[best] + t[rows, best] * seg_len[best]
    return station.reshape(pts.shape[:-1]), offset.reshape(pts.shape[:-1])


def _batched_station_and_offset(
    pts: torch.Tensor,         # [B, G, T, 2]
    seg_a: torch.Tensor,       # [B, S, 2]
    seg_ab: torch.Tensor,      # [B, S, 2]
    seg_l2: torch.Tensor,      # [B, S]
    seg_len: torch.Tensor,     # [B, S]
    seg_cum: torch.Tensor,     # [B, S + 1]
    seg_valid: torch.Tensor,   # [B, S] bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync batched polyline station & offset for [B, G, T, 2] points."""
    d = pts[:, :, :, None, :] - seg_a[:, None, None, :, :]            # [B, G, T, S, 2]
    denom = seg_l2.clamp_min(1e-12)[:, None, None, :]
    t = ((d * seg_ab[:, None, None, :, :]).sum(-1) / denom).clamp(0.0, 1.0)
    proj = seg_a[:, None, None, :, :] + t[..., None] * seg_ab[:, None, None, :, :]
    dist = torch.linalg.vector_norm(pts[:, :, :, None, :] - proj, dim=-1)
    dist = dist.masked_fill(~seg_valid[:, None, None, :], float("inf"))
    best = dist.argmin(dim=-1, keepdim=True)                          # [B, G, T, 1]
    offset = dist.gather(-1, best).squeeze(-1)
    t_b = t.gather(-1, best).squeeze(-1)
    cum_b = seg_cum[:, None, None, :].expand(-1, pts.shape[1], pts.shape[2], -1).gather(-1, best).squeeze(-1)
    len_b = seg_len[:, None, None, :].expand(-1, pts.shape[1], pts.shape[2], -1).gather(-1, best).squeeze(-1)
    station = cum_b + t_b * len_b
    return station, offset


def score_gt_progress_batch_gpu(
    states_pad: torch.Tensor,       # [B, G_max, T, 11]
    contact_t_pad: torch.Tensor,    # [B, G_max]
    gpu_nds: Sequence[NuRecGPUData],
    progress_distance_threshold: float = 5.0,
    lateral_mode: str = "zero",
    lateral_scan: str = "full",
) -> torch.Tensor:
    """Zero-sync batched GPU port of AXE ``PDMScorer._gt_progress`` across `B` scenes."""
    device = states_pad.device
    B, G_max, T = states_pad.shape[:3]
    has_gt = torch.tensor([gnd.has_gt for gnd in gpu_nds], dtype=torch.bool, device=device)
    if not has_gt.any():
        return torch.ones((B, G_max), dtype=torch.float64, device=device)

    max_s_gt = max((int(gnd.gt_a.shape[0]) for gnd in gpu_nds if gnd.has_gt), default=0)
    max_s_ext = max((int(gnd.ext_a.shape[0]) for gnd in gpu_nds if gnd.has_gt), default=0)
    if max_s_gt == 0:
        return torch.ones((B, G_max), dtype=torch.float64, device=device)

    gt_a = torch.zeros((B, max_s_gt, 2), dtype=torch.float64, device=device)
    gt_ab = torch.zeros((B, max_s_gt, 2), dtype=torch.float64, device=device)
    gt_l2 = torch.ones((B, max_s_gt), dtype=torch.float64, device=device)
    gt_len = torch.zeros((B, max_s_gt), dtype=torch.float64, device=device)
    gt_cum = torch.zeros((B, max_s_gt + 1), dtype=torch.float64, device=device)
    gt_valid = torch.zeros((B, max_s_gt), dtype=torch.bool, device=device)
    gt_total = torch.zeros((B,), dtype=torch.float64, device=device)

    ext_a = torch.zeros((B, max_s_ext, 2), dtype=torch.float64, device=device)
    ext_ab = torch.zeros((B, max_s_ext, 2), dtype=torch.float64, device=device)
    ext_l2 = torch.ones((B, max_s_ext), dtype=torch.float64, device=device)
    ext_len = torch.zeros((B, max_s_ext), dtype=torch.float64, device=device)
    ext_cum = torch.zeros((B, max_s_ext + 1), dtype=torch.float64, device=device)
    ext_valid = torch.zeros((B, max_s_ext), dtype=torch.bool, device=device)
    ext_total = torch.zeros((B,), dtype=torch.float64, device=device)

    for i, gnd in enumerate(gpu_nds):
        if not gnd.has_gt:
            gt_valid[i, 0] = True
            ext_valid[i, 0] = True
            continue
        sg = int(gnd.gt_a.shape[0])
        gt_a[i, :sg] = gnd.gt_a
        gt_ab[i, :sg] = gnd.gt_ab
        gt_l2[i, :sg] = gnd.gt_l2
        gt_len[i, :sg] = gnd.gt_len
        gt_cum[i, :sg + 1] = gnd.gt_cum
        gt_valid[i, :sg] = True
        gt_total[i] = gnd.gt_total_len

        se = int(gnd.ext_a.shape[0])
        ext_a[i, :se] = gnd.ext_a
        ext_ab[i, :se] = gnd.ext_ab
        ext_l2[i, :se] = gnd.ext_l2
        ext_len[i, :se] = gnd.ext_len
        ext_cum[i, :se + 1] = gnd.ext_cum
        ext_valid[i, :se] = True
        ext_total[i] = gnd.ext_total_len

    centres = states_pad[:, :, :, :2].to(torch.float64)
    ext_station, ext_offset = _batched_station_and_offset(
        centres, ext_a, ext_ab, ext_l2, ext_len, ext_cum, ext_valid
    )
    gt_station, _ = _batched_station_and_offset(
        centres, gt_a, gt_ab, gt_l2, gt_len, gt_cum, gt_valid
    )

    length = gt_total[:, None]                              # [B, 1]
    ext_len_b = ext_total[:, None, None]                    # [B, 1, 1]
    short_len = length < progress_distance_threshold        # [B, 1]
    start = gt_station[:, :, 0]                             # [B, G_max]
    remaining = length - start                              # [B, G_max]
    short_rem = remaining < progress_distance_threshold

    t_contact = torch.where(
        torch.isfinite(contact_t_pad),
        contact_t_pad.to(torch.long).clamp(0, T - 1),
        torch.full((B, G_max), T - 1, dtype=torch.long, device=device),
    )

    t_grid = torch.arange(T, device=device)[None, None, :]  # [1, 1, T]
    if lateral_scan == "full":
        in_window = torch.ones((B, G_max, T), dtype=torch.bool, device=device)
    else:
        in_window = t_grid <= t_contact[:, :, None]
    is_past = in_window & (ext_station >= ext_len_b - 1e-6)
    is_exit = in_window & (~is_past) & (ext_offset >= GT_LATERAL_LIMIT_M)

    big = torch.full((B, G_max, T), T, dtype=torch.long, device=device)
    t_exp = t_grid.expand(B, G_max, T)
    first_past = torch.where(is_past, t_exp, big).min(dim=2).values
    first_exit = torch.where(is_exit, t_exp, big).min(dim=2).values

    past_wins = first_past < first_exit
    exit_happens = (first_exit < T) & (~past_wins)
    time_idx = torch.where(exit_happens, torch.minimum(t_contact, (first_exit - 1).clamp_min(0)), t_contact)

    made_good = gt_station.gather(2, time_idx[:, :, None]).squeeze(2) - start
    raw_ep = (made_good / remaining.clamp_min(1e-12)).clamp_min(0.0) / PROGRESS_FULL_MARK_RATIO
    ep = raw_ep.clamp(0.0, 1.0)
    if lateral_mode == "zero":
        ep = torch.where(exit_happens, torch.zeros_like(ep), ep)
    ep = torch.where(past_wins | short_rem | short_len | (~has_gt[:, None]), torch.ones_like(ep), ep)
    return ep


def score_gt_progress_gpu(
    states: torch.Tensor,
    contact_time_idcs: torch.Tensor,
    gt_path_np: np.ndarray,
    gt_end_heading: Optional[float],
    progress_distance_threshold: float = 5.0,
    lateral_mode: str = "zero",
    lateral_scan: str = "full",
) -> torch.Tensor:
    """Single-scene GPU port of AXE ``PDMScorer._gt_progress`` (zero `.item()` syncs)."""
    device = states.device
    G, T = states.shape[:2]
    gt_poly = torch.as_tensor(gt_path_np, dtype=torch.float64, device=device)
    seg_lens = torch.linalg.vector_norm(gt_poly[1:] - gt_poly[:-1], dim=-1)
    length = seg_lens.sum()

    ext_poly = gt_poly
    if gt_poly.shape[0] >= 2:
        if gt_end_heading is not None:
            u = torch.tensor([np.cos(gt_end_heading), np.sin(gt_end_heading)], dtype=torch.float64, device=device)
            ext_poly = torch.cat([gt_poly, (gt_poly[-1] + u * GT_LONGITUDINAL_FREE_M)[None, :]], dim=0)
        else:
            d = gt_poly[-1] - gt_poly[-2]
            n = torch.linalg.vector_norm(d)
            tip = gt_poly[-1] + (d / n.clamp_min(1e-9)) * torch.where(n > 1e-9, GT_LONGITUDINAL_FREE_M, 0.0)
            ext_poly = torch.cat([gt_poly, tip[None, :]], dim=0)

    ext_len = torch.linalg.vector_norm(ext_poly[1:] - ext_poly[:-1], dim=-1).sum()
    centres = states[:, :, :2].to(torch.float64)
    ext_station, ext_offset = _polyline_station_and_offset_torch(ext_poly, centres)
    gt_station, _ = _polyline_station_and_offset_torch(gt_poly, centres)

    start = gt_station[:, 0]
    remaining = length - start
    short_rem = (length < progress_distance_threshold) | (remaining < progress_distance_threshold)

    t_contact = torch.where(
        torch.isfinite(contact_time_idcs),
        contact_time_idcs.to(torch.long).clamp(0, T - 1),
        torch.full((G,), T - 1, dtype=torch.long, device=device),
    )

    t_grid = torch.arange(T, device=device)[None, :]
    if lateral_scan == "full":
        in_window = torch.ones((G, T), dtype=torch.bool, device=device)
    else:
        in_window = t_grid <= t_contact[:, None]
    is_past = in_window & (ext_station >= ext_len - 1e-6)
    is_exit = in_window & (~is_past) & (ext_offset >= GT_LATERAL_LIMIT_M)

    big = torch.full((G, T), T, dtype=torch.long, device=device)
    first_past = torch.where(is_past, t_grid.expand(G, T), big).min(dim=1).values
    first_exit = torch.where(is_exit, t_grid.expand(G, T), big).min(dim=1).values

    past_wins = first_past < first_exit
    exit_happens = (first_exit < T) & (~past_wins)
    time_idx = torch.where(exit_happens, torch.minimum(t_contact, (first_exit - 1).clamp_min(0)), t_contact)

    made_good = gt_station[torch.arange(G, device=device), time_idx] - start
    raw_ep = (made_good / remaining.clamp_min(1e-12)).clamp_min(0.0) / PROGRESS_FULL_MARK_RATIO
    ep = raw_ep.clamp(0.0, 1.0)
    if lateral_mode == "zero":
        ep = torch.where(exit_happens, torch.zeros_like(ep), ep)
    ep = torch.where(past_wins | short_rem, torch.ones_like(ep), ep)
    return ep


# --------------------------------------------------------------------------------------------------------------------
# Unified NuRec scene & cross-scene batched scorers (NC x DAC x EP)
# --------------------------------------------------------------------------------------------------------------------

def _batched_state_to_coords(states_pad: torch.Tensor, gpu_nds: Sequence[NuRecGPUData]) -> torch.Tensor:
    """Vectorized [B, G_max, T, 11] -> [B, G_max, T, 5, 2] with per-scene vehicle parameters."""
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    device = states_pad.device
    p_def = get_pacifica_parameters()
    hl_l, hw_l, rac_l = [], [], []
    for gnd in gpu_nds:
        vp = gnd.vehicle_params
        if vp is not None:
            hl_l.append(float(vp[1]) * 0.5)
            hw_l.append(float(vp[0]) * 0.5)
            rac_l.append(float(vp[2]))
        else:
            hl_l.append(float(p_def.half_length))
            hw_l.append(float(p_def.half_width))
            rac_l.append(float(p_def.rear_axle_to_center))
    hl = torch.tensor(hl_l, dtype=torch.float64, device=device)[:, None, None]
    hw = torch.tensor(hw_l, dtype=torch.float64, device=device)[:, None, None]
    rac = torch.tensor(rac_l, dtype=torch.float64, device=device)[:, None, None]

    heading = states_pad[..., 2]
    c, s = heading.cos(), heading.sin()
    center = states_pad[..., :2] + rac[..., None] * torch.stack((c, s), dim=-1)

    def _off(lon, lat):
        return center + torch.stack((lon * c - lat * s, lon * s + lat * c), dim=-1)

    return torch.stack((_off(hl, hw), _off(-hl, hw), _off(-hl, -hw), _off(hl, -hw), center), dim=3)


def score_nurec_batch_gpu(
    states_list: Sequence[torch.Tensor],
    caches: Sequence,
    progress_distance_threshold: float = 5.0,
):
    """Cross-scene batched NuRec scorer returning `List[TorchPDMResult]`."""
    from navmax.full_scorer import TorchPDMResult, packed_observation_to, polygon_intersections_batch

    B = len(states_list)
    if B == 0:
        return []
    device = _resolve_device(states_list[0].device)
    gpu_nds = [get_nurec_gpu_data(c, device) for c in caches]
    counts = [int(s.shape[0]) for s in states_list]
    G_max = max(counts)
    T = int(states_list[0].shape[1])

    # Pad states [B, G_max, T, 11] once
    if all(c == G_max for c in counts):
        states_pad = torch.stack([s.to(torch.float64) for s in states_list], dim=0)
    else:
        states_pad = torch.zeros((B, G_max, T, 11), dtype=torch.float64, device=device)
        for i, s in enumerate(states_list):
            states_pad[i, :counts[i]] = s.to(torch.float64)

    coords_pad = _batched_state_to_coords(states_pad, gpu_nds)

    # Box-only fast intersection path (verified 100% of 26.01 & 26.04 scenes have no non-box non-red objects)
    use_box_only = not any(gnd.has_non_box_non_red for gnd in gpu_nds)
    if use_box_only:
        egos = [coords_pad[i, :counts[i], :, :4, :] for i in range(B)]
        hits_list = _nurec_box_intersections_batch(egos, gpu_nds)
        nc_pad, contact_t_pad, coll_t_pad = score_bumper_collision_batch_gpu(
            coords_pad, hits_list, gpu_nds, counts, box_only=True
        )
    else:
        packed = [packed_observation_to(c.packed_observation, device) for c in caches]
        egos = [coords_pad[i, :counts[i], :, :4, :] for i in range(B)]
        hits_list = polygon_intersections_batch(egos, packed)
        nc_pad, contact_t_pad, coll_t_pad = score_bumper_collision_batch_gpu(
            coords_pad, hits_list, gpu_nds, counts, box_only=False, packed_obs_list=packed
        )

    dac_pad = score_road_edge_dac_batch_gpu(states_pad, coords_pad, caches, gpu_nds, counts)
    ep_pad = score_gt_progress_batch_gpu(states_pad, contact_t_pad, gpu_nds, progress_distance_threshold)

    results = []
    inf_val = float("inf")
    for i in range(B):
        gi = counts[i]
        nc = nc_pad[i, :gi]
        dac = dac_pad[i, :gi]
        ep = ep_pad[i, :gi]
        coll_t = coll_t_pad[i, :gi]
        ones = torch.ones_like(nc)
        multi = torch.stack((nc, dac, ones, ones))
        weighted = torch.stack((ep, ones, ones, ones, torch.zeros_like(nc)))
        results.append(TorchPDMResult(
            multi, weighted, ep, coll_t,
            torch.full_like(coll_t, inf_val),
            nc * dac * ep, None, coords_pad[i, :gi], None,
        ))
    return results


def score_nurec_scene_gpu(
    states: torch.Tensor,
    cache,
    ego_coords: torch.Tensor,
    packed_obs,
    collision_hits: torch.Tensor,
    progress_distance_threshold: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score all proposals [G] of one NuRec scene on GPU (backward-compatible API).

    Returns (nc [G], dac [G], ep [G], contact_time_idcs [G], collision_time_idcs [G]).
    """
    gnd = get_nurec_gpu_data(cache, ego_coords.device)
    nc, contact_t, collision_t = score_bumper_collision_batch_gpu(
        ego_coords[None], [collision_hits], [gnd], [int(ego_coords.shape[0])],
        box_only=False, packed_obs_list=[packed_obs],
    )
    dac = score_road_edge_dac_batch_gpu(
        states[None], ego_coords[None], [cache], [gnd], [int(ego_coords.shape[0])]
    )
    ep = score_gt_progress_batch_gpu(
        states[None], contact_t, [gnd], progress_distance_threshold
    )
    return nc[0], dac[0], ep[0], contact_t[0], collision_t[0]
