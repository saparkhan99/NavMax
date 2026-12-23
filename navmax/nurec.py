"""GPU-accelerated NuRec scoring rules for NavMax.

Implements the four NuRec-specific extensions on top of vanilla NAVSIM v2.2:
1. Per-scene vehicle parameters (body dimensions & wheelbase from the recorded rig).
2. Bumper-based at-fault collision (`_bumper_collision`), with exact
   Minkowski-sum rounded-rectangle intersection on GPU.
3. Road-edge drivable area compliance (`_road_edge_compliance`), with 3D road-level
   resolution (overpasses/decks) and nearby-lane containment rescue.
4. GT-path 4 m corridor progress (`_gt_progress`), with first-contact and lateral
   corridor cutoffs and 80% full-mark normalization.

Vanilla NAVSIM scenes carry ``nurec_data = None`` and bypass this module completely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

VEHICLE_CORNER_ROUNDNESS = 0.5
ROAD_EDGE_CONTACT_M = 1e-3
ROAD_EDGE_ELEVATION_GATE_M = 3.0
NEAR_SURFACE_FOR_LEVEL_M = 25.0
NEARBY_LANE_RADIUS_M = 6.0
GT_LATERAL_LIMIT_M = 4.0
GT_LONGITUDINAL_FREE_M = 4.0
PROGRESS_FULL_MARK_RATIO = 0.8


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
            # Compute cumulative station along polyline vertices and interpolate z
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

    # Build obs_actor_radius aligned with navmax.full_scorer.pack_observation token_index order.
    obs = cache.observation
    token_to_idx = {}
    radii = []
    unique_objects = getattr(obs, "unique_objects", {})
    red_light_token = getattr(obs, "red_light_token", "red_light")
    for t in range(horizon):
        frame = obs[t]
        for tok in frame.tokens:
            if tok not in token_to_idx:
                token_to_idx[tok] = len(radii)
                if red_light_token in tok or tok not in unique_objects:
                    radii.append(0.0)
                else:
                    box = unique_objects[tok].box
                    radii.append(VEHICLE_CORNER_ROUNDNESS * min(float(box.length), float(box.width)) / 2.0)

    # GT path in world coordinates + final world heading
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


# --------------------------------------------------------------------------------------------------------------------
# Exact GPU geometric primitives (float64)
# --------------------------------------------------------------------------------------------------------------------

def _seg_to_seg_dist2(a0: torch.Tensor, a1: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance between pairs of 2D line segments (broadcastable [..., 2])."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    # Check proper intersection first (2D cross products)
    denom = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    w_x_v = w[..., 0] * v[..., 1] - w[..., 1] * v[..., 0]
    w_x_u = w[..., 0] * u[..., 1] - w[..., 1] * u[..., 0]
    non_par = denom.abs() > 1e-12
    safe_d = torch.where(non_par, denom, torch.ones_like(denom))
    s_int = -w_x_v / safe_d
    t_int = -w_x_u / safe_d
    intersects = non_par & (s_int >= 0.0) & (s_int <= 1.0) & (t_int >= 0.0) & (t_int <= 1.0)

    # Point-to-segment squared distances for all 4 endpoints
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
    e = torch.roll(quad, -1, dims=-2) - quad          # [..., 4, 2]
    d = pts[..., None, :] - quad                      # [..., 4, 2]
    cross = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]  # [..., 4]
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
    # All 4x4 edge pairs -> [..., 4, 4]
    d2 = _seg_to_seg_dist2(
        a0[..., :, None, :], a1[..., :, None, :],
        b0[..., None, :, :], b1[..., None, :, :],
    ).amin(dim=(-2, -1))
    # Check vertex containment (one quad fully inside the other)
    in_b = _point_in_convex_quad(quad_a[..., 0, :], quad_b)
    in_a = _point_in_convex_quad(quad_b[..., 0, :], quad_a)
    return torch.where(in_a | in_b, torch.zeros_like(d2), d2.clamp_min(0.0).sqrt())


def _erode_rect_coords(coords4: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Erode oriented rectangles [..., 4, 2] inward by ``radius`` [...] (exact Minkowski inner rect)."""
    c = coords4.mean(dim=-2, keepdim=True)
    # Edges v1-v0 and v3-v0 span the two orthogonal axes of any rectangle (regardless of winding)
    e0 = coords4[..., 1, :] - coords4[..., 0, :]
    e1 = coords4[..., 3, :] - coords4[..., 0, :]
    h0 = torch.linalg.vector_norm(e0, dim=-1, keepdim=True).clamp_min(1e-12) * 0.5
    h1 = torch.linalg.vector_norm(e1, dim=-1, keepdim=True).clamp_min(1e-12) * 0.5
    u0 = e0 / (2.0 * h0)
    u1 = e1 / (2.0 * h1)
    r = radius[..., None]
    h0_in = (h0 - r).clamp_min(0.0)
    h1_in = (h1 - r).clamp_min(0.0)
    # Reconstruct 4 corners in matching cyclic order
    s0 = torch.tensor([-1.0, 1.0, 1.0, -1.0], dtype=coords4.dtype, device=coords4.device)
    s1 = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=coords4.dtype, device=coords4.device)
    return c + s0[:, None] * (h0_in * u0)[..., None, :] + s1[:, None] * (h1_in * u1)[..., None, :]


# --------------------------------------------------------------------------------------------------------------------
# Rule 2: NuRec bumper collision (GPU)
# --------------------------------------------------------------------------------------------------------------------

def score_bumper_collision_gpu(
    ego_coords: torch.Tensor,
    packed_obs,
    collision_hits: torch.Tensor,
    ego_radius: float,
    obs_actor_radius: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU port of NuRec ``PDMScorer._bumper_collision``.

    :param ego_coords: [G, T, 5, 2] (FL, RL, RR, FR, CENTER) in float64
    :param packed_obs: PackedObservation on GPU
    :param collision_hits: [G, T, O] bool from rectangle intersection screen
    :param ego_radius: VEHICLE_CORNER_ROUNDNESS * min(length, width) / 2
    :param obs_actor_radius: [K] float64 actor corner rounding radii
    :return: (nc [G], contact_time_idcs [G], collision_time_idcs [G])
    """
    device = ego_coords.device
    G, T = ego_coords.shape[:2]
    nc = torch.ones(G, dtype=torch.float64, device=device)
    contact_t = torch.full((G,), float("inf"), dtype=torch.float64, device=device)
    collision_t = torch.full((G,), float("inf"), dtype=torch.float64, device=device)

    valid_hits = collision_hits & packed_obs.object_valid[None] & (~packed_obs.red_light[None])
    if not valid_hits.any():
        return nc, contact_t, collision_t

    idx = valid_hits.nonzero(as_tuple=False)  # [M, 3] -> (g, t, o)
    g_idx, t_idx, o_idx = idx[:, 0], idx[:, 1], idx[:, 2]

    ego_rect = ego_coords[g_idx, t_idx, :4, :]                 # [M, 4, 2]
    other_rect = packed_obs.vertices[t_idx, o_idx, :4, :]      # [M, 4, 2]
    tok_idx = packed_obs.token_index[t_idx, o_idx]             # [M]
    r_table = torch.as_tensor(obs_actor_radius, dtype=torch.float64, device=device)
    if len(r_table):
        r_other = torch.where(tok_idx < len(r_table), r_table[tok_idx.clamp_max(len(r_table) - 1)], torch.zeros_like(tok_idx, dtype=torch.float64))
    else:
        r_other = torch.zeros_like(tok_idx, dtype=torch.float64)
    r_ego_t = torch.full_like(r_other, ego_radius)

    inner_ego = _erode_rect_coords(ego_rect, r_ego_t)
    inner_other = _erode_rect_coords(other_rect, r_other)
    body_dist = _quad_to_quad_dist(inner_ego, inner_other)
    # Rounded bodies intersect iff distance between eroded inner rects <= r_ego + r_other
    # Small tolerance matches Shapely's polygonal circle buffer approximation (quad_segs=16).
    touches = body_dist <= (r_ego_t + r_other + 1e-9)
    if not touches.any():
        return nc, contact_t, collision_t

    g_c = g_idx[touches]
    t_c = t_idx[touches]
    ego_c = ego_rect[touches]
    inner_other_c = inner_other[touches]
    r_other_c = r_other[touches]

    # First contact of any kind (including rear bumper) stops progress
    contact_t.scatter_reduce_(0, g_c, t_c.to(torch.float64), reduce="amin", include_self=True)

    # Front bumper = [FL, FR] = corners [0, 3]; Rear bumper = [RL, RR] = corners [1, 2]
    front_dist = _seg_to_quad_dist(ego_c[:, 0, :], ego_c[:, 3, :], inner_other_c)
    rear_dist = _seg_to_quad_dist(ego_c[:, 1, :], ego_c[:, 2, :], inner_other_c)
    front_hit = front_dist <= (r_other_c + 1e-9)
    rear_hit = rear_dist <= (r_other_c + 1e-9)
    at_fault = front_hit | (~rear_hit)

    if at_fault.any():
        g_af = g_c[at_fault]
        t_af = t_c[at_fault]
        nc[g_af] = 0.0
        collision_t.scatter_reduce_(0, g_af, t_af.to(torch.float64), reduce="amin", include_self=True)

    return nc, contact_t, collision_t


# --------------------------------------------------------------------------------------------------------------------
# Rule 3: Road-edge DAC + 3D road levels (GPU)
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
    # Valid segment start indices are all indices except the last vertex of each polyline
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
    """Vectorized GPU port of ``_body_level`` + ``_surface_height_under`` for all [G_h, T, 2] centres.

    Returns ``surface_z [G_h, T]`` (NaN where no surface is within NEAR_SURFACE_FOR_LEVEL_M).
    Zero CPU-GPU syncs.
    """
    device = centres.device
    G_h, T = centres.shape[:2]
    if len(s_a) == 0 or num_surfs == 0:
        return torch.full((G_h, T), float("nan"), dtype=torch.float64, device=device)

    ab = s_b - s_a                                         # [S_seg, 2]
    l2 = (ab * ab).sum(-1).clamp_min(1e-24)                # [S_seg]
    dz = s_zb - s_za                                       # [S_seg]

    def _point_to_surfs(pts: torch.Tensor):
        """For pts [N, 2], return (min_dist [N, S], height_at_min [N, S]) per surface polyline."""
        N = pts.shape[0]
        surf_d = torch.full((N, num_surfs), float("inf"), dtype=torch.float64, device=device)
        surf_z = torch.full((N, num_surfs), float("nan"), dtype=torch.float64, device=device)
        # Chunk over points to bound [C, S_seg] memory
        chunk = max(1, min(N, 256))
        for lo in range(0, N, chunk):
            hi = min(lo + chunk, N)
            p = pts[lo:hi]                                 # [C, 2]
            d = p[:, None, :] - s_a[None, :, :]            # [C, S_seg, 2]
            t = (d * ab[None, :, :]).sum(-1).div(l2[None, :]).clamp(0.0, 1.0)
            proj = s_a[None, :, :] + t[..., None] * ab[None, :, :]
            dist = torch.linalg.vector_norm(p[:, None, :] - proj, dim=-1)  # [C, S_seg]
            z_hit = s_za[None, :] + t * dz[None, :]        # [C, S_seg]
            # Mask out segments > NEAR_SURFACE_FOR_LEVEL_M
            inf = torch.full_like(dist, float("inf"))
            dist_m = torch.where(dist <= NEAR_SURFACE_FOR_LEVEL_M, dist, inf)
            # Reduce min distance per surface line using scatter_reduce_
            idx_exp = s_lid[None, :].expand(hi - lo, -1)
            md = torch.full((hi - lo, num_surfs), float("inf"), dtype=torch.float64, device=device)
            md.scatter_reduce_(1, idx_exp, dist_m, reduce="amin", include_self=True)
            # Pick z of the winning segment per surface (ties broken arbitrarily by last match)
            is_best = (dist_m == md.gather(1, idx_exp)) & torch.isfinite(dist_m)
            # Scatter z where is_best
            mz = torch.full((hi - lo, num_surfs), float("nan"), dtype=torch.float64, device=device)
            if is_best.any():
                b_rc = is_best.nonzero(as_tuple=False)
                mz[b_rc[:, 0], s_lid[b_rc[:, 1]]] = z_hit[b_rc[:, 0], b_rc[:, 1]]
            surf_d[lo:hi] = md
            surf_z[lo:hi] = mz
        return surf_d, surf_z

    def _pick_z(md: torch.Tensor, mz: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
        """md, mz: [N, S]; expected: [N] (NaN if None). Returns picked z [N] (NaN if none)."""
        valid = torch.isfinite(md)
        has_exp = torch.isfinite(expected)[:, None]
        has_h = torch.isfinite(mz)
        wrong_lvl = has_exp & has_h & ((mz - expected[:, None]).abs() > ROAD_EDGE_ELEVATION_GATE_M)
        # Lexicographic key (wrong_lvl, gap): add 1e6 penalty when wrong_lvl is True
        score = torch.where(valid, md + wrong_lvl.to(torch.float64) * 1e6, torch.full_like(md, float("inf")))
        best_s = score.argmin(dim=1)
        best_ok = torch.isfinite(score.gather(1, best_s[:, None]).squeeze(1))
        picked = mz.gather(1, best_s[:, None]).squeeze(1)
        return torch.where(best_ok, picked, torch.full_like(picked, float("nan")))

    # Seed ego_level at t=0
    d0, z0 = _point_to_surfs(ego_t0_xy[None, :])
    ego_lvl = _pick_z(d0, z0, torch.tensor([float("nan")], dtype=torch.float64, device=device)).expand(G_h)

    # Precompute surface distances & heights for all [G_h * T] points in one batched GPU pass
    all_d, all_z = _point_to_surfs(centres.reshape(-1, 2))
    all_d = all_d.reshape(G_h, T, num_surfs)
    all_z = all_z.reshape(G_h, T, num_surfs)

    # Walk t = 0..T-1 vectorized across all G_h proposals (41 tiny GPU ops, zero CPU syncs)
    out_z = torch.empty((G_h, T), dtype=torch.float64, device=device)
    lvl = ego_lvl.clone()
    for t in range(T):
        res = _pick_z(all_d[:, t, :], all_z[:, t, :], lvl)
        out_z[:, t] = res
        lvl = torch.where(torch.isfinite(res), res, lvl)
    return out_z


def _rounded_body_in_lanes(ego_rect_np: np.ndarray, ego_radius: float, lane_polys: List[Polygon],
                           lane_bboxes: np.ndarray) -> bool:
    """Exact Shapely check for the rare (<5%) bodies that hit an on-level road edge."""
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
    nearby = [lane_polys[i] for i in idxs if lane_polys[i].intersects(buf)]
    if any(lane.contains(body) for lane in nearby):
        return True
    if len(nearby) > 1 and unary_union(nearby).contains(body):
        return True
    return False


def _extract_lane_polygons(cache) -> Tuple[List[Polygon], np.ndarray]:
    """Reconstruct Shapely lane polygons from V4SceneCache's packed polygon map (lazy, only on edge hits)."""
    pm = cache.drivable_area_map._gpu_packed_polygon_map
    lane_indices = set(cache.map_polygon_indices.get("lane", ()))
    if not lane_indices:
        return [], np.zeros((0, 4), dtype=np.float64)

    # Identify rings belonging to lane polygons
    wanted_rings = set()
    for r_idx in range(pm.num_rings):
        comp = int(pm.ring_component[r_idx])
        if int(pm.component_polygon[comp]) in lane_indices:
            wanted_rings.add(r_idx)
    if not wanted_rings:
        return [], np.zeros((0, 4), dtype=np.float64)

    # Slice contiguous edge runs per ring (edges are packed ring-by-ring in _pack_polygon_map)
    ext_by_comp = {}
    holes_by_comp = {}
    er = pm.edge_ring
    starts = pm.starts
    # Find ring boundaries in edge_ring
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


def score_road_edge_dac_gpu(
    states: torch.Tensor,
    ego_coords: torch.Tensor,
    cache,
    ego_radius: float,
) -> torch.Tensor:
    """Exact GPU port of NuRec ``PDMScorer._road_edge_compliance``."""
    device = ego_coords.device
    G, T = ego_coords.shape[:2]
    dac = torch.ones(G, dtype=torch.float64, device=device)
    nd: NuRecSceneData = cache.nurec_data
    if len(nd.edge_coords) == 0:
        return dac

    e_a, e_b, e_za, e_zb, e_lid = _build_segment_arrays(
        nd.edge_coords, nd.edge_offsets, nd.edge_z, nd.edge_has_profile, device
    )
    if len(e_a) == 0:
        return dac

    # Bulk screen + exact rounded-body distance to all road-edge segments on GPU
    ego_rects = ego_coords[..., :4, :]  # [G, T, 4, 2]
    r_t = torch.full((G, T), ego_radius, dtype=torch.float64, device=device)
    inner_ego = _erode_rect_coords(ego_rects, r_t)  # [G, T, 4, 2]

    # AABB pre-filter per body vs edge segments
    # For G*T bodies (~123..168k), chunk over bodies to bound memory
    flat_inner = inner_ego.reshape(-1, 4, 2)        # [N, 4, 2]
    flat_rect = ego_rects.reshape(-1, 4, 2)         # [N, 4, 2]
    N = flat_inner.shape[0]
    thresh = ego_radius + ROAD_EDGE_CONTACT_M

    # Segment AABBs [E_seg]
    seg_xmin = torch.minimum(e_a[:, 0], e_b[:, 0])
    seg_xmax = torch.maximum(e_a[:, 0], e_b[:, 0])
    seg_ymin = torch.minimum(e_a[:, 1], e_b[:, 1])
    seg_ymax = torch.maximum(e_a[:, 1], e_b[:, 1])

    hit_body_indices = []
    hit_seg_indices = []
    chunk = max(1, min(N, 512))
    for lo in range(0, N, chunk):
        hi = min(lo + chunk, N)
        b_in = flat_inner[lo:hi]                    # [C, 4, 2]
        bx0 = b_in[:, :, 0].min(dim=1).values - thresh
        bx1 = b_in[:, :, 0].max(dim=1).values + thresh
        by0 = b_in[:, :, 1].min(dim=1).values - thresh
        by1 = b_in[:, :, 1].max(dim=1).values + thresh
        ov = (seg_xmax[None, :] >= bx0[:, None]) & (seg_xmin[None, :] <= bx1[:, None]) & \
             (seg_ymax[None, :] >= by0[:, None]) & (seg_ymin[None, :] <= by1[:, None])
        if not ov.any():
            continue
        pairs = ov.nonzero(as_tuple=False)          # [P, 2] -> (local_body, seg_idx)
        lb, si = pairs[:, 0], pairs[:, 1]
        d = _seg_to_quad_dist(e_a[si], e_b[si], b_in[lb])
        close = d < thresh
        if close.any():
            hit_body_indices.append(lb[close] + lo)
            hit_seg_indices.append(si[close])

    if not hit_body_indices:
        return dac

    hit_b_t = torch.cat(hit_body_indices)           # [M]
    hit_s_t = torch.cat(hit_seg_indices)            # [M]

    # Check if the scene has >3 m vertical span (bridges/overpasses); if flat, every edge is guaranteed on-level!
    valid_ez = nd.edge_z[np.isfinite(nd.edge_z)]
    valid_sz = nd.surf_z[np.isfinite(nd.surf_z)]
    all_z = np.concatenate([valid_ez, valid_sz]) if (len(valid_ez) and len(valid_sz)) else np.zeros(0)
    needs_level_check = (len(all_z) > 0) and (float(all_z.max() - all_z.min()) > ROAD_EDGE_ELEVATION_GATE_M)

    if needs_level_check:
        # Vectorized 3D road-level filter on GPU (zero CPU-GPU syncs!)
        s_a, s_b, s_za, s_zb, s_lid = _build_segment_arrays(
            nd.surf_coords, nd.surf_offsets, nd.surf_z, nd.surf_has_profile, device
        )
        num_surfs = max(0, len(nd.surf_offsets) - 1)
        centres = ego_coords[..., 4, :]             # [G, T, 2]
        hit_props = torch.unique(hit_b_t // T)      # [G_h]
        # Map global prop_idx -> compact index in [0..G_h-1]
        prop_map = torch.full((G,), -1, dtype=torch.long, device=device)
        prop_map[hit_props] = torch.arange(len(hit_props), device=device)
        surf_z_gh = _resolve_body_levels_gpu(
            centres[hit_props], states[0, 0, :2], s_a, s_b, s_za, s_zb, s_lid, num_surfs
        )  # [G_h, T]

        # Read surface_z and edge_z for every hit (body, seg) pair on GPU
        h_prop = hit_b_t // T
        h_t = hit_b_t % T
        h_surf_z = surf_z_gh[prop_map[h_prop], h_t]  # [M]
        h_pt = centres[h_prop, h_t]                  # [M, 2]
        ea_h, eb_h = e_a[hit_s_t], e_b[hit_s_t]
        ab_h = eb_h - ea_h
        l2_h = (ab_h * ab_h).sum(-1).clamp_min(1e-24)
        u_h = ((h_pt - ea_h) * ab_h).sum(-1).div(l2_h).clamp(0.0, 1.0)
        h_edge_z = e_za[hit_s_t] + u_h * (e_zb[hit_s_t] - e_za[hit_s_t])
        on_level = (~torch.isfinite(h_surf_z)) | (~torch.isfinite(h_edge_z)) | \
                   ((h_edge_z - h_surf_z).abs() <= ROAD_EDGE_ELEVATION_GATE_M)
        hit_b_t = hit_b_t[on_level]
        if len(hit_b_t) == 0:
            return dac

    # Deduplicate on-level hit bodies
    uniq_hit_b = torch.unique(hit_b_t)

    # Fast GPU pre-screen for lane containment:
    # A rounded body can only be contained in the union of nearby lanes if its 4 eroded inner corners
    # AND 4 outer edge midpoints all lie inside at least one lane polygon.
    lane_indices = cache.map_polygon_indices.get("lane", ())
    if lane_indices:
        from navmax.map_scorer import points_in_map_polygons_batch
        r_hit = flat_rect[uniq_hit_b]                         # [H, 4, 2]
        in_hit = flat_inner[uniq_hit_b]                       # [H, 4, 2]
        mids = 0.5 * (r_hit + torch.roll(r_hit, -1, dims=1))  # [H, 4, 2]
        sample_pts = torch.cat([in_hit, mids], dim=1).reshape(-1, 2)  # [H*8, 2]
        in_poly = points_in_map_polygons_batch([sample_pts], [cache.drivable_area_map])[0]  # [H*8, P]
        lane_idx_t = torch.as_tensor(lane_indices, dtype=torch.long, device=device)
        all_8_in = in_poly[:, lane_idx_t].any(dim=1).reshape(len(uniq_hit_b), 8).all(dim=1)  # [H]

        # Bodies that failed the GPU 8-point check immediately fail DAC on GPU (no Shapely!)
        def_fail = uniq_hit_b[~all_8_in]
        if len(def_fail):
            dac[def_fail // T] = 0.0

        # Only bodies where all 8 points are in lanes AND proposal hasn't already failed DAC need Shapely
        maybe_b = uniq_hit_b[all_8_in]
        if len(maybe_b):
            still_alive = dac[maybe_b // T] > 0.5
            maybe_b = maybe_b[still_alive]
        if len(maybe_b):
            lane_polys, lane_bboxes = _extract_lane_polygons(cache)
            rect_np = flat_rect[maybe_b].cpu().numpy()
            props_np = (maybe_b // T).cpu().numpy()
            for r_np, prop_idx in zip(rect_np, props_np):
                if dac[prop_idx].item() == 0.0:
                    continue
                if not _rounded_body_in_lanes(r_np, ego_radius, lane_polys, lane_bboxes):
                    dac[prop_idx] = 0.0
    else:
        dac[uniq_hit_b // T] = 0.0

    return dac


# --------------------------------------------------------------------------------------------------------------------
# Rule 4: GT-path 4 m corridor progress (GPU)
# --------------------------------------------------------------------------------------------------------------------

def _polyline_station_and_offset_torch(poly: torch.Tensor, pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized arc-length station and perpendicular offset on GPU (exact port of NuRec)."""
    a = poly[:-1]                                           # [S, 2]
    ab = poly[1:] - a                                       # [S, 2]
    seg_len2 = (ab * ab).sum(-1)                            # [S]
    seg_len = seg_len2.clamp_min(0.0).sqrt()                # [S]
    cum = torch.cat([torch.zeros(1, dtype=poly.dtype, device=poly.device), torch.cumsum(seg_len, dim=0)])
    flat = pts.reshape(-1, 2)                               # [N, 2]
    d = flat[:, None, :] - a[None, :, :]                    # [N, S, 2]
    t = (d * ab[None, :, :]).sum(-1) / seg_len2.clamp_min(1e-12)[None, :]
    t = t.clamp(0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * ab[None, :, :]
    dist = torch.linalg.vector_norm(flat[:, None, :] - proj, dim=-1)  # [N, S]
    best = dist.argmin(dim=1)
    rows = torch.arange(flat.shape[0], device=poly.device)
    offset = dist[rows, best]
    station = cum[best] + t[rows, best] * seg_len[best]
    return station.reshape(pts.shape[:-1]), offset.reshape(pts.shape[:-1])


def score_gt_progress_gpu(
    states: torch.Tensor,
    contact_time_idcs: torch.Tensor,
    gt_path_np: np.ndarray,
    gt_end_heading: Optional[float],
    progress_distance_threshold: float = 5.0,
    lateral_mode: str = "zero",
    lateral_scan: str = "full",
) -> torch.Tensor:
    """Exact GPU port of NuRec ``PDMScorer._gt_progress``."""
    device = states.device
    G, T = states.shape[:2]
    gt_poly = torch.as_tensor(gt_path_np, dtype=torch.float64, device=device)
    seg_lens = torch.linalg.vector_norm(gt_poly[1:] - gt_poly[:-1], dim=-1)
    length = float(seg_lens.sum().item())
    if length < progress_distance_threshold:
        return torch.ones(G, dtype=torch.float64, device=device)

    # Extend GT path by GT_LONGITUDINAL_FREE_M along gt_end_heading
    ext_poly = gt_poly
    if len(gt_poly) >= 2:
        if gt_end_heading is not None:
            u = torch.tensor([np.cos(gt_end_heading), np.sin(gt_end_heading)], dtype=torch.float64, device=device)
        else:
            d = gt_poly[-1] - gt_poly[-2]
            n = float(torch.linalg.vector_norm(d).item())
            u = d / n if n > 1e-9 else None
        if u is not None:
            tip = gt_poly[-1] + u * GT_LONGITUDINAL_FREE_M
            ext_poly = torch.cat([gt_poly, tip[None, :]], dim=0)

    ext_len = float(torch.linalg.vector_norm(ext_poly[1:] - ext_poly[:-1], dim=-1).sum().item())
    centres = states[:, :, :2].to(torch.float64)  # rear-axle (x, y)
    ext_station, ext_offset = _polyline_station_and_offset_torch(ext_poly, centres)  # [G, T]
    gt_station, _ = _polyline_station_and_offset_torch(gt_poly, centres)             # [G, T]

    start = gt_station[:, 0]                                   # [G]
    remaining = length - start                                 # [G]
    short_rem = remaining < progress_distance_threshold

    # Last valid time_idx from first contact (inf -> T - 1)
    t_contact = torch.where(
        torch.isfinite(contact_time_idcs),
        contact_time_idcs.to(torch.long).clamp(0, T - 1),
        torch.full((G,), T - 1, dtype=torch.long, device=device),
    )

    # Scan 0..scan_end for either past_the_end (ext_station >= ext_len - 1e-6) or corridor exit (ext_offset >= 4.0)
    t_grid = torch.arange(T, device=device)[None, :]           # [1, T]
    if lateral_scan == "full":
        in_window = torch.ones((G, T), dtype=torch.bool, device=device)
    else:
        in_window = t_grid <= t_contact[:, None]               # [G, T]
    is_past = in_window & (ext_station >= ext_len - 1e-6)
    is_exit = in_window & (~is_past) & (ext_offset >= GT_LATERAL_LIMIT_M)

    # First timestep of each event (T if never)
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
# Unified NuRec scene scorer (NC x DAC x EP)
# --------------------------------------------------------------------------------------------------------------------

def score_nurec_scene_gpu(
    states: torch.Tensor,
    cache,
    ego_coords: torch.Tensor,
    packed_obs,
    collision_hits: torch.Tensor,
    progress_distance_threshold: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score all proposals [G] of one NuRec scene on GPU.

    Returns (nc [G], dac [G], ep [G], contact_time_idcs [G], collision_time_idcs [G]).
    """
    vp = getattr(cache, "vehicle_params", None)
    if vp is not None:
        width, length = vp[0], vp[1]
    else:
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        p = get_pacifica_parameters()
        width, length = float(p.width), float(p.length)
    ego_radius = VEHICLE_CORNER_ROUNDNESS * min(length, width) / 2.0

    nd: NuRecSceneData = cache.nurec_data
    nc, contact_t, collision_t = score_bumper_collision_gpu(
        ego_coords, packed_obs, collision_hits, ego_radius, nd.obs_actor_radius
    )
    dac = score_road_edge_dac_gpu(states, ego_coords, cache, ego_radius)
    if nd.gt_path is not None and len(nd.gt_path) >= 2:
        ep = score_gt_progress_gpu(
            states, contact_t, nd.gt_path, nd.gt_end_heading, progress_distance_threshold
        )
    else:
        ep = torch.ones(states.shape[0], dtype=torch.float64, device=states.device)
    return nc, dac, ep, contact_t, collision_t
