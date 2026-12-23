"""Faster exact map containment for the CUDA EPDMS scorer, patched in by `install()`.

`navmax.map_scorer.points_in_map_polygons_batch` ray-casts every footprint point (candidates x 41 steps x 5) against
EVERY edge of the scene's map polygons. Only edges whose y-range reaches the point's height can cross its
horizontal ray or have the point on them, so this version buckets each map's edges into 1 m y-bands once (cached
per map object) and tests each point against its own band's edges only. The per-(point, edge) arithmetic and the
ring / component / polygon logic are the batch kernel's, line for line, so the result is bit-identical; an edge is
put in every band its [ymin - eps, ymax + eps] range touches, which keeps the boundary test exact too.

Nothing is patched on import: call `install()` (exported as `navmax.install_fast_map`) once per process before scoring.
It only patches `navmax.map_scorer`, never NAVSIM's own CPU scorer.
"""
import numpy as np
import torch

from navmax import map_scorer as G

BAND = 1.0                          # metres
POINT_CHUNK = 8192
CACHE_SIZE = 128
_cache = {}                         # id(packed map) -> (packed map, banded tensors), LRU; the object pins the id


def _banded(m, device, eps):
    """Band table of one packed map, built on the host with NumPy (no GPU syncs) and uploaded; a small LRU
    keeps the maps of the current batch (training shuffles scenes, so a large cache would rarely hit)."""
    hit = _cache.get(id(m))
    if hit is not None and hit[0] is m:
        _cache[id(m)] = _cache.pop(id(m))
        return hit[1]
    a, b = np.asarray(m.starts, np.float64), np.asarray(m.ends, np.float64)
    ylo = np.minimum(a[:, 1], b[:, 1]) - eps
    yhi = np.maximum(a[:, 1], b[:, 1]) + eps
    y0 = ylo.min()
    lo = np.floor((ylo - y0) / BAND).astype(np.int64)
    hi = np.floor((yhi - y0) / BAND).astype(np.int64)
    nb = int(hi.max()) + 1
    cnt = hi - lo + 1
    edge_ids = np.repeat(np.arange(len(a)), cnt)
    first = np.cumsum(cnt) - cnt
    band_ids = lo[edge_ids] + (np.arange(len(edge_ids)) - first[edge_ids])
    order = np.argsort(band_ids, kind="stable")
    band_ids, edge_ids = band_ids[order], edge_ids[order]
    per_band = np.bincount(band_ids, minlength=nb)
    start = np.cumsum(per_band) - per_band
    table = np.full((nb, int(per_band.max())), -1, np.int64)
    table[band_ids, np.arange(len(band_ids)) - start[band_ids]] = edge_ids
    dx, dy = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    t64 = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)  # noqa: E731
    i64 = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=device)  # noqa: E731
    s = dict(a=t64(a), b=t64(b), dx=t64(dx), dy=t64(dy), scale=t64(np.maximum(np.abs(dx), np.abs(dy)).clip(min=1.0)),
             xmin=t64(np.minimum(a[:, 0], b[:, 0])), xmax=t64(np.maximum(a[:, 0], b[:, 0])),
             ymin=t64(np.minimum(a[:, 1], b[:, 1])), ymax=t64(np.maximum(a[:, 1], b[:, 1])),
             edge_ring=i64(m.edge_ring), ring_component=i64(m.ring_component),
             ring_hole=torch.as_tensor(np.asarray(m.ring_is_hole, bool), device=device),
             component_polygon=i64(m.component_polygon), component_exterior=i64(m.component_exterior_ring),
             y0=float(y0), nb=nb, table=i64(table), R=m.num_rings, C=m.num_components, P=m.num_polygons)
    _cache[id(m)] = (m, s)
    while len(_cache) > CACHE_SIZE:
        _cache.pop(next(iter(_cache)))
    return s


def _contain(points, s, eps):
    """points [N, 2] float64 -> bool [N, num_polygons], the batch kernel's decision for one map."""
    N, R, C = points.shape[0], s["R"], s["C"]
    out = []
    for lo in range(0, N, POINT_CHUNK):
        p = points[lo:lo + POINT_CHUNK]
        n = p.shape[0]
        band = torch.floor((p[:, 1] - s["y0"]) / BAND).long()
        ok = (band >= 0) & (band < s["nb"])
        idx = s["table"][band.clamp(0, s["nb"] - 1)]                          # [n, M]
        valid = (idx >= 0) & ok[:, None]
        e = idx.clamp_min(0)
        ax, ay = s["a"][e, 0], s["a"][e, 1]
        bx, by = s["b"][e, 0], s["b"][e, 1]
        dx, dy, scale = s["dx"][e], s["dy"][e], s["scale"][e]
        px, py = p[:, 0:1], p[:, 1:2]
        cross = (px - ax) * dy - (py - ay) * dx
        within = ((px >= s["xmin"][e] - eps) & (px <= s["xmax"][e] + eps)
                  & (py >= s["ymin"][e] - eps) & (py <= s["ymax"][e] + eps))
        on_edge = (cross.abs() <= eps * scale) & within & valid
        crosses_y = ((ay > py) != (by > py)) & valid
        x_int = ax + (py - ay) * dx / torch.where(dy == 0, torch.ones_like(dy), dy)
        crossing = (crosses_y & (px < x_int)).to(torch.int16)
        ring = torch.where(valid, s["edge_ring"][e], torch.full_like(e, R))     # invalid -> spare column
        ring_cross = torch.zeros((n, R + 1), dtype=torch.int16, device=p.device)
        ring_bound = torch.zeros_like(ring_cross)
        ring_cross.scatter_add_(1, ring, crossing)
        ring_bound.scatter_add_(1, ring, on_edge.to(torch.int16))
        ring_cross, ring_bound = ring_cross[:, :R], ring_bound[:, :R].bool()
        ring_inside = ring_cross.remainder(2).bool() & ~ring_bound
        exterior = ring_inside[:, s["component_exterior"]]
        hole_or_boundary = (ring_inside | ring_bound) & s["ring_hole"]
        hole_hit = torch.zeros((n, C), dtype=torch.int16, device=p.device)
        hole_hit.scatter_add_(1, s["ring_component"].expand(n, -1), hole_or_boundary.to(torch.int16))
        component_inside = exterior & ~hole_hit.bool()
        polygon_count = torch.zeros((n, s["P"]), dtype=torch.int16, device=p.device)
        polygon_count.scatter_add_(1, s["component_polygon"].expand(n, -1), component_inside.to(torch.int16))
        out.append(polygon_count.bool())
    return torch.cat(out, 0)


def points_in_map_polygons_banded(points, drivable_maps, boundary_eps: float = 1e-10, point_chunk: int = 256):
    if len(points) != len(drivable_maps) or not points:
        if points or drivable_maps:
            raise ValueError("points and drivable_maps must have equal nonzero length")
        return []
    res = []
    for p, dm in zip(points, drivable_maps):
        m = getattr(dm, "_gpu_packed_polygon_map", None) or G._pack_polygon_map(dm)
        res.append(_contain(p.to(torch.float64), _banded(m, p.device, boundary_eps), boundary_eps))
    return res


_original = G.points_in_map_polygons_batch


def install():
    """Route the scorer's map containment through the banded kernel (score_map_metrics_batch looks the
    function up in the module at call time)."""
    G.points_in_map_polygons_batch = points_in_map_polygons_banded
    return _original


install_fast_map = install
