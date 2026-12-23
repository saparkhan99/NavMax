"""
EPDMS reward on the GPU (exact NAVSIM-v2 simulation + scoring) for reinforcement learning of driving policies.

Per scene: the PDM-Closed reference proposal, the logged human trajectory and the G sampled ego trajectories are
simulated together (LQR tracker + kinematic bicycle, 8 poses -> 41 states); every metric is the NAVSIM v2 one, against
the logged (non-reactive) agents of the scene's record. Aggregation follows the official navtest contract:
- EP normalised per candidate against the PDM reference only (as NAVSIM's independent per-trajectory calls, not
  across the group);
- the human penalty filter (a metric the human fails is set to 1 for the candidates; EP and HC are not filtered);
- EPDMS = NC * DAC * DDC * TLC * (5 EP + 5 TTC + 2 LK + 2 HC + 2 EC) / 16, or / 14 without EC;
- EC (two-frame extended comfort) against the policy's own trajectory on the previous frame of the log
  (`prev_ego`, frames index `prev` / `prev_dt`), as NAVSIM pairs adjacent frames; frames without a predecessor drop EC
  (/ 14).

Nothing is patched on import: call `navmax.install_fast_map()` once per process for the banded map kernel
(bit-identical results, faster).
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorerConfig

from navmax.full_scorer import (
    _ttc_projected_geometry, history_comfort_batch, mark_initial_ego_intersections, packed_observation_to,
    polygon_intersections_batch, progress_on_centerlines_batch, score_scene_full_gpu, two_frame_extended_comfort_gpu)
from navmax.map_scorer import score_map_metrics_batch, state_array_to_coords_torch
from navmax.records import PackedSceneReader
from navmax.simulator import TorchPDMSimulator, interpolate_relative_poses_torch

SUBSCORES = ("NC", "DAC", "DDC", "TLC", "EP", "TTC", "LK", "HC", "EC")
WEIGHTS = {"EP": 5.0, "TTC": 5.0, "LK": 2.0, "HC": 2.0, "EC": 2.0}
NUM_POSES, RATIO, HORIZON = 8, 5, 41


class EPDMSReward:
    """
    records: directory of tensor records (`navmax.records`, `tools/build_records.py`), with `tokens.pt`.
    frames: frame index npz (`tools/build_frame_index.py`): tokens, prev (previous frame's token, "" if none), prev_dt.
        Needed only for extended comfort; with None no scene has a previous frame, so EC is skipped (/ 14).
    agents: "gt" = the logged agents of the record (the evaluation's world); the only supported value.
    device: torch device of simulation and scoring. load_workers: threads reading records.
    score_chunk: scenes per batched scorer call (sets memory; scores are identical for any value).
    use_ec: score two-frame extended comfort when `prev_ego` holds the scene's previous frame.

    The attributes `reader` (any object with `get(token)` / `__contains__`), `prev` ({token: (prev token, dt)}),
    `pool` and `score_chunk` may be replaced after construction (e.g. `navmax.records.ResidentReader`).
    """

    def __init__(self, records: str, frames: Optional[str] = None, agents: str = "gt", device: str = "cuda", load_workers: int = 16,
                 score_chunk: int = 8, use_ec: bool = True, nurec_mode: str = "auto",
                 simulator: str = "pdm"):
        if agents != "gt":
            raise ValueError(f"agents={agents!r}: only the logged agents ('gt') are supported")
        if nurec_mode not in ("auto", "vanilla", "nurec"):
            raise ValueError(f"nurec_mode={nurec_mode!r}: expected 'auto', 'vanilla', or 'nurec'")
        if simulator not in ("pdm", "nurec_mpc"):
            raise ValueError(f"simulator={simulator!r}: expected 'pdm' or 'nurec_mpc'")
        self.agents, self.device, self.score_chunk, self.use_ec = agents, torch.device(device), score_chunk, use_ec
        self.nurec_mode = nurec_mode
        self.simulator_kind = simulator
        self.reader = PackedSceneReader(records, lru_size=512)
        self.prev = {}
        if frames is not None:
            index = np.load(frames, allow_pickle=True)
            self.prev = {str(t): (str(p), float(d)) for t, p, d in zip(index["tokens"], index["prev"], index["prev_dt"])
                         if p}
        self.config = PDMScorerConfig(human_penalty_filter=False)
        self.sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        if simulator == "nurec_mpc":
            from navmax.mpc_simulator import TorchNuRecMPCSimulator
            self.simulator = TorchNuRecMPCSimulator(self.sampling, device=str(self.device))
        else:
            self.simulator = TorchPDMSimulator(self.sampling, device=str(self.device))
        self.pool = ThreadPoolExecutor(max_workers=load_workers)

    def previous(self, token: str):
        return self.prev.get(token)

    def _load(self, tokens):
        return list(self.pool.map(self.reader.get, tokens))

    def _requested(self, cache, candidates: torch.Tensor):
        """[PDM reference, human, candidates] requested states [2 + G, 41, 11]."""
        initial = torch.as_tensor(cache.initial_state, dtype=torch.float64, device=self.device)
        rows = [torch.as_tensor(cache.pdm_requested_states, dtype=torch.float64, device=self.device)[None]]
        rows.append(interpolate_relative_poses_torch(
            torch.as_tensor(cache.human_relative_poses, dtype=torch.float64, device=self.device)[None],
            initial[None], initial_time_us=[int(cache.initial_time_us)]))
        rows.append(interpolate_relative_poses_torch(
            candidates.double(), initial[None].expand(len(candidates), -1),
            initial_time_us=[int(cache.initial_time_us)] * len(candidates)))
        return torch.cat(rows), initial

    def _interpolate_per_scene(self, rel_poses: torch.Tensor, initials: torch.Tensor,
                               initial_time_us: Sequence[int], source_interval: float = 0.5,
                               target_interval: float = 0.1) -> torch.Tensor:
        """Exact batched port of `interpolate_relative_poses_torch` over `[B, M, 8, 3]`.

        Builds the tiny microsecond rounding grid only ONCE per scene (`B` iterations,
        never `B * M`), keeping exact timestamp rounding parity with NAVSIM.
        """
        b, m, source_count = rel_poses.shape[:3]
        rel = rel_poses.to(dtype=torch.float64)
        init = initials.to(device=rel.device, dtype=torch.float64)
        heading = init[:, 2]
        c, s = heading.cos()[:, None, None], heading.sin()[:, None, None]
        x, y = rel[..., 0], rel[..., 1]
        abs_p = torch.empty_like(rel)
        abs_p[..., 0] = init[:, None, None, 0] + x * c - y * s
        abs_p[..., 1] = init[:, None, None, 1] + x * s + y * c
        dh = rel[..., 2] + heading[:, None, None]
        abs_p[..., 2] = torch.atan2(torch.sin(dh), torch.cos(dh))
        source_pose = torch.cat((init[:, None, None, :3].expand(b, m, 1, 3), abs_p), dim=2)  # [B, M, 9, 3]

        target_count = int(round(source_count * source_interval / target_interval)) + 1
        src_us_np = np.empty((b, source_count + 1), dtype=np.int64)
        qry_us_np = np.empty((b, target_count), dtype=np.int64)
        s_idx = np.arange(source_count, dtype=np.float64) + 1.0
        q_idx = np.arange(target_count, dtype=np.float64)
        for i, val in enumerate(initial_time_us):
            sec = int(val) / 1e6
            src_us_np[i, 0] = int(val)
            src_us_np[i, 1:] = ((s_idx * source_interval + sec) * 1e6).astype(np.int64)
            qry_us_np[i] = ((q_idx * target_interval + sec) * 1e6).astype(np.int64)
        src_us = torch.as_tensor(src_us_np, dtype=torch.float64, device=rel.device)
        qry_us = torch.as_tensor(qry_us_np, dtype=torch.float64, device=rel.device)
        left = torch.searchsorted(src_us, qry_us, right=True).sub(1).clamp(0, source_count - 1)  # [B, T]
        right_us = torch.gather(src_us, 1, left + 1)
        left_us = torch.gather(src_us, 1, left)
        frac = ((qry_us - left_us) / (right_us - left_us)).clamp(0, 1)  # [B, T]
        right = left + 1

        left_idx = left[:, None, :, None].expand(b, m, target_count, 3)
        right_idx = right[:, None, :, None].expand(b, m, target_count, 3)
        p0 = torch.gather(source_pose, 2, left_idx)
        p1 = torch.gather(source_pose, 2, right_idx)
        f = frac[:, None, :]
        pose = p0 + f[..., None] * (p1 - p0)
        ang_d = p1[..., 2] - p0[..., 2]
        ang_d = torch.atan2(torch.sin(ang_d), torch.cos(ang_d))
        ang = p0[..., 2] + f * ang_d
        pose[..., 2] = torch.atan2(torch.sin(ang), torch.cos(ang))

        output = torch.zeros((b, m, target_count, 11), dtype=torch.float64, device=rel.device)
        output[..., :3] = pose
        first = (left == 0)[:, None, :, None]
        dynamic = init[:, None, None, 3:8] * (1.0 - f)[..., None]
        output[..., 3:8] = torch.where(first, dynamic, torch.zeros_like(dynamic))
        return output

    @torch.no_grad()
    def __call__(self, tokens: Sequence[str], ego: torch.Tensor, prev_ego: Optional[Dict[str, torch.Tensor]] = None,
                 imagined=None) -> Dict[str, torch.Tensor]:
        """tokens [B]; ego [B, G, 8, 3] rear-axle poses (x, y, heading) at 0.5 s in each scene's t0 ego frame;
        prev_ego {previous token: [8, 3]} the policy's trajectory on the previous frame (EC). `imagined` must be None
        (kept for signature compatibility).

        Returns score [B, G] (EPDMS, float32), subscores [B, G, 9] (SUBSCORES order, float32; EC NaN without a
        previous frame), has_ec [B, G] bool, human_nc_ttc [B, 2] (the human's raw NC and TTC)."""
        if imagined is not None:
            raise ValueError("imagined agents are not supported")
        b, g = ego.shape[:2]
        caches = self._load(list(tokens))
        prev_links = [self.prev.get(t) if (self.use_ec and prev_ego is not None) else None for t in tokens]
        prev_links = [l if (l is not None and l[0] in prev_ego) else None for l in prev_links]
        prev_caches = dict(zip([l[0] for l in prev_links if l],
                               self._load([l[0] for l in prev_links if l])))

        ego_dev = ego.to(self.device, dtype=torch.float64)
        init_all = torch.as_tensor(np.stack([c.initial_state for c in caches]), dtype=torch.float64, device=self.device)
        pdm_all = torch.as_tensor(np.stack([c.pdm_requested_states for c in caches]), dtype=torch.float64, device=self.device)
        human_ok = all(c.human_relative_poses is not None for c in caches)
        if human_ok:
            human_all = torch.as_tensor(np.stack([c.human_relative_poses for c in caches]), dtype=torch.float64, device=self.device)
            rel_all = torch.cat((human_all[:, None], ego_dev), dim=1)  # [B, 1 + G, 8, 3]
            times_all = [int(c.initial_time_us) for c in caches]
            interp_all = self._interpolate_per_scene(rel_all, init_all, times_all)  # [B, 1 + G, 41, 11]
            req_scenes = torch.cat((pdm_all[:, None], interp_all), dim=1)  # [B, 2 + G, 41, 11]
            requested = [req_scenes.reshape(b * (2 + g), req_scenes.shape[2], 11)]
            initials = [init_all[:, None].expand(b, 2 + g, 11).reshape(b * (2 + g), 11)]
            counts = [2 + g] * b
        else:
            requested, initials, counts = [], [], []
            for i, cache in enumerate(caches):
                req, init = self._requested(cache, ego_dev[i])
                requested.append(req)
                initials.append(init[None].expand(len(req), -1))
                counts.append(len(req))

        prev_tokens = list(prev_caches)
        if prev_tokens:
            p_init = torch.as_tensor(np.stack([prev_caches[t].initial_state for t in prev_tokens]),
                                     dtype=torch.float64, device=self.device)
            p_rel = torch.stack([prev_ego[t].to(self.device, dtype=torch.float64) for t in prev_tokens], dim=0)
            p_times = [int(prev_caches[t].initial_time_us) for t in prev_tokens]
            requested.append(interpolate_relative_poses_torch(p_rel, p_init, initial_time_us=p_times))
            initials.append(p_init)
            counts.extend([1] * len(prev_tokens))

        has_custom_wb = any(getattr(c, "vehicle_params", None) is not None for c in caches)
        if has_custom_wb:
            wb_vals = [float(c.vehicle_params[3]) if getattr(c, "vehicle_params", None) is not None
                       else float(self.simulator.wheel_base) for c in caches]
            wb_rows = [torch.full((cnt,), wb_v, dtype=torch.float64, device=self.device)
                       for wb_v, cnt in zip(wb_vals, counts[:b])]
            if prev_tokens:
                wb_rows.append(torch.full((len(prev_tokens),), float(self.simulator.wheel_base),
                                          dtype=torch.float64, device=self.device))
            wb_all = torch.cat(wb_rows)
        else:
            wb_all = None
        req_cat = requested[0] if len(requested) == 1 else torch.cat(requested)
        init_cat = initials[0] if len(initials) == 1 else torch.cat(initials)
        simulated = list(self.simulator.simulate_proposals_torch(req_cat, init_cat, wheel_base=wb_all).split(counts))
        prev_states = {t: s[0] for t, s in zip(prev_tokens, simulated[b:])}
        states = simulated[:b]

        results = self._score(states, caches, imagined)
        return self._aggregate(states, caches, results, tokens, prev_links, prev_states, g)

    def _use_nurec(self, cache) -> bool:
        if self.nurec_mode == "vanilla":
            return False
        has_nurec = getattr(cache, "nurec_data", None) is not None
        if self.nurec_mode == "nurec" and not has_nurec:
            raise ValueError(f"nurec_mode='nurec' requested but record {cache.token} has no nurec_data")
        return has_nurec

    def _score(self, states, caches, imagined):
        """Full NAVSIM-v2 (or NuRec) metrics of every simulated row, `score_chunk` scenes per batched call."""
        if imagined is not None:
            raise ValueError("imagined agents are not supported")
        cfg = self.config
        from navmax.full_scorer import TorchPDMResult
        from navmax.nurec import score_nurec_batch_gpu, score_nurec_scene_gpu

        out = []
        for lo in range(0, len(states), self.score_chunk):
            hi = min(lo + self.score_chunk, len(states))
            st, ca = states[lo:hi], caches[lo:hi]
            is_nr = [self._use_nurec(c) for c in ca]
            if all(is_nr):
                out.extend(score_nurec_batch_gpu(st, ca, cfg.progress_distance_threshold))
                continue

            maps = score_map_metrics_batch(st, ca, scene_batch_size=len(st))
            coords = [state_array_to_coords_torch(s.double(), getattr(c, "vehicle_params", None) if nr else None)
                      for s, c, nr in zip(st, ca, is_nr)]
            progress = progress_on_centerlines_batch(coords, [c.centerline for c in ca])
            comfort = history_comfort_batch(st, [c.packed_history_states for c in ca])
            packed = []
            for s, coord, cache in zip(st, coords, ca):
                gt = packed_observation_to(cache.packed_observation, self.device)
                packed.append(mark_initial_ego_intersections(gt, coord[0, 0, :4]))
            hits = polygon_intersections_batch([c[..., :4, :] for c in coords], packed)
            projected = [_ttc_projected_geometry(s, c, p, 0.1, cfg.future_collision_horizon_window)
                         for s, c, p in zip(st, coords, packed)]
            projected_hits = polygon_intersections_batch([p[0] for p in projected], [p[1] for p in projected])
            for j, (s, cache) in enumerate(zip(st, ca)):
                if is_nr[j]:
                    nc, dac, ep, contact_t, coll_t = score_nurec_scene_gpu(
                        s, cache, coords[j], packed[j], hits[j], cfg.progress_distance_threshold
                    )
                    ones = torch.ones_like(nc)
                    multi = torch.stack((nc, dac, ones, ones))
                    weighted = torch.stack((ep, ones, ones, ones, torch.zeros_like(nc)))
                    out.append(TorchPDMResult(multi, weighted, ep, coll_t, torch.full_like(coll_t, float("inf")),
                                              nc * dac * ep, None, coords[j], None))
                else:
                    out.append(score_scene_full_gpu(s, cache, cfg, maps[j], None, progress[j], comfort[j], packed[j],
                                                    hits[j], projected_hits[j]))
        return out

    def _aggregate(self, states, caches, results, tokens, prev_links, prev_states, g):
        b = len(caches)
        sub = torch.full((b, g, len(SUBSCORES)), float("nan"), dtype=torch.float64, device=self.device)
        gate = torch.ones(b, g, dtype=torch.float64, device=self.device)                # NC * DAC
        human = torch.zeros(b, 2, dtype=torch.float64, device=self.device)        # the human's raw NC, TTC
        nurec_mask = torch.zeros(b, dtype=torch.bool, device=self.device)
        for i, (s, cache, r) in enumerate(zip(states, caches, results)):
            p, h = 2, 1
            human[i] = torch.stack([r.multi_metrics[0, h], r.weighted_metrics[1, h]])
            multi, weighted = r.multi_metrics.clone(), r.weighted_metrics.clone()   # [4, R] NC DAC TLC DDC; [5, R]
            filt_multi = multi[:, h] == 0
            filt_weighted = weighted[:, h] == 0
            multi = torch.where(filt_multi[:, None], torch.ones_like(multi), multi)
            weighted = torch.where(filt_weighted[:, None], torch.ones_like(weighted), weighted)
            cand = torch.arange(p, p + g, device=self.device)
            if self._use_nurec(cache):
                nurec_mask[i] = True
                # NuRec: EP is already normalized in [0, 1] and human-filtered (if human EP == 0 -> 1.0)
                ep = weighted[0, cand]
                nc, dac, tlc, ddc = multi[0, cand], multi[1, cand], multi[2, cand], multi[3, cand]
                ttc, lk, hc = weighted[1, cand], weighted[2, cand], weighted[3, cand]
                ec = torch.full_like(ep, float("nan"))
            else:
                raw_gate = r.multi_metrics.prod(0)
                norm = torch.maximum(r.progress_raw[0] * raw_gate[0], r.progress_raw[cand] * raw_gate[cand])
                ep = torch.where(norm > self.config.progress_distance_threshold,
                                 (r.progress_raw[cand] / norm).clamp(0, 1), torch.ones_like(norm))
                nc, dac, tlc, ddc = multi[0, cand], multi[1, cand], multi[2, cand], multi[3, cand]
                ttc, lk, hc = weighted[1, cand], weighted[2, cand], r.weighted_metrics[3, cand]
                ec = torch.full_like(ep, float("nan"))
                link = prev_links[i]
                if link is not None:
                    overlap = int(round(link[1] / 0.1))
                    prev = prev_states[link[0]]
                    ec = two_frame_extended_comfort_gpu(s[cand, :HORIZON - overlap],
                                                        prev[overlap:][None].expand(g, -1, -1), 0.1)
            sub[i] = torch.stack([nc, dac, ddc, tlc, ep, ttc, lk, hc, ec], -1)
            gate[i] = nc * dac
        has_ec = torch.isfinite(sub[..., 8])
        weighted_sum = (5 * sub[..., 4] + 5 * sub[..., 5] + 2 * sub[..., 6] + 2 * sub[..., 7]
                        + 2 * torch.nan_to_num(sub[..., 8]))
        w = weighted_sum / torch.where(has_ec, 16.0, 14.0)
        m = sub[..., 2] * sub[..., 3]
        epdms = gate * m * w
        nurec_score = gate * sub[..., 4]
        score = torch.where(nurec_mask[:, None], nurec_score, epdms)
        return dict(score=score.float(), subscores=sub.float(), has_ec=has_ec, human_nc_ttc=human.float())
