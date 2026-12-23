"""Reference simulated states for the validators: NAVSIM's own PDMSimulator on a candidate pool.

A pool is an npz with `tokens` [N] and either `candidates` [N, K, 8, 3] or `trajectories` [N, 8, 3] (poses at 0.5 s
in each scene's ego frame). Each scene yields the 41-state simulations of [PDM-Closed reference, candidates...]; the
validators then score these exact states with NAVSIM's CPU scorer and with NavMax.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # navmax without installation


def iter_states(pool, metric_cache, scenes, stride=1, max_candidates=0):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    data = np.load(pool, allow_pickle=True)
    cand = data["candidates"] if "candidates" in data.files else data["trajectories"][:, None]
    if max_candidates:
        cand = cand[:, :max_candidates]
    loader = MetricCacheLoader(Path(metric_cache))
    have = set(loader.tokens)
    rows = [i for i, t in enumerate(data["tokens"]) if str(t) in have][::stride][:scenes]
    ps = TrajectorySampling(num_poses=40, interval_length=0.1)
    agent = TrajectorySampling(time_horizon=4, interval_length=0.5)
    simulator = PDMSimulator(ps)
    for i in rows:
        token = str(data["tokens"][i])
        cache = loader.get_from_token(token)
        start = cache.ego_state.time_point
        requested = [get_trajectory_as_array(cache.trajectory, ps, start)[None]]
        for pose in np.asarray(cand[i], np.float64):
            requested.append(get_trajectory_as_array(
                transform_trajectory(Trajectory(pose, agent), cache.ego_state), ps, start)[None])
        states = simulator.simulate_proposals(np.concatenate(requested), cache.ego_state)
        yield token, states, cache
