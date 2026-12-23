"""Float64 CUDA port of NAVSIM's PDM LQR tracker and kinematic bicycle simulator.

The NumPy :class:`PDMSimulator` remains version 1 and the semantic reference.  This module is an
opt-in version 2 implementation intended for large packed proposal batches.
"""

from typing import Optional, Sequence, Union

import numpy as np
import torch
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array


def _angle(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def interpolate_relative_poses_torch(
    relative_poses: torch.Tensor, initial_states: torch.Tensor,
    source_interval: float = 0.5, target_interval: float = 0.1,
    initial_time_us=None,
) -> torch.Tensor:
    """CUDA replacement for NAVSIM's 8-pose transform + 41-state interpolation.

    ``relative_poses`` is `[N,8,3]`; ``initial_states`` is `[N,11]` (or one state).  The returned
    requested state tensor is `[N,41,11]`.  Only pose is consumed by PDM's profile fit, but the
    dynamic fields reproduce InterpolatedTrajectory: the initial velocity/acceleration/steering
    interpolate to zero over the first source interval and remain zero afterwards.
    """
    relative_poses = relative_poses.to(dtype=torch.float64)
    initial_states = initial_states.to(device=relative_poses.device, dtype=torch.float64)
    if initial_states.ndim == 1:
        initial_states = initial_states[None].expand(len(relative_poses), -1)
    n, source_count = relative_poses.shape[:2]
    heading = initial_states[:, 2]
    c, s = heading.cos(), heading.sin()
    x, y = relative_poses[..., 0], relative_poses[..., 1]
    absolute = torch.empty_like(relative_poses)
    absolute[..., 0] = initial_states[:, None, 0] + x * c[:, None] - y * s[:, None]
    absolute[..., 1] = initial_states[:, None, 1] + x * s[:, None] + y * c[:, None]
    absolute[..., 2] = _angle(relative_poses[..., 2] + heading[:, None])
    source_pose = torch.cat((initial_states[:, None, :3], absolute), dim=1)
    target_count = int(round(source_count * source_interval / target_interval)) + 1
    if initial_time_us is None:
        q = torch.arange(target_count, dtype=torch.float64, device=relative_poses.device) * target_interval
        left = torch.floor(q / source_interval).to(torch.long).clamp_max(source_count - 1)
        frac = ((q - left * source_interval) / source_interval).clamp(0, 1)[None].expand(n, -1)
    else:
        # Preserve NAVSIM's historical float-seconds -> integer-microseconds rounding behavior.
        # Only these tiny timestamp grids are formed on the host; pose interpolation stays CUDA.
        times = np.asarray(initial_time_us, dtype=np.int64).reshape(-1)
        if len(times) == 1:
            times = np.repeat(times, n)
        source_us, query_us = [], []
        for value in times:
            seconds = value / 1e6
            source_us.append(np.r_[value, ((np.arange(source_count) + 1) * source_interval + seconds) * 1e6].astype(np.int64))
            query_us.append(((np.arange(target_count) * target_interval + seconds) * 1e6).astype(np.int64))
        source_us = torch.as_tensor(np.asarray(source_us), dtype=torch.float64, device=relative_poses.device)
        query_us = torch.as_tensor(np.asarray(query_us), dtype=torch.float64, device=relative_poses.device)
        left = torch.searchsorted(source_us, query_us, right=True).sub(1).clamp(0, source_count - 1)
        right_us = torch.gather(source_us, 1, left + 1)
        left_us = torch.gather(source_us, 1, left)
        frac = ((query_us - left_us) / (right_us - left_us)).clamp(0, 1)
    right = left + 1
    batch = torch.arange(n, device=relative_poses.device)[:, None]
    p0, p1 = source_pose[batch, left], source_pose[batch, right]
    pose = p0 + frac[..., None] * (p1 - p0)
    pose[..., 2] = _angle(p0[..., 2] + frac * _angle(p1[..., 2] - p0[..., 2]))
    output = torch.zeros((n, target_count, 11), dtype=torch.float64, device=relative_poses.device)
    output[..., :3] = pose
    first = left == 0
    dynamic = initial_states[:, None, 3:8] * (1 - frac)[..., None]
    output[..., 3:8] = torch.where(first[..., None], dynamic, torch.zeros_like(dynamic))
    return output


def _profile(initial: torch.Tensor, derivatives: torch.Tensor, dt: float) -> torch.Tensor:
    accumulated = torch.cumsum(derivatives * dt, dim=-1)
    return torch.cat((initial[..., None], initial[..., None] + accumulated), dim=-1)


def _banded_difference(rows: int, *, device, dtype) -> torch.Tensor:
    out = torch.zeros((rows, rows + 1), device=device, dtype=dtype)
    eye = torch.eye(rows, device=device, dtype=dtype)
    out[:, 1:] = eye
    out[:, :-1] = -eye
    return out


def velocity_curvature_profiles(
    poses: torch.Tensor, dt: float = 0.1, jerk_penalty: float = 1e-4,
    curvature_rate_penalty: float = 1e-2, initial_curvature_penalty: float = 1e-10,
):
    """Torch equivalent of ``get_velocity_curvature_profiles_with_derivatives_from_poses``."""
    if poses.dtype != torch.float64:
        poses = poses.to(torch.float64)
    batch, num_poses, _ = poses.shape
    differences = poses[:, 1:] - poses[:, :-1]
    xy, dh = differences[..., :2], _angle(differences[..., 2])
    m = num_poses - 1

    y = xy.reshape(batch, -1)
    headings = poses[:, :-1, 2]
    column = torch.zeros_like(y)
    column[:, 0::2], column[:, 1::2] = torch.cos(headings), torch.sin(headings)
    A = (column[..., None] * dt ** 2).repeat(1, 1, m)
    A[..., 0] = column * dt
    upper = torch.triu(torch.ones((m, m), dtype=torch.bool, device=poses.device), diagonal=1)
    A[:, upper.repeat_interleave(2, dim=0)] = 0.0
    banded = _banded_difference(m - 2, device=poses.device, dtype=poses.dtype)
    R = torch.cat((torch.zeros((m - 2, 1), device=poses.device, dtype=poses.dtype), banded), dim=1)
    R = R[None].expand(batch, -1, -1)
    AT, RT = A.transpose(1, 2), R.transpose(1, 2)
    normal = torch.bmm(AT, A) + jerk_penalty * torch.bmm(RT, R)
    x = torch.bmm(torch.linalg.solve(normal, AT), y[..., None]).squeeze(-1)
    initial_velocity, acceleration = x[:, 0], x[:, 1:]
    velocity = _profile(initial_velocity, acceleration, dt)

    # Curvature/rate fit.
    dim = m
    C = torch.tril(torch.ones((dim, dim), device=poses.device, dtype=poses.dtype))[None].repeat(batch, 1, 1)
    C[:, :, 0] = velocity * dt
    scaled_velocity = velocity * dt ** 2
    C[:, 1:, 1:] *= scaled_velocity[:, None, 1:].transpose(1, 2)
    Q = curvature_rate_penalty * torch.eye(dim, device=poses.device, dtype=poses.dtype)
    Q[0, 0] = initial_curvature_penalty
    CT = C.transpose(1, 2)
    curvature_x = torch.bmm(torch.linalg.solve(torch.bmm(CT, C) + Q, CT), dh[..., None]).squeeze(-1)
    initial_curvature, curvature_rate = curvature_x[:, 0], curvature_x[:, 1:]
    curvature = _profile(initial_curvature, curvature_rate, dt)
    return velocity, acceleration, curvature, curvature_rate


class TorchPDMSimulator:
    """Drop-in-like PDM simulator that keeps proposal computation on a Torch device."""

    def __init__(
        self, proposal_sampling: TrajectorySampling, device: str = "cuda", dtype=torch.float64,
        tracking_horizon: int = 10, jerk_penalty: float = 1e-4,
        curvature_rate_penalty: float = 1e-2, stopping_gain: float = 0.5,
        stopping_velocity: float = 0.2, max_steering_angle: float = np.pi / 3,
        accel_time_constant: float = 0.2, steering_time_constant: float = 0.05,
    ):
        self.proposal_sampling = proposal_sampling
        self.device, self.dtype = torch.device(device), dtype
        self.dt = proposal_sampling.interval_length
        self.horizon = tracking_horizon
        self.jerk_penalty = jerk_penalty
        self.curvature_rate_penalty = curvature_rate_penalty
        self.stopping_gain = stopping_gain
        self.stopping_velocity = stopping_velocity
        self.max_steering_angle = max_steering_angle
        self.accel_time_constant = accel_time_constant
        self.steering_time_constant = steering_time_constant
        self.wheel_base = get_pacifica_parameters().wheel_base

    def _commands(
        self, requested: torch.Tensor, current: torch.Tensor, step: int,
        velocity: torch.Tensor, curvature: torch.Tensor,
        wheel_base: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        reference = requested[:, step]
        dx, dy = current[:, 0] - reference[:, 0], current[:, 1] - reference[:, 1]
        heading = reference[:, 2]
        lateral_error = -dx * torch.sin(heading) + dy * torch.cos(heading)
        lateral_state = torch.stack((lateral_error, _angle(current[:, 2] - heading), current[:, 7]), dim=-1)
        initial_velocity = current[:, 3]
        reference_idx = min(step + self.horizon, velocity.shape[1] - 1)
        reference_velocity = velocity[:, reference_idx]
        reference_length = reference_idx - step
        if reference_length:
            curvature_window = curvature[:, step:reference_idx]
        else:
            curvature_window = curvature[:, 0:0]
        if reference_length < self.horizon:
            curvature_window = torch.cat((curvature_window,
                curvature[:, reference_idx:reference_idx + 1].expand(-1, self.horizon - reference_length)), dim=1)

        should_stop = ((reference_velocity <= self.stopping_velocity)
                       & (initial_velocity <= self.stopping_velocity))
        # One-step longitudinal LQR with A=1, B=horizon*dt, g=0, Q=10, R=1.
        B_long = self.horizon * self.dt
        accel = -(B_long * 10.0 / (B_long * 10.0 * B_long + 1.0)) * \
            (initial_velocity - reference_velocity)
        accel = torch.where(should_stop,
                            -self.stopping_gain * (initial_velocity - reference_velocity), accel)

        velocity_window = _profile(initial_velocity, accel[:, None].expand(-1, self.horizon), self.dt)[:, :self.horizon]
        batch = len(current)
        eye = torch.eye(3, device=current.device, dtype=current.dtype)
        A = eye[None].expand(batch, -1, -1).clone()
        B = torch.zeros((batch, 3, 1), device=current.device, dtype=current.dtype)
        g = torch.zeros((batch, 3), device=current.device, dtype=current.dtype)
        input_matrix = torch.zeros((3, 1), device=current.device, dtype=current.dtype)
        input_matrix[2, 0] = self.dt
        for k in range(self.horizon):
            F = eye[None].expand(batch, -1, -1).clone()
            F[:, 0, 1] = velocity_window[:, k] * self.dt
            F[:, 1, 2] = velocity_window[:, k] * self.dt / wheel_base
            affine = torch.zeros((batch, 3), device=current.device, dtype=current.dtype)
            affine[:, 1] = -velocity_window[:, k] * curvature_window[:, k] * self.dt
            A = torch.bmm(F, A)
            B = torch.bmm(F, B) + input_matrix
            g = torch.bmm(F, g[..., None]).squeeze(-1) + affine
        error = torch.bmm(A, lateral_state[..., None]).squeeze(-1) + g
        error[:, 1:3] = _angle(error[:, 1:3])
        Q = torch.diag(torch.tensor([1.0, 10.0, 0.0], device=current.device, dtype=current.dtype))
        BTQ = torch.bmm(B.transpose(1, 2), Q[None].expand(batch, -1, -1))
        denominator = torch.bmm(BTQ, B).squeeze(-1).squeeze(-1) + 1.0
        tail = torch.bmm(BTQ, error[..., None]).squeeze(-1).squeeze(-1)
        steer_rate = -tail / denominator
        steer_rate = torch.where(should_stop, torch.zeros_like(steer_rate), steer_rate)
        return torch.stack((accel, steer_rate), dim=-1)

    def _propagate(self, states: torch.Tensor, commands: torch.Tensor,
                   wheel_base: Union[float, torch.Tensor]) -> torch.Tensor:
        dt = self.dt
        propagating = states.clone()
        accel, steering = states[:, 5], states[:, 7]
        ideal_accel = commands[:, 0]
        ideal_steering = dt * commands[:, 1] + steering
        propagating[:, 5] = dt / (dt + self.accel_time_constant) * (ideal_accel - accel) + accel
        propagating[:, 6] = 0.0
        propagating[:, 8] = (dt / (dt + self.steering_time_constant)
                             * (ideal_steering - steering)) / dt
        derivative = torch.zeros_like(states)
        speed = propagating[:, 3]
        derivative[:, 0] = speed * torch.cos(propagating[:, 2])
        derivative[:, 1] = speed * torch.sin(propagating[:, 2])
        derivative[:, 2] = speed * torch.tan(propagating[:, 7]) / wheel_base
        derivative[:, 3:5] = propagating[:, 5:7]
        derivative[:, 5:7] = 0.0
        derivative[:, 7] = propagating[:, 8]
        output = states.clone()
        output[:, 0] = states[:, 0] + derivative[:, 0] * dt
        output[:, 1] = states[:, 1] + derivative[:, 1] * dt
        output[:, 2] = _angle(states[:, 2] + derivative[:, 2] * dt)
        output[:, 3] = states[:, 3] + derivative[:, 3] * dt
        output[:, 4] = 0.0
        output[:, 7] = torch.clamp(propagating[:, 7] + derivative[:, 7] * dt,
                                   -self.max_steering_angle, self.max_steering_angle)
        output[:, 9] = output[:, 3] * torch.tan(output[:, 7]) / wheel_base
        output[:, 5:7] = derivative[:, 3:5]
        output[:, 10] = (output[:, 9] - states[:, 9]) / dt
        output[:, 8] = derivative[:, 7]
        return output

    def simulate_proposals_torch(
        self, states: torch.Tensor, initial_state: torch.Tensor,
        wheel_base: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor:
        requested = states[:, :self.proposal_sampling.num_poses + 1].to(
            device=self.device, dtype=self.dtype)
        initial = initial_state.to(device=self.device, dtype=self.dtype)
        if initial.ndim == 1:
            initial = initial[None].expand(len(requested), -1)
        if initial.shape != (len(requested), 11):
            raise ValueError(f"expected initial state {(len(requested), 11)}, got {tuple(initial.shape)}")
        if wheel_base is None:
            wb: Union[float, torch.Tensor] = self.wheel_base
        elif torch.is_tensor(wheel_base):
            wb = wheel_base.to(device=self.device, dtype=self.dtype)
        else:
            wb = float(wheel_base)
        velocity, _, curvature, _ = velocity_curvature_profiles(
            requested[..., :3], self.dt, self.jerk_penalty, self.curvature_rate_penalty)
        output = torch.zeros_like(requested)
        output[:, 0] = initial
        for step in range(1, self.proposal_sampling.num_poses + 1):
            commands = self._commands(requested, output[:, step - 1], step - 1, velocity, curvature, wb)
            output[:, step] = self._propagate(output[:, step - 1], commands, wb)
        return output

    def simulate_proposals(
        self, states: Union[np.ndarray, torch.Tensor], initial_ego_state: EgoState,
        return_torch: bool = False,
    ):
        tensor = torch.as_tensor(states, device=self.device, dtype=self.dtype)
        initial = torch.as_tensor(ego_state_to_state_array(initial_ego_state),
                                  device=self.device, dtype=self.dtype)
        output = self.simulate_proposals_torch(tensor, initial)
        return output if return_torch else output.cpu().numpy()

    def simulate_scene_batch(
        self, states: Sequence[Union[np.ndarray, torch.Tensor]], initial_ego_states: Sequence[EgoState],
    ) -> Sequence[torch.Tensor]:
        """Pack variable proposal counts from many scenes into one CUDA simulation batch."""
        if len(states) != len(initial_ego_states):
            raise ValueError("states and initial_ego_states must have equal length")
        counts = [len(x) for x in states]
        packed = torch.cat([torch.as_tensor(x, dtype=self.dtype) for x in states], dim=0)
        initials = torch.cat([
            torch.as_tensor(ego_state_to_state_array(e), dtype=self.dtype)[None].expand(n, -1)
            for e, n in zip(initial_ego_states, counts)], dim=0)
        output = self.simulate_proposals_torch(packed, initials)
        return list(output.split(counts, dim=0))

    def simulate_and_score_scene_batch(
        self, states: Sequence[Union[np.ndarray, torch.Tensor]], metric_caches: Sequence,
        scorer_config, traffic_agents_policy, traffic_proposal_index: int = 0,
        score_scene_batch_size: int = 16,
    ):
        """Version 2 path: packed CUDA simulation followed by hybrid PDM scoring.

        Simulated states remain on CUDA through the map scorer. A single packed transfer supplies
        the metrics which still use NAVSIM's CPU reference implementation.
        """
        from navmax.map_scorer import (
            score_proposals_batch_hybrid,
        )

        if len(states) != len(metric_caches):
            raise ValueError("states and metric_caches must have equal length")
        simulated = self.simulate_scene_batch(states, [cache.ego_state for cache in metric_caches])
        arguments = []
        for scene_states, cache in zip(simulated, metric_caches):
            if not 0 <= traffic_proposal_index < len(scene_states):
                raise IndexError(
                    f"traffic proposal {traffic_proposal_index} outside {len(scene_states)} proposals")
            tracks = traffic_agents_policy.simulate_environment(
                scene_states[traffic_proposal_index].detach().cpu().numpy(), cache)
            arguments.append((scene_states, cache.observation, cache.centerline,
                              cache.route_lane_ids, cache.drivable_area_map,
                              cache.map_parameters, tracks, cache.past_human_trajectory))
        scorers = score_proposals_batch_hybrid(
            self.proposal_sampling, scorer_config, arguments, device=str(self.device),
            scene_batch_size=score_scene_batch_size)
        return scorers, simulated

    def simulate_and_score_scene_batch_v3(
        self, states: Sequence[Union[np.ndarray, torch.Tensor]], metric_caches: Sequence,
        scorer_config, traffic_agents_policy=None, traffic_proposal_index: int = 0,
        score_scene_batch_size: int = 16, human_proposal_indices=None,
    ):
        """Version 3: CUDA simulation followed by the full CUDA metric/aggregation path.

        Metric-cache decompression remains host I/O.  When a traffic policy is supplied, its
        observation selection runs before packing; all polygon work after that point is CUDA.
        """
        from navmax.full_scorer import (
            score_scenes_full_gpu)

        if len(states) != len(metric_caches):
            raise ValueError("states and metric_caches must have equal length")
        simulated = self.simulate_scene_batch(states, [cache.ego_state for cache in metric_caches])
        if traffic_agents_policy is not None:
            for scene_states, cache in zip(simulated, metric_caches):
                tracks = traffic_agents_policy.simulate_environment(
                    scene_states[traffic_proposal_index].detach().cpu().numpy(), cache)
                cache.observation.update_detections_tracks(detection_tracks=tracks)
        results = score_scenes_full_gpu(simulated, metric_caches, scorer_config,
                                        scene_batch_size=score_scene_batch_size,
                                        human_proposal_indices=human_proposal_indices)
        return results, simulated
