"""Tensor-only scene records (V4 layout) consumed by the NavMax simulator and scorer."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from navmax.map_scorer import _PackedPolygonMap
from navmax.full_scorer import (
    PackedObservation, RaggedPackedObservation,
)


@dataclass(frozen=True)
class PackedMapProxy:
    _gpu_packed_polygon_map: _PackedPolygonMap


@dataclass(frozen=True)
class V4SceneCache:
    token: str
    log_name: str
    frame_type: object
    start_time: float
    initial_state: np.ndarray
    initial_time_us: int
    model_features: Dict[str, torch.Tensor]
    pdm_requested_states: np.ndarray
    human_relative_poses: Optional[np.ndarray]
    drivable_area_map: PackedMapProxy
    map_polygon_indices: Dict[str, list]
    centerline: np.ndarray
    packed_observation: Union[PackedObservation, RaggedPackedObservation]
    packed_history_states: Optional[np.ndarray]
    # Optional training-only fields. Evaluation V4 caches built before these were added remain
    # readable; the online tree reward requires them and its builder always writes them.
    observation_token_names: Tuple[str, ...] = ()
    agent_track_tokens: Tuple[str, ...] = ()
    agent_track_positions: Optional[np.ndarray] = None
    agent_track_mask: Optional[np.ndarray] = None
    agent_track_dims: Optional[np.ndarray] = None
    agent_track_is_vru: Optional[np.ndarray] = None
    ego_origin: Optional[np.ndarray] = None  # rear-axle [x, y, heading]
    # Optional NuRec fields (None on vanilla NAVSIM records)
    vehicle_params: Optional[Tuple[float, float, float, float]] = None  # (width, length, rear_axle_to_center, wheel_base)
    nurec_data: Optional[object] = None

    @property
    def scene_type(self):
        return self.frame_type
