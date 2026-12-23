"""NavMax: a double-precision GPU implementation of NAVSIM-v2 simulation and EPDMS scoring.

Public API:
    EPDMSReward              -- RL reward: EPDMS of G trajectories per scene (navmax.reward)
    GPUGroupRewardEvaluator  -- group reward with the CPU reference's interface (navmax.group_reward)
    PackedSceneReader        -- LRU reader of tensor scene records (navmax.records)
    install_fast_map         -- route map containment through the banded kernel (navmax.fast_map.install)

Importing navmax does not patch anything; call `install_fast_map()` once per process (results are bit-identical
with and without it, only faster with it).
"""

from navmax.fast_map import install as install_fast_map
from navmax.group_reward import GPUGroupRewardEvaluator
from navmax.records import PackedSceneReader
from navmax.reward import EPDMSReward

__version__ = "0.1.0"

__all__ = ["EPDMSReward", "GPUGroupRewardEvaluator", "PackedSceneReader", "install_fast_map", "__version__"]
