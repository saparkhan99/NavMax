#!/usr/bin/env python3
"""Run a NAVSIM agent on a split and save its trajectories in the file format NavMax's evaluators read.

The agent, scene filter and data paths come from a NAVSIM hydra run config (e.g. the `code/hydra/config.yaml` that
NAVSIM's own `run_pdm_score` writes next to its results); the checkpoint replaces `agent.checkpoint_path`. Features
are built from the raw sensors with the agent's own feature builder, exactly as NAVSIM's evaluator does.

Output npz: tokens [N] (record order of --records when given, else scene-loader order), trajectories [N, 8, 3]
(float32 rear-axle poses at 0.5 s in each scene's ego frame).

    # any NAVSIM agent by its config overrides, e.g. Latent TransFuser (LTF) on navtest:
    python tools/dump_agent_trajectories.py --overrides train_test_split=navtest agent=transfuser_agent \\
        agent.config.latent=True --checkpoint ltf_seed_0.ckpt --out ltf_navtest.npz
    # or the hydra config NAVSIM's own run_pdm_score saved next to its results:
    python tools/dump_agent_trajectories.py --hydra-config run/code/hydra/config.yaml --checkpoint agent.ckpt \\
        --out trajectories.npz

--inference-microbatch 1 runs the model one scene at a time, as NAVSIM's evaluator does. Larger model batches change
floating-point reduction order inside the network, which can move a trajectory across a hard metric boundary in rare
scenes; that is a property of the model inference, not of the scorer.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # navmax without installation


class TokenDataset(Dataset):
    """Build the agent's features from raw sensors for an ordered token list."""

    def __init__(self, scene_loader, feature_builders, tokens):
        self.scene_loader = scene_loader
        self.feature_builders = feature_builders
        self.tokens = list(tokens)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        from navsim.common.dataclasses import AgentInput
        token = self.tokens[index]
        agent_input = AgentInput.from_scene_dict_list(
            self.scene_loader.scene_frames_dicts[token],
            self.scene_loader._original_sensor_path,
            num_history_frames=self.scene_loader._scene_filter.num_history_frames,
            sensor_config=self.scene_loader._sensor_config,
        )
        features = {}
        for builder in self.feature_builders:
            features.update(builder.compute_features(agent_input))
        return features, token


def main():
    from navsim.common.dataloader import SceneLoader
    from navmax.records import load_record

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--overrides", nargs="+", help="hydra overrides of NAVSIM's default_run_pdm_score config, e.g. "
                     "train_test_split=navtest agent=transfuser_agent agent.config.latent=True")
    src.add_argument("--hydra-config", type=Path, help="a saved NAVSIM run config (agent + split + paths)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--records", type=Path, default=os.environ.get("NAVMAX_RECORDS"),
                   help="optional: restrict to / order by the tokens of these records")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--inference-microbatch", type=int, default=1,
                   help="scenes per model call (1 reproduces NAVSIM's per-scene inference)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()

    if a.hydra_config is not None:
        cfg = OmegaConf.load(a.hydra_config)
    else:
        import navsim
        from hydra import compose, initialize_config_dir
        config_dir = Path(navsim.__file__).resolve().parent / "planning/script/config/pdm_scoring"
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            cfg = compose(config_name="default_run_pdm_score", overrides=list(a.overrides))
    cfg.agent.checkpoint_path = str(a.checkpoint)
    agent = instantiate(cfg.agent)
    agent.initialize()
    agent.eval()
    agent.to(a.device)

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    tokens = None
    if a.records is not None:
        tokens = [str(t) for t in load_record(Path(a.records) / "tokens.pt")]
        if a.limit:
            tokens = tokens[:a.limit]
        scene_filter.tokens = list(tokens)
    loader = SceneLoader(
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    if tokens is None:
        tokens = list(loader.tokens)[:a.limit or None]
    missing = set(tokens) - set(loader.tokens)
    if missing:
        raise RuntimeError(f"{len(missing)} requested tokens missing from the logs")
    dataset = TokenDataset(loader, agent.get_feature_builders(), tokens)
    dataloader = DataLoader(dataset, batch_size=a.batch_size, num_workers=a.workers, shuffle=False,
                            pin_memory=str(a.device).startswith("cuda"), persistent_workers=a.workers > 0)
    out_tokens, out_poses = [], []
    with torch.inference_mode():
        for features, batch_tokens in dataloader:
            model_input = {key: value.to(a.device, non_blocking=True) for key, value in features.items()}
            micro = a.inference_microbatch or len(batch_tokens)
            for begin in range(0, len(batch_tokens), micro):
                part = {key: value[begin:begin + micro] for key, value in model_input.items()}
                out_poses.append(agent(part)["trajectory"].float().cpu())
            out_tokens += list(batch_tokens)
            print(f"{len(out_tokens)}/{len(tokens)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, tokens=np.array(out_tokens), trajectories=torch.cat(out_poses).numpy().astype(np.float32))
    print(f"wrote {a.out}: {len(out_tokens)} trajectories")


if __name__ == "__main__":
    main()
