"""
Save/load a MAPPOTrainer's full state -- actor+critic weights, optimizer
state, PPOConfig, and n_zones -- as a single file, so a run can be resumed
or a trained model reloaded exactly as it was.

n_zones and cfg are saved alongside the weights (not assumed) because
MAPPOTrainer derives obs_dim/state_dim from n_zones at construction time
(see mappo_trainer.py) -- a checkpoint that only stored state_dicts
couldn't be reloaded into a correctly-shaped model without also knowing
what topology produced it.
"""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Tuple, Union

import torch

from alphatrain.rl.mappo_trainer import MAPPOTrainer, PPOConfig


def save(path: Union[str, Path], trainer: MAPPOTrainer, n_zones: int, episode: int) -> None:
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "actor_state_dict":        trainer.model.actor.state_dict(),
        "critic_state_dict":       trainer.model.critic.state_dict(),
        "actor_optim_state_dict":  trainer.actor_optim.state_dict(),
        "critic_optim_state_dict": trainer.critic_optim.state_dict(),
        "value_norm_state_dict":   trainer.vn.state_dict(),
        "cfg":                     asdict(trainer.cfg),
        "n_zones":                 n_zones,
        "episode":                 episode,
    }, path)


def load(path: Union[str, Path], device: str = "cpu") -> Tuple[MAPPOTrainer, int]:
    """Reconstructs a MAPPOTrainer with the exact shapes/hyperparameters it
    was saved with. Returns (trainer, episode) so training can resume from
    where it left off."""
    ckpt = torch.load(Path(path), map_location=device)
 
    cfg_dict = dict(ckpt["cfg"])
    cfg_dict["device"] = device  # allow reloading on a different device than it was saved on
    cfg = PPOConfig(**cfg_dict)
 
    trainer = MAPPOTrainer(n_zones=ckpt["n_zones"], cfg=cfg)

    trainer.model.actor.load_state_dict(ckpt["actor_state_dict"])
    trainer.model.critic.load_state_dict(ckpt["critic_state_dict"])

    trainer.actor_optim.load_state_dict(ckpt["actor_optim_state_dict"])
    trainer.critic_optim.load_state_dict(ckpt["critic_optim_state_dict"])
    
    if "value_norm_state_dict" in ckpt:
        trainer.vn.load_state_dict(ckpt["value_norm_state_dict"])

 
    return trainer, ckpt["episode"]


def load_for_inference(path: Union[str, Path], device: str = "cpu") -> MAPPOTrainer:
    """Lighter-weight load for deployment/evaluation only -- skips
    optimizer state (not needed if you're never calling trainer.update()
    again) and puts the model in eval mode."""
    trainer, _ = load(path, device=device)
    trainer.model.eval()
    return trainer