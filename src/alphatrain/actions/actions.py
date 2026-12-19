from enum import IntEnum
import numpy as np
from alphatrain.sim.block_manager import ActionMask
import torch
from torch.distributions import Categorical


class Action(IntEnum):
    STOP    = 0
    PROCEED = 1
    OVERTAKE = 2
    LET_PASS = 3
    PLATFORM_SWAP = 4


def mask_to_array(mask: ActionMask):
    """Takes and creates masks which are either 0 or 1 for the different actions"""
    return np.array([
        bool(mask & ActionMask.STOP),
        bool(mask & ActionMask.PROCEED),
        bool(mask & ActionMask.OVERTAKE),
        bool(mask & ActionMask.LET_PASS),
        bool(mask & ActionMask.PLATFORM_SWAP),
    ], dtype=np.float32)


def select_RL_action(logits: torch.Tensor, mask: ActionMask) -> int:
    """Deterministic — evaluation/deployment only."""
    valid = torch.as_tensor(mask_to_array(mask), dtype=torch.bool, device=logits.device)
    masked_logits = logits.masked_fill(~valid, float("-inf"))
    return int(torch.argmax(masked_logits).item())

def sample_RL_action(logits: torch.Tensor, mask: ActionMask) -> tuple[int, float]:
    """Stochastic — rollout collection (training) only."""
    valid = torch.as_tensor(mask_to_array(mask), dtype=torch.bool, device=logits.device)
    masked_logits = logits.masked_fill(~valid, float("-inf"))

    dist = Categorical(logits=masked_logits)
    action = dist.sample()
    logprob = dist.log_prob(action)

    return int(action.item()), float(logprob.item())