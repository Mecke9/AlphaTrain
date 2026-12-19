"""
MAPPO actor/critic networks.

Design:
- One separate actor (Shared by all).
- One separate critic (Shared by all).
- Actor uses local observation and outputs logits for the 5 discrete actions.
- Critic uses the centralized global state and outputs a scalar value.
- Both networks are 2-layer MLPs: Linear -> activation -> Linear output.

The action space matches actions.py:
    0 STOP
    1 PROCEED
    2 OVERTAKE
    3 LET_PASS
    4 PLATFORM_SWAP

Action masking is deliberately kept outside the actor network. The existing
sample_RL_action/select_RL_action functions apply the ActionMask to logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


NUM_ACTIONS = 5


class Actor(nn.Module):
    """Decentralized policy network for one MAPPO agent.

    Input:
        obs: [obs_dim] or [batch, obs_dim]

    Output:
        logits: [NUM_ACTIONS] or [batch, NUM_ACTIONS]

    The logits are unnormalized because the existing action-selection code
    applies the valid-action mask before constructing a Categorical distribution.
    """

    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()

        # 2-layer NN: input -> hidden -> action logits
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, NUM_ACTIONS),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class Critic(nn.Module):
    """Centralized value network for one MAPPO agent.

    Input:
        global_state: [state_dim] or [batch, state_dim]

    Output:
        value: [1] or [batch, 1]

    In MAPPO, the critic can see global information while the actor only sees
    the agent's local observation.
    """

    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()

        # 2-layer NN: global state -> hidden -> scalar value
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        return self.net(global_state)


class MAPPOModel(nn.Module):
    """Shared MAPPO function approximators using NN.

    The actor is parameter-shared across all agents and receives each agent's
    local observation.

    The critic is centralized and receives the global state.

    A single instance of this model is used for the entire multi-agent system.
    """

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.actor = Actor(obs_dim, hidden_dim)
        self.critic = Critic(state_dim, hidden_dim)

    def forward_actor(
        self,
        obs: torch.Tensor,

    ) -> torch.Tensor:
        """Forward pass for the actor network"""
        logits = self.actor(obs)
        return logits

    def forward_critic(
        self,
        global_state: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass critic"""
        value = self.critic(global_state)
        return value

    def distribution(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> Categorical:
        """Create the actor's categorical distribution.

        action_mask:
            Boolean tensor shaped [5] or [batch, 5], where True means the
            action is valid. Invalid actions receive -inf logits.

        This mirrors the masking logic already used by sample_RL_action() and
        select_RL_action().
        """
        logits = self.forward_actor(obs)

        if action_mask is not None:
            action_mask = action_mask.to(device=logits.device, dtype=torch.bool)
            logits = logits.masked_fill(~action_mask, float("-inf"))

        return Categorical(logits=logits)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        global_state: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ):
        dist = self.distribution(obs, action_mask)

        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        value = self.forward_critic(global_state)

        return log_prob, entropy, value


