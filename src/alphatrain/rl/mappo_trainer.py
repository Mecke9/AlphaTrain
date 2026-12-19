"""
mappo_trainer.py — ROUGH DRAFT
 
MAPPOTrainer owns the actor/critic networks (agent_networks.MAPPOModel),
SMDP-GAE, and the PPO update step.
 
Dimensions are derived directly from observation_builder.py's
obs_vector_dim() / critic_input_dim() so there's a single source of truth
for obs_dim / state_dim — both depend on n_zones, which is only known once
context_static["zones"] is built at the top of an episode in
traci_simulation.py.
 
IMPORTANT: state_dim uses critic_input_dim(n_zones), NOT
global_state_dim(n_zones). traci_simulation.py always feeds the critic
current_global_vec concatenated with encode_agent_features(...) (see line
458), which is the larger of the two — building the Critic with
global_state_dim would give it the wrong input size.
 
Wiring into traci_simulationg.py:
 
    trainer = MAPPOTrainer(n_zones=n_zones, cfg=PPOConfig())
    actor_policy = trainer.act_logits   # replaces the undefined placeholder
    critic_fn    = trainer.value        # replaces the undefined placeholder
 
    ... run the episode loop exactly as today, filling `buffer` ...
 
    stats = trainer.update(buffer)      # GAE + PPO epochs, in one call
    buffer.clear()
 
"""
 
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from typing import Dict
 
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
 
from alphatrain.rl.agent_networks import MAPPOModel
from alphatrain.rl.observation_builder import obs_vector_dim, critic_input_dim
from alphatrain.rl.transition_buffer import RolloutBuffer
from alphatrain.actions.actions import Action  
 


@dataclass
class PPOConfig:
    gamma: float = 0.99942 # Time step discounting, for the next state value (Base it on half-life) 
    lam: float = 0.95 # Variance/bias trade off (TD-error vs bootstraping): Lower when the critic is trusted
    clip_eps: float = 0.2 # Bigger, faster policy movement per update but riskier. (Reward normalization prefered over increasing clipping range)
    value_clip_eps: float = 1.0 # Follows ValueNorm
    entropy_coef: float = 0.015 # Exploration tuning. Lower value speeds up convergence but lowers exploration, favoring frequently visited actions
    entropy_coef_reroute: float = 0.05 # Extra exploration weight applied ONLY at decision points where a reroute (OVERTAKE/LET_PASS/PLATFORM_SWAP) was offered by the mask. STOP/PROCEED dominate the raw action mix, so a single flat entropy_coef mostly protects their entropy and gives negligible pressure to keep exploring the rarer reroute options

    value_coef: float = 0.5 # Scales the critic's gradient norm
    actor_lr: float = 6e-4 # How fast learning occurs (step size). Larger results in faster but noisier updates
    critic_lr: float = 1e-3 # Right now the critic takes larger steps
    epochs: int = 5 # (10)More epochs, higher sampling efficiency. Larger drift from sampling policy. Lower requires more data but safer (original PPO paper uses 10-15 epochs)
    minibatch_size: int = 64 # Smaller: Noisier but more updates, Larger: smoother but fewever updates
    max_grad_norm: float = 0.5 # Critic learning speed: Larger allows for bigger corrective steps
    normalize_advantages: bool = True # Normalizes advantage. Turning it off results in episode-dependent magnitude driven policy loss
    truncation_bootstrap: bool = True   # bootstrap V(next_global_state) only for options closed by the horizon
    huber_delta: float = 1.5           # value loss is quadratic below this (normalized units), linear above
    value_norm_beta: float = 0.999    # ValueNorm EMA decay per PPO update


    hidden_dim: int = 128 # Size of neural network
    device: str = "cpu"#GPU compatible?? 


    partner_weight: float = 1.0 # Local consideration
    global_weight:  float = 0.5 # Global consideration
    reward_scale:   float = 1.0   # fixed constant, see normalization


    min_transitions_per_update: int = 4096

class ValueNorm:
    def __init__(self, beta=0.999, eps=1e-5):
        self.beta, self.eps = beta, eps
        self.mean = self.mean_sq = self.debias = 0.0

    def update(self, x):
        x = np.asarray(x, dtype=np.float64); b = self.beta
        self.mean    = b*self.mean    + (1-b)*x.mean()
        self.mean_sq = b*self.mean_sq + (1-b)*(x**2).mean()
        self.debias  = b*self.debias  + (1-b)

    def _stats(self):
        d = max(self.debias, self.eps)
        m = self.mean/d
        return m, max(self.mean_sq/d - m*m, 1e-2)
    
    def normalize(self, x):   
        m, v = self._stats()
        return (x - m)/np.sqrt(v)
    
    def denormalize(self, x): 
        m, v = self._stats() 
        return x*np.sqrt(v) + m

    def state_dict(self): 
        return {"mean": self.mean, "mean_sq": self.mean_sq, "debias": self.debias}
    
    def load_state_dict(self, s): 
        self.mean, self.mean_sq, self.debias = s["mean"], s["mean_sq"], s["debias"]
 


class MAPPOTrainer:
    def __init__(self, n_zones: int, cfg: PPOConfig = PPOConfig()):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
 
        # Single source of truth for network shapes — see module docstring.
        self.obs_dim = obs_vector_dim(n_zones)
        self.state_dim = critic_input_dim(n_zones)
 
        self.model = MAPPOModel(self.obs_dim, self.state_dim, cfg.hidden_dim).to(self.device)
        self.actor_optim = optim.Adam(self.model.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optim = optim.Adam(self.model.critic.parameters(), lr=cfg.critic_lr)
 
        self.vn = ValueNorm(beta=cfg.value_norm_beta)


 
    # ------------------------------------------------------------------
    # Rollout-time calls — numpy in/out, no_grad, matching the call sites
    # already present in traci_simulation.py (actor_policy / critic_fn).
    # ------------------------------------------------------------------
 
    @torch.no_grad()
    def act_logits(self, obs_vec: np.ndarray) -> torch.tensor:
        """Raw actor logits for one vehicle. Masking + sampling stays in
        sample_RL_action(), unchanged from the current rollout loop."""
        obs_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=self.device)
        return self.model.forward_actor(obs_t)
 
    @torch.no_grad()
    def value(self, critic_input: np.ndarray) -> float:
        """Scalar V(s) for one vehicle's critic input (global_vec + agent
        features), in normalized units."""
        state_t = torch.as_tensor(critic_input, dtype=torch.float32, device=self.device)
        normalized = self.model.forward_critic(state_t).item()
        return normalized
 
    # ------------------------------------------------------------------
    # SMDP-GAE:  
    # bootstrapping can use a real V(next_global_state) instead of the
    # rate-extrapolation hack.
    # ------------------------------------------------------------------
 
    def compute_gae(self, buffer):
        gamma, lam = self.cfg.gamma, self.cfg.lam
        alpha_opp, alpha_glob = self.cfg.partner_weight, self.cfg.global_weight
        all_tr = buffer.all_transitions()
        for tr in all_tr:                       # normalizer stats are frozen for this whole call
            local = tr.own_cost_delta + alpha_opp * tr.partner_cost_delta
            rest = max(0.0, tr.global_cost_delta - tr.own_cost_delta - tr.partner_cost_delta)
            rest_per_vehicle = rest / max(tr.n_rest_at_open, 1)
            tr.training_reward = -(local + alpha_glob * rest_per_vehicle) / self.cfg.reward_scale
            tr.value_raw = float(self.vn.denormalize(tr.value))

        for traj in buffer.agent_trajectories().values():
            if not traj:
                continue
            last = traj[-1]
            next_value, next_adv = 0.0, 0.0
            if (self.cfg.truncation_bootstrap and not last.done
                    and last.termination_reason == "episode_end"
                    and last.next_global_state is not None):
                next_value = float(self.vn.denormalize(self.value(last.next_global_state)))
            for tr in reversed(traj):
                g = gamma ** tr.controllable_dt
                delta = tr.training_reward + g * next_value - tr.value_raw
                tr.advantage = delta + g * lam * next_adv
                tr.return_ = tr.advantage + tr.value_raw
                next_value, next_adv = tr.value_raw, tr.advantage

        if self.cfg.normalize_advantages and all_tr:
            by_ep = defaultdict(list)
            for tr in all_tr:
                by_ep[tr.episode].append(tr)
            all_advs = np.array([t.advantage for t in all_tr], dtype=np.float32)
            g_mean, g_std = all_advs.mean(), all_advs.std() + 1e-8
            for trs in by_ep.values():
                if len(trs) >= 30:
                    a = np.array([t.advantage for t in trs], dtype=np.float32)
                    mean, std = a.mean(), a.std() + 1e-8
                else:                                  # too few to estimate; fall back to batch stats
                    mean, std = g_mean, g_std
                for t in trs:
                    t.advantage = (t.advantage - mean) / std
 
    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------
 
    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        self.compute_gae(buffer)
        batch = buffer.to_arrays()

        obs           = torch.as_tensor(batch["obs"], device=self.device)
        global_state  = torch.as_tensor(batch["global_state"], device=self.device)
        actions       = torch.as_tensor(batch["actions"], device=self.device)
        masks         = torch.as_tensor(batch["action_masks"], device=self.device)
        old_logprobs  = torch.as_tensor(batch["old_logprobs"], device=self.device)
        advantages    = torch.as_tensor(batch["advantages"], device=self.device)

        # --- Update ValueNorm ONCE per PPO update ---

        returns_np    = batch["returns"]      # raw reward units, before ValueNorm
 
        # old_values are in the ValueNorm coordinate system used during rollout.
        # Convert them back to raw value units before changing ValueNorm statistics.
        old_mean, old_var = self.vn._stats()
        old_values_raw_np = (
            batch["old_values"] * np.sqrt(old_var) + old_mean
        )

        # Update ValueNorm once for the whole PPO update.
        self.vn.update(returns_np)

        # Now put both targets and old values into the SAME new ValueNorm frame.
        returns_normalized_np = self.vn.normalize(returns_np)
        old_values_normalized_np = self.vn.normalize(old_values_raw_np)

        returns = torch.as_tensor(
            returns_normalized_np, dtype=torch.float32, device=self.device
        )
        old_values = torch.as_tensor(
            old_values_normalized_np, dtype=torch.float32, device=self.device
        )
 
        n = obs.shape[0]
        idx = np.arange(n)
        stats = {
            "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
            "entropy_common": 0.0, "entropy_reroute": 0.0,
            "explained_variance": 0.0, "approx_kl": 0.0, "clip_frac": 0.0,
            "updates": 0, "ev_updates": 0, "reroute_updates": 0,
        }
 
        stats["return_norm_mean"] = returns.mean().item()
        stats["return_norm_std"] = returns.std().item()
        stats["adv_mean"] = advantages.mean().item()
        stats["adv_std"] = advantages.std().item()
 


        vn_mean, vn_var = self.vn._stats()
        all_tr = buffer.all_transitions()
        stats["training_reward_std"] = float(np.std([tr.training_reward for tr in all_tr]))
        stats["own_cost_mean"] = float(np.mean([tr.own_cost_delta for tr in all_tr]))
        stats["partner_cost_mean"] = float(np.mean([tr.partner_cost_delta for tr in all_tr]))
        stats["rest_per_vehicle_mean"] = float(np.mean([
            max(0.0, tr.global_cost_delta - tr.own_cost_delta - tr.partner_cost_delta) / max(tr.n_rest_at_open, 1)
            for tr in all_tr]))
        stats["value_norm_mean"] = float(vn_mean)
        stats["value_norm_std"] = float(np.sqrt(vn_var))
        stats["training_reward_mean"] = float(np.mean([tr.training_reward for tr in all_tr]))
        stats["mean_n_active"] = float(np.mean([tr.n_active_at_open for tr in all_tr]))


        for _ in range(self.cfg.epochs):

            np.random.shuffle(idx)
            for start in range(0, n, self.cfg.minibatch_size):
                mb_idx = idx[start:start + self.cfg.minibatch_size]
                if len(mb_idx) < 8:
                    continue
                mb = torch.as_tensor(mb_idx, device=self.device)
 
                logprob, entropy, value = self.model.evaluate_actions(
                    obs[mb], global_state[mb], actions[mb], masks[mb],
                )
                value = value.squeeze(-1)
                # Mask-aware entropy split
                reroute_bits = (
                    masks[mb][:, int(Action.OVERTAKE)]
                    | masks[mb][:, int(Action.LET_PASS)]
                    | masks[mb][:, int(Action.PLATFORM_SWAP)]
                ).bool()

                entropy_reroute_mb = entropy[reroute_bits].mean() if reroute_bits.any() else torch.tensor(0.0, device=self.device)
                entropy_common_mb  = entropy[~reroute_bits].mean() if (~reroute_bits).any() else torch.tensor(0.0, device=self.device)
 
                log_ratio = torch.clamp(logprob - old_logprobs[mb], -20.0, 20.0) # Numerical safety valve (handling low entropy policies whrer a rare action occurs)
                ratio = torch.exp(log_ratio)
                adv = advantages[mb]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                target = returns[mb]
                
                value_clipped = old_values[mb] + torch.clamp(value - old_values[mb],
                                                            -self.cfg.value_clip_eps, self.cfg.value_clip_eps)
                hd = self.cfg.huber_delta
                value_loss = torch.max(F.huber_loss(value, target, delta=hd, reduction="none"),
                                    F.huber_loss(value_clipped, target, delta=hd, reduction="none")).mean()
 
                entropy_bonus = entropy.mean()
 
                loss = (policy_loss
                    + self.cfg.value_coef * value_loss
                    - self.cfg.entropy_coef * entropy_common_mb
                    - self.cfg.entropy_coef_reroute * entropy_reroute_mb)

                if not torch.isfinite(loss):
                    print(f"[update] skipping non-finite loss at n={mb.numel()}: {loss.item()}")
                    continue

                self.actor_optim.zero_grad()
                self.critic_optim.zero_grad()
                loss.backward()
                actor_norm = nn.utils.clip_grad_norm_(self.model.actor.parameters(), self.cfg.max_grad_norm)
                critic_norm = nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.cfg.max_grad_norm)
                if not (torch.isfinite(actor_norm) and torch.isfinite(critic_norm)):
                    print(f"[update] skipping non-finite grad norm: actor={actor_norm.item()}, critic={critic_norm.item()}")
                    self.actor_optim.zero_grad()
                    self.critic_optim.zero_grad()
                    continue

                self.actor_optim.step()
                self.critic_optim.step()
 
                with torch.no_grad():
                    y_true = target
                    y_pred = value
 
                    if y_true.numel() >= 2:
                        var_y = torch.var(y_true)
                        ev = 1 - torch.var(y_true - y_pred) / (var_y + 1e-8)
                        stats["explained_variance"] += ev.item()
                        stats["ev_updates"] += 1
 
                    # k3 estimator (http://joschu.net/blog/kl-approx.html) --
                    # low-variance, unbiased, and always >= 0, unlike the
                    # naive (old_logprob - logprob).mean().
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_frac = (torch.abs(ratio - 1) > self.cfg.clip_eps).float().mean()
 
                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy_bonus.item()
                stats["entropy_common"] += entropy_common_mb.item()
                if reroute_bits.any():
                    stats["entropy_reroute"] += entropy_reroute_mb.item()
                    stats["reroute_updates"] += 1
                stats["approx_kl"] += approx_kl.item()
                stats["clip_frac"] += clip_frac.item()
                stats["updates"] += 1

 
        for k in ("policy_loss", "value_loss", "entropy", "entropy_common", "approx_kl", "clip_frac"):
            stats[k] /= max(stats["updates"], 1)
        stats["entropy_reroute"] /= max(stats["reroute_updates"], 1)
        stats["explained_variance"] /= max(stats["ev_updates"], 1)
        del stats["ev_updates"]
        del stats["reroute_updates"]  # internal denominator only, not a metric to log
        return stats