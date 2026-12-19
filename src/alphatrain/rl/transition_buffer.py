from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np
import re

from alphatrain.actions.actions import Action

def route_id_from_vid(vid: str) -> str:
    """Extracts the route name from the vehicle name"""
    return re.sub(r'_\d{4}$', '', vid)

@dataclass
class Transition:
    vid: str
    episode: int

    # Decision-time information
    obs_vec: np.ndarray
    global_state: np.ndarray
    action: int
    value: float # The V_old in equations
    logprob: float # Logprob_old equations
    action_mask: np.ndarray

    # SMDP outcome
    n_active_at_open: int = 1 # Number of active vehicles at the time of option commit, used for normalizing the reward
    n_rest_at_open: int = 1
    global_cost_delta: Optional[float] = None


    own_cost_delta: Optional[float] = None     # this vehicle's own controllable-cost delta, raw SEK
    partner_cost_delta: Optional[float] = None # the conflict vehicle's controllable-cost delta, raw SEK
    training_reward: Optional[float] = None    # Blended reward
    value_raw: Optional[float] = None          # ValueNorm-denormalized V(s), set in compute_gae

    done: bool = False
    dt: Optional[float] = None
    controllable_dt: Optional[float] = None   # dt minus excluded (dwell/forced-hold) time
    termination_reason: Optional[str] = None   # "timeout" | "conflict_changed" |"reroute_complete" | "episode_end" | "fail_safe"| "conflict_resolved" | "safety_interrupted" | "arrived"

    # Next decision state
    next_obs_vec: Optional[np.ndarray] = None  
    next_global_state: Optional[np.ndarray] = None

    advantage: Optional[float] = None
    return_: Optional[float] = None

@dataclass
class ActiveOption:
    """
    In-flight macro-action for one vehicle (semi-MDP option): committed to
    until option_close_reason() fires, not re-chosen every step. Lives in
    traci_simulation's `open_transition` dict, one per vehicle with an
    unresolved commitment, until it's converted into a closed Transition
    via close_option() and pushed into the RolloutBuffer.
    """
    vid:           str
    episode:       int

    action:        Action
    obs_vec:       np.ndarray
    global_state:  np.ndarray
    action_mask:   np.ndarray
    value:         float # The V_old in equations
    logprob:       float # Logprob_old equations
    decision_time: float # Only used at closing time to compute delta t

    global_cost_at_open: float # The societal cost accumulated 
    own_cost_at_open: float 

    partner_vid:   Optional[str] = None
    partner_cost_at_open: float = 0.0

    excluded_time: float = 0.0 # dwell/forced hold time
    n_active_at_open: int = 1 # Number of active vehicles at the time of option commit, used for normalizing the reward

    conflict_key:  Optional[tuple] = None  # (edge_idx, conflict_vid) at commit time --
                                            # only element [1] (conflict_vid) is compared
                                            # against on each step now (see
                                            # option_close_reason);
                                            # edge_idx is kept here only in case it's
                                            # useful for logging/debugging, not for the
                                            # termination check itself.
    
    n_rest_at_open: int = 1

MAX_HOLD_S = 100.0  # safety valve — tune against episode horizon

_DT_BUCKETS = [(0.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, 120.0), (120.0, float("inf"))]
_DT_BUCKET_LABELS = ["0-15s", "15-30s", "30-60s", "60-120s", "120s+"]


REROUTE_ACTIONS = (Action.OVERTAKE, Action.LET_PASS, Action.PLATFORM_SWAP)

# Minimum option age (s) before a newly available reroute may interrupt STOP/PROCEED.
# None disables the interrupt for that action.
REROUTE_INTERRUPT_MIN_AGE_S = {
    Action.OVERTAKE:      0.0,
    Action.PLATFORM_SWAP: 0.0,
    Action.LET_PASS:      30.0,
}

def newly_offered_reroute(option: ActiveOption, current_mask: np.ndarray, current_time: float) -> bool:
    """A reroute bit present now that was not in the mask at commit time, on an option old enough."""
    age = current_time - option.decision_time
    for a, min_age in REROUTE_INTERRUPT_MIN_AGE_S.items():
        if min_age is None:
            continue
        if current_mask[int(a)] and not option.action_mask[int(a)] and age >= min_age:
            return True
    return False
 
def _dt_bucket_label(dt: float) -> str:
    for (lo, hi), label in zip(_DT_BUCKETS, _DT_BUCKET_LABELS):
        if lo <= dt < hi:
            return label
    return _DT_BUCKET_LABELS[-1]
 
 
def _stream_stats(vals) -> dict:
    """count/sum/sumsq rather than mean/std -- keeps this exactly poolable
    across many flushes (sum the three fields, then derive mean/std from
    the pooled totals) instead of averaging pre-computed stds, which would
    only approximate the true pooled variance."""
    arr = np.array(vals, dtype=np.float64)
    n = arr.size
    if n == 0:
        return {"count": 0, "sum": 0.0, "sumsq": 0.0}
    return {"count": int(n), "sum": float(arr.sum()), "sumsq": float((arr ** 2).sum())}


def option_close_reason(
    option: ActiveOption,
    vid: str,
    conflicts: Dict[str, tuple],
    active_reroutes: Dict[str, dict],
    current_time: float,
    safety_state,
    current_mask: np.ndarray,              
    allow_reroute_offer: bool = True,      
    last_step: bool = False,
    currently_dwelling: bool = False,
) -> Optional[str]:
    """Single source of truth for option termination.
    Returns None while the option should keep running, otherwise the close reason."""
    if last_step:
        return "episode_end"

    if option.action in (Action.STOP, Action.PROCEED):
        # Safety hold beats all conflict logic: if the simulator is forcing the
        # vehicle, the option is interrupted even if no conflict is visible.
        if currently_dwelling:            # When dwelling but not during a 
            return None
        if safety_state is not None:
            if safety_state.forced_held:                                   
                return "safety_interrupted"
            if option.action == Action.PROCEED and safety_state.speed_override == 0.0:
                return "safety_interrupted"
        if current_time - option.decision_time > MAX_HOLD_S:
            return "timeout"
        current = conflicts.get(vid)
        if current is None:
            return "conflict_resolved"
        _, _, conflict_vid = current
        prev_conflict_vid = option.conflict_key[1] if option.conflict_key is not None else None
        if conflict_vid != prev_conflict_vid:
            return "conflict_changed"
        if allow_reroute_offer and newly_offered_reroute(option, current_mask, current_time):
            return "reroute_offered"
        return None

    if option.action in (Action.OVERTAKE, Action.LET_PASS, Action.PLATFORM_SWAP):
        return None if vid in active_reroutes else "reroute_complete"

    return "fail_safe"

def close_option(option: ActiveOption, metrics, current_time: float, done: bool,
                  next_obs_vec: Optional[np.ndarray] = None, next_global_state: Optional[np.ndarray] = None, reason: Optional[str] = None) -> Transition:
    """Converts a terminated ActiveOption into a closed Transition, ready for RolloutBuffer.add()."""
    global_cost_delta = metrics.global_cost_snapshot() - option.global_cost_at_open 
    own_cost_delta = metrics.controllable_cost_snapshot(option.vid) - option.own_cost_at_open
    partner_delta = metrics.controllable_cost_snapshot(option.partner_vid) - option.partner_cost_at_open if option.partner_vid else 0.0
    
    dt = current_time - option.decision_time
    controllable_dt = max(0.0, dt - option.excluded_time)

    return Transition(
        vid=option.vid,
        episode=option.episode,
        obs_vec=option.obs_vec,
        global_state=option.global_state,
        action=int(option.action),
        value=option.value, #V(s)-critics prediction, at commit time
        logprob=option.logprob,
        action_mask=option.action_mask,
        global_cost_delta= global_cost_delta, # positive SEK; sign flipped in compute_gae.
        own_cost_delta=own_cost_delta,
        done=done,
        dt=dt,
        controllable_dt=controllable_dt,
        termination_reason=reason if reason is not None else ("arrived" if done else None),
        next_obs_vec=next_obs_vec, next_global_state=next_global_state,
        n_active_at_open=option.n_active_at_open, # diagnostic only, no longer used in the reward
        partner_cost_delta= partner_delta,
        n_rest_at_open=option.n_rest_at_open
    )

class RolloutBuffer:
    """
    Flat store of closed transitions plus per-episode, per-agent trajectories.
    The buffer can span multiple episodes in case not enough transitions were 
    recorded during one episode.

    The buffer deliberately does not know about the neural network optimizer.
    MAPPOTrainer is responsible for calculating critic bootstrap values,
    SMDP-GAE, and PPO losses.
    """

    def __init__(self):
        self._all: List[Transition] = []
        self._by_agent: Dict[Tuple[int,str], List[Transition]] = defaultdict(list)

    def add(self, transition: Transition) -> None:
        if transition.global_cost_delta is None or transition.dt is None:
            raise ValueError(f"Transition for {transition.vid} added before being closed "
                              f"(reward/dt unset) — flush pending cost before buffer.add().")

        if transition.dt < 0:
            raise ValueError(
                f"Transition for {transition.vid} has negative dt."
            )
        self._all.append(transition)
        self._by_agent[(transition.episode, transition.vid)].append(transition)

    def all_transitions(self) -> List[Transition]:
        """Read-only view of every transition currently in the buffer."""
        return list(self._all)

    def __len__(self) -> int:   
        """Number of transitions in the buffer"""
        return len(self._all)

    def agent_trajectories(self) -> Dict[Tuple[int,str], List[Transition]]:
        """
        Return per-episode, per-vehicle transition sequences.

        The event-driven simulation appends transitions in closure order.
        Keyed by (episode,vid)
        """
        return self._by_agent # Change to not sort by agent but rather by route (if anything)

    def reward_variance_report(self, episode=None) -> dict:
        """
        Breaks down per-option training reward and reward-rate (training reward/dt)
    
        reward-rate exists separately from raw reward because a long-dt option
        (e.g. an uncapped PLATFORM_SWAP) will naturally accumulate a bigger raw
        cost delta just from spanning more time -- rate normalizes that out, so
        a high raw-reward variance that collapses once rated by dt points at
        "SMDP window-length variance" rather than "this action is genuinely
        noisier to take."
    
        Returns {"by_action": {...}, "by_action_rate": {...},
                "by_dt_bucket": {...}, "by_dt_bucket_rate": {...}}, each a dict
        of category -> {count, sum, sumsq}, JSON-serializable and exactly
        poolable across flushes (see plot_training_log.py's _aggregate()).
        """
        action_names = {0: "STOP", 1: "PROCEED", 2: "OVERTAKE", 3: "LET_PASS", 4: "PLATFORM_SWAP"}
        transitions = self._all if episode is None else [tr for tr in self._all if tr.episode == episode]
    
        by_action, by_action_rate = defaultdict(list), defaultdict(list)
        by_bucket, by_bucket_rate = defaultdict(list), defaultdict(list)
    
        for tr in transitions:
            name = action_names.get(tr.action, str(tr.action))
            dt = tr.dt or 0.0
            rate = tr.training_reward / dt if dt else 0.0
    
            by_action[name].append(tr.training_reward)
            by_action_rate[name].append(rate)
    
            bucket = _dt_bucket_label(dt)
            by_bucket[bucket].append(tr.training_reward)
            by_bucket_rate[bucket].append(rate)
    
        return {
            "by_action":         {k: _stream_stats(v) for k, v in by_action.items()},
            "by_action_rate":    {k: _stream_stats(v) for k, v in by_action_rate.items()},
            "by_dt_bucket":      {k: _stream_stats(v) for k, v in by_bucket.items()},
            "by_dt_bucket_rate": {k: _stream_stats(v) for k, v in by_bucket_rate.items()},
        }

    def action_stats(self, episode: Optional[int] = None) -> Dict[str, object]:
        from collections import Counter
        action_names = {0: "STOP", 1: "PROCEED", 2: "OVERTAKE", 3: "LET_PASS", 4: "PLATFORM_SWAP"}

        transitions = self._all if episode is None else [tr for tr in self._all if tr.episode == episode]

        by_action: Dict[str, List[Transition]] = defaultdict(list)
        for tr in transitions:
            by_action[action_names.get(tr.action, str(tr.action))].append(tr)

        stats = {}
        for name, group in by_action.items():
            dts = np.array([tr.dt for tr in group if tr.dt is not None], dtype=np.float32)
            reasons = Counter(tr.termination_reason for tr in group)
            stats[name] = {
                "count": len(group),
                "dt_mean": float(dts.mean()) if len(dts) else 0.0,
                "dt_median": float(np.median(dts)) if len(dts) else 0.0,
                "dt_max": float(dts.max()) if len(dts) else 0.0,
                "pct_timeout": reasons.get("timeout", 0) / len(group) if group else 0.0,
                "pct_safety_interrupted": reasons.get("safety_interrupted", 0) / len(group) if group else 0.0,
                "termination_reasons": dict(reasons),
            }
        return stats

    def to_arrays(self):
        """
        Convert closed/finalized transitions into a pooled PPO batch.

        Individual transitions are the minibatch units. The order here does
        not define the GAE ordering; GAE is calculated per vehicle first.
        """
        if not self._all:
            raise ValueError("Cannot convert an empty RolloutBuffer.")

        if any(
            tr.advantage is None or tr.return_ is None
            for tr in self._all
        ):
            raise ValueError(
                "Transitions must be finalized with advantages/returns "
                "before to_arrays() is called."
            )

        return {
            "obs": np.stack(
                [tr.obs_vec for tr in self._all]
            ).astype(np.float32),
            "global_state": np.stack(
                [tr.global_state for tr in self._all]
            ).astype(np.float32),
            "actions": np.array(
                [tr.action for tr in self._all], dtype=np.int64
            ),
            "action_masks": np.stack(
                [tr.action_mask for tr in self._all]
            ).astype(bool),
            "old_logprobs": np.array(
                [tr.logprob for tr in self._all], dtype=np.float32
            ),
            "advantages": np.array(
                [tr.advantage for tr in self._all], dtype=np.float32
            ),
            "returns": np.array(
                [tr.return_ for tr in self._all], dtype=np.float32
            ),
            "old_values": np.array(
                [tr.value for tr in self._all], dtype=np.float32
            ),
        }

    def clear(self) -> None:
        self._all.clear()
        self._by_agent.clear()