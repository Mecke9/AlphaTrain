"""
rule_based_policy.py

Rule-based dispatcher baselines that plug into run_episode() in place of the
MAPPO actor. They see exactly what the actor sees (per-agent obs dict, action
mask, timetable conflict) and return an Action, so everything downstream
(ActionExecutor, option open/close, safety layer, metrics) is unchanged.

Policies
--------
RuleBasedPolicy("cost")   -- the vehicle with the higher effective cost rate
                             (cost_rate * active load, SEK/h) gets priority.
RuleBasedPolicy("delay")  -- the more delayed vehicle gets priority.
GreedyProceedPolicy       -- PROCEED whenever legal, else STOP. Sanity floor:
                             shows what the safety layer alone achieves.

Rule summary (conflict partner is another vehicle)
--------------------------------------------------
Higher priority:
    arrives second and OVERTAKE offered -> OVERTAKE
    else PROCEED if legal, else STOP
Lower priority:
    arrives first   -> LET_PASS if offered, else PLATFORM_SWAP if offered, else STOP
    arrives second  -> PROCEED if legal, else STOP  (the reservation layer already
                       keeps it behind the first arrival)
Conflict partner is an infrastructure closure:
    OVERTAKE (detour) if offered, else PROCEED if legal, else STOP

"Arrives first" mirrors block_manager._evaluate(): the smaller conflict entry
value (conflicts[vid][1]) arrives first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from alphatrain.actions.actions import Action

_INFRA = "__infrastructure__"


@dataclass
class RuleBasedPolicy:
    priority_mode: str = "cost"  # "cost" | "delay"

    def _own_has_priority(self, vid: str, partner: str, obs: dict) -> bool:
        if self.priority_mode == "delay":
            own, opp = obs["delay"], obs["opponent_delay"]
        else:
            own, opp = obs["effective_cost_rate"], obs["opponent_effective_cost_rate"]
        if own != opp:
            return own > opp
        if obs["delay"] != obs["opponent_delay"]:
            return obs["delay"] > obs["opponent_delay"]
        return vid < partner  # deterministic final tie-break

    def decide(self, vid: str, obs: dict, obs_vec: np.ndarray, mask: np.ndarray, conflicts: Dict[str, Optional[tuple]]) -> Action:
        """Should probably add overtake as an allowed action if the vehicle in front is currently being forced held"""
        def ok(a: Action) -> bool:
            return bool(mask[int(a)])

        proceed_or_stop = Action.PROCEED if ok(Action.PROCEED) else Action.STOP

        entry = conflicts.get(vid)
        if entry is None:
            return proceed_or_stop

        _, ttc_own, partner = entry

        if partner == _INFRA:
            if ok(Action.OVERTAKE):
                return Action.OVERTAKE
            return proceed_or_stop

        other = conflicts.get(partner)

        ttc_opp = other[1] if other is not None else float("inf")
        partner_opp = other[2] if other is not None else None

        if partner_opp != vid:
            return proceed_or_stop

        arrives_first = ttc_own <= ttc_opp

        if self._own_has_priority(vid, partner, obs):
            if not arrives_first and ok(Action.OVERTAKE):
                return Action.OVERTAKE
            return proceed_or_stop

        let_pass_gap = 60.0 # seconds

        if arrives_first:
            if ok(Action.LET_PASS):
                if ttc_own < let_pass_gap:
                    return Action.LET_PASS
            if ok(Action.PLATFORM_SWAP):
                return Action.PLATFORM_SWAP
            return proceed_or_stop
        return proceed_or_stop


class GreedyProceedPolicy:
    def decide(self, vid: str, obs: dict, obs_vec: np.ndarray, mask: np.ndarray, conflicts: Dict[str, Optional[tuple]]) -> Action:
        return Action.PROCEED if mask[int(Action.PROCEED)] else Action.STOP


def make_policy(name: str):
    if name == "rule_cost":
        return RuleBasedPolicy("cost")
    if name == "rule_delay":
        return RuleBasedPolicy("delay")
    if name == "greedy":
        return GreedyProceedPolicy()
    raise ValueError(f"unknown policy '{name}' (rule_cost | rule_delay | greedy)")