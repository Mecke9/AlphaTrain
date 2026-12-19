"""
feasibility.py -- how many vehicles could possibly complete this episode?

For each scheduled vehicle:

    slack = horizon - (depart_s + free_flow_s + unavoidable_delay_s)

slack < 0 means the vehicle cannot reach its destination before the episode
ends even with perfect dispatching, given the disturbances it was handed.
`feasible_ceiling` is the share of vehicles with slack >= 0 -- an optimistic
upper bound on completion_ratio (it ignores knock-on blocking of other
vehicles, so the real achievable ceiling is somewhat lower).

How to read it next to completion_ratio:
    ceiling falls with difficulty, completion tracks it   -> infeasibility
    ceiling stays high, completion falls                  -> policy (or cascade
                                                             blocking) problem
    uncompleted_feasible_frac  = feasible but not arrived  -> the policy-side loss
    uncompleted_infeasible_frac = infeasible and not arrived -> the environment-side loss

Inputs you must provide per vehicle (seconds), built in run_episode():
    free_flow_s[vid]   : nominal traversal time of the vehicle's route/vtype
                         including scheduled dwell (the same quantity the
                         schedule generator uses for last-departure time).
    unavoidable_s[vid] : delay the policy cannot avoid (forced stoppages,
                         infrastructure blocks on its route, dwell variance) --
                         whatever metrics.compute_unavoidable() sums per vehicle.
"""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

FEASIBILITY_FIELDS = (
    "feasible_ceiling",
    "uncompleted_feasible_frac",
    "uncompleted_infeasible_frac",
    "never_departed_frac",
    "slack_mean_s",
    "slack_p10_s",
    "slack_min_s",
    "unavoidable_mean_s",
    "frac_unavoidable_over_norm",
)


def feasibility_report(
    vehicles: Iterable,
    departed_ever: set,
    arrived_ever: set,
    time_horizon_s: float,
    free_flow_s: Dict[str, float],
    unavoidable_s: Dict[str, float],
    delay_norm_s: float = 1800.0,
) -> dict:
    vehicles = list(vehicles)
    n = len(vehicles)
    if n == 0:
        return {k: 0.0 for k in FEASIBILITY_FIELDS}

    slack, unav = [], []
    feasible = unc_feas = unc_infeas = never_dep = over_norm = 0
    for v in vehicles:
        vid = v.vehicle_id
        u = float(unavoidable_s.get(vid, 0.0))
        s = time_horizon_s - (v.depart_s + free_flow_s[vid] + u)
        slack.append(s)
        unav.append(u)
        ok = s >= 0.0
        feasible += int(ok)
        over_norm += int(u > delay_norm_s)
        if vid not in arrived_ever:
            if ok:
                unc_feas += 1
            else:
                unc_infeas += 1
        if vid not in departed_ever:
            never_dep += 1

    slack = np.asarray(slack, dtype=float)
    return {
        "feasible_ceiling": feasible / n,
        "uncompleted_feasible_frac": unc_feas / n,
        "uncompleted_infeasible_frac": unc_infeas / n,
        "never_departed_frac": never_dep / n,
        "slack_mean_s": float(slack.mean()),
        "slack_p10_s": float(np.percentile(slack, 10)),
        "slack_min_s": float(slack.min()),
        "unavoidable_mean_s": float(np.mean(unav)),
        "frac_unavoidable_over_norm": over_norm / n,
    }