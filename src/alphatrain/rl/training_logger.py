"""
training_logger.py

Formatting and persistence for the outer training loop's per-flush
statistics -- action mix, PPO update stats, and the incremental CSV that
pairs those against the true episode societal cost from metrics.py.

Deliberately separate from both helper_functions.py (simulation/topology
utilities -- block/zone mapping, reroute application) and
traci_simulation.py (one episode's TraCI rollout). Nothing here touches
TraCI, the network, or an episode in progress -- it only formats/persists
numbers that already exist by the time train.py's outer loop calls it,
after run_episode() has returned.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict
import csv
import json
from alphatrain.sim.feasibility import FEASIBILITY_FIELDS


_TRAINING_LOG_FIELDS = (
    "episode", "n_transitions",
    # True cost, straight from metrics.py -- the ground truth this whole
    # training run is trying to drive down. Independent of any
    # normalization happening inside the trainer. Kept for reference even
    # though episode_cost_fraction (see below) is the primary metric to
    # actually track once vehicle count varies episode to episode.
    "episode_societal_cost_sek", "episode_unavoidable_cost_sek", "episode_completion_ratio",
    "episode_n_vehicles", "episode_n_unique_conflicts",
    # episode_vehicle_invariant_cost_sek: (cost - unavoidable) / n_vehicles,
    # SEK/vehicle -- removes the "more vehicles = more total cost" confound,
    # but still moves with fleet composition (load, cost rate, type mix).
    # episode_cost_fraction: (cost - unavoidable) / cost, bounded [0, 1]
    # regardless of vehicle count, load, cost rate, or type mix -- 0 =
    # policy performed perfectly given the disturbances, approaches 1 as
    # more of the cost becomes policy-attributable. The truly
    # episode-invariant one of the two.
    "episode_vehicle_invariant_cost_sek", "episode_cost_fraction",
    # Configured DisturbanceConfig counts this episode was sampled with (see
    # difficulty.sample_disturbance()) -- not independently verified against
    # what DisturbanceManager actually triggered at runtime.
    "episode_n_vehicle_stop_disturbances", "episode_n_infra_block_disturbances",

    "policy_loss", "value_loss", "entropy","entropy_common", "entropy_reroute", "explained_variance",
    "approx_kl", "clip_frac", "return_norm_mean", "return_norm_std",
    "training_reward_mean", "training_reward_std",
    "own_cost_mean", "partner_cost_mean", "rest_per_vehicle_mean",
    "adv_mean", "adv_std",
    "value_norm_mean", "value_norm_std", "mean_n_active",
    # STOP/PROCEED option-closure reasons, pooled across both actions and
    # expressed as a share of all STOP+PROCEED closures this flush -- lets
    # you plot churn over the run rather than reading one flush's printed
    # breakdown at a time. See _stop_proceed_churn() below for exactly what
    # each reason means post the edge_idx-vs-conflict_vid relaxation.
    "pct_conflict_changed", "pct_conflict_resolved", "pct_timeout", "pct_fail_safe",
    "reward_variance_json",
    
) + ("t_traffic", "t_disturbance") + FEASIBILITY_FIELDS


def _stop_proceed_churn(action_summary: dict) -> dict:
    """Pools STOP+PROCEED termination_reasons into percentages of all
    STOP+PROCEED closures this flush. OVERTAKE/LET_PASS/PLATFORM_SWAP are
    excluded -- their only reason is "reroute_complete" (or "episode_end" or "arrived"),
    not the conflict-churn question this is tracking.

    conflict_changed : a genuinely different vehicle became the nearest
                        conflict -- a real new decision situation.
    conflict_resolved: no conflict at all anymore -- the option ran its
                        course normally.
    timeout          : hit the 100s safety valve (MAX_HOLD_S in
                        transition_buffer.py) without resolving either way.
    fail_safe        : should be ~0 in practice; a non-zero share here
                        signals option_close_reason()
                        disagreeing about when an option ended, worth
                        investigating directly rather than tuning around.
    """
    reasons_total: Dict[str, int] = {}
    total = 0
    for name in ("STOP", "PROCEED"):
        group = action_summary.get(name)
        if not group:
            continue
        total += group["count"]
        for reason, count in (group.get("termination_reasons") or {}).items():
            reasons_total[reason] = reasons_total.get(reason, 0) + count

    if total == 0:
        return {"pct_conflict_changed": 0.0, "pct_conflict_resolved": 0.0,
                "pct_timeout": 0.0, "pct_fail_safe": 0.0}

    return {
        "pct_conflict_changed": reasons_total.get("conflict_changed", 0) / total,
        "pct_conflict_resolved": reasons_total.get("conflict_resolved", 0) / total,
        "pct_timeout": reasons_total.get("timeout", 0) / total,
        "pct_fail_safe": reasons_total.get("fail_safe", 0) / total,
    }


def append_training_log_row(path: str, row: dict, overwrite: bool = False) -> None:
    """Appends one row per flush. Writes the header on first use so a run
    can be tailed/plotted while it's still going, rather than only getting
    a training log at the very end (unlike metrics.write_csv today).

    overwrite=True truncates the file before writing this row -- meant to
    be passed True on exactly the FIRST call of a fresh (non-resumed)
    training session, so a previous session's leftover rows at this same
    path don't get silently mixed into the new run's curve. Every later
    call in that same session, and every call during a resumed session
    (where continuing the same curve is the whole point), should pass
    overwrite=False (the default) to append normally. The caller (train.py)
    owns deciding WHEN overwrite=True applies -- this function only knows
    how to do it, not when."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "a"
    write_header = overwrite or not file_path.exists()
    with open(file_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_TRAINING_LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def training_log_row(episode, n_transitions: int, last_episode: dict,
                      stats: dict, action_summary: dict, reward_variance: dict) -> dict:
    """Assembles one row from run_episode's just-logged metrics.py entry,
    trainer.update()'s stats dict, buffer.action_stats()'s action summary,
    and buffer.reward_variance_report()'s per-action/per-dt-bucket reward
    breakdown (JSON-encoded -- see plot_training_log.py's
    plot_reward_variance_tables() for how it's read back and pooled across
    flushes). Kept as a shared helper so the mid-loop flush and the final
    flush in train.py build identical rows rather than duplicating the
    dict-construction twice."""
    return {
        "episode": episode,
        "n_transitions": n_transitions,
        "episode_societal_cost_sek": last_episode["total_cost"],
        "episode_unavoidable_cost_sek": last_episode["unavoidable_cost"],
        "episode_completion_ratio": last_episode["completion_ratio"],
        "episode_n_vehicles": last_episode["n_vehicles"],
        "episode_vehicle_invariant_cost_sek": last_episode["vehicle_invariant_cost"],
        "episode_cost_fraction": last_episode["cost_fraction"],
        "episode_n_vehicle_stop_disturbances": last_episode["n_vehicle_stop_disturbances"],
        "episode_n_infra_block_disturbances": last_episode["n_infra_block_disturbances"],
        "episode_n_unique_conflicts": last_episode["n_unique_conflicts"],
        **{k: stats[k] for k in _TRAINING_LOG_FIELDS if k in stats},
        **_stop_proceed_churn(action_summary),
        "reward_variance_json": json.dumps(reward_variance),
        **{k: last_episode[k] for k in ("t_traffic", "t_disturbance") + FEASIBILITY_FIELDS if k in last_episode},
    }


def format_action_mix(action_summary: dict) -> str:
    """Matches the '[flush at episode N] action mix --' block: one padded
    line per action with its share of the flush, mean/max decision time,
    and a breakdown of WHY each option in that group closed (from
    action_stats()'s termination_reasons Counter) -- e.g. how many
    STOP/PROCEED options ended because a genuinely different vehicle
    became the conflict (conflict_changed) vs. the conflict just resolving
    (conflict_resolved) vs. hitting the 100s timeout, vs. fail_safe cases
    that shouldn't normally occur. This is what makes it possible to see
    whether the edge_idx-vs-conflict_vid relaxation in transition_buffer.py
    actually reduced churn, rather than just eyeballing dt_mean."""
    total = sum(s["count"] for s in action_summary.values())
    lines = ["action mix --"]
    for name, s in action_summary.items():
        pct = 100 * s["count"] / total if total else 0.0
        lines.append(
            f"  {name + ':':<15}{s['count']:>6} ({pct:4.1f}%, "
            f"dt_mean={s['dt_mean']:.1f}s, dt_max={s['dt_max']:.1f}s)"
        )
        reasons = s.get("termination_reasons") or {}
        if reasons:
            reason_str = ", ".join(f"{reason}={count}" for reason, count in sorted(reasons.items()))
            lines.append(f"      reasons: {reason_str}")
    return "\n".join(lines)


def _format_metric(value: float) -> str:
    """Large values get a k/M suffix;
    small ones (policy_loss, approx_kl, clip_frac) keep enough decimals
    to stay visible instead of rounding to 0.000; everything else gets a
    plain 3-decimal float. value_loss is now in normalized units."""
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:.2f}k"
    if 0 < magnitude < 0.01:
        return f"{value:.5f}"
    return f"{value:.3f}"


_PPO_STAT_ORDER = (
    "policy_loss", "value_loss", "entropy", "entropy_common", "entropy_reroute", "explained_variance",
    "approx_kl", "clip_frac", "return_norm_mean", "return_norm_std",
    "training_reward_mean", "training_reward_std",
    "own_cost_mean", "partner_cost_mean", "rest_per_vehicle_mean",
    "adv_mean", "adv_std",
    "value_norm_mean", "value_norm_std", "mean_n_active",
)


def format_ppo_stats(stats: dict) -> str:
    return "\n".join(
        f"  {k}={_format_metric(stats[k])}" for k in _PPO_STAT_ORDER if k in stats
    )