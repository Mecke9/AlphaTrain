"""
plot_training_log.py

Reads the training_log.csv produced during training (see
RL_folder/training_logger.py, written from train.py's flush loop) and
plots convergence.

Deliberately split across several panels rather than one shared axis --
episode_societal_cost_sek lives in the 10^5-10^6 SEK range, value_loss is
now O(1) post-normalization, approx_kl/clip_frac sit near zero, and
adv_mean/adv_std are pinned close to 0/1 by design. Overlaying all of that
on one y-axis would flatten everything except the largest quantity.

Usage:
    python -m alphatrain.analysis.plots.plot_training_log outputs/Training_data/training_log.csv
    python -m alphatrain.analysis.plots.plot_training_log outputs/Training_data/training_log.csv --out curves.png
    python -m alphatrain.analysis.plots.plot_training_log outputs/Training_data/training_log.csv --rolling 20 --no-show
    watch -n 300 python -m alphatrain.analysis.plots.plot_training_log outputs/Training_data/training_log.csv --out outputs/plots/latest.png --no-show --rolling 20
"""

from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from alphatrain.analysis.plots.plot_feasibility import plot_feasibility 


def _smooth(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean for de-noising flush-to-flush jitter. window=1 (default)
    leaves the series untouched -- smoothing is opt-in via --rolling, not
    silently applied, since it can hide the exact episode-to-episode swings
    that matter for spotting instability (e.g. an approx_kl spike)."""
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=1).mean()


def _dual_axis(ax, x, left_series, left_label, left_color,
                right_series, right_label, right_color, title):
    """Two series on shared x, separate y-scales -- for pairs that are
    conceptually linked (critic fit + entropy, KL + clip fraction) but
    numerically incomparable."""
    ax.plot(x, left_series, label=left_label, color=left_color)
    ax.set_ylabel(left_label, color=left_color)
    ax.tick_params(axis="y", labelcolor=left_color)

    ax2 = ax.twinx()
    ax2.plot(x, right_series, label=right_label, color=right_color, linestyle="--")
    ax2.set_ylabel(right_label, color=right_color)
    ax2.tick_params(axis="y", labelcolor=right_color)

    ax.set_title(title)
    ax.set_xlabel("Episode")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)


def _pool_reward_variance(parsed_reports: list, key: str) -> list:
    """Exact pooled mean/std across many flushes' {count, sum, sumsq}
    entries for one breakdown key ('by_action_rate', 'by_dt_bucket_rate',
    etc.) -- summing the three raw fields first and deriving mean/std from
    the pooled totals is exact, unlike averaging each flush's already-
    computed std would be. Returns rows sorted by descending count."""
    agg = defaultdict(lambda: {"count": 0, "sum": 0.0, "sumsq": 0.0})
    for report in parsed_reports:
        for cat, s in report.get(key, {}).items():
            a = agg[cat]
            a["count"] += s["count"]
            a["sum"] += s["sum"]
            a["sumsq"] += s["sumsq"]

    rows = []
    for cat, a in agg.items():
        if a["count"] == 0:
            continue
        mean = a["sum"] / a["count"]
        var = max(a["sumsq"] / a["count"] - mean ** 2, 0.0)
        rows.append((cat, a["count"], mean, var ** 0.5))
    rows.sort(key=lambda r: -r[1])
    return rows


def plot_reward_variance_tables(df: pd.DataFrame, n_recent: int = 20,
                                 out_path: str | None = None, show: bool = True):
    """
    Separate figure: pooled training reward-rate mean +/- std, by action
    type and by dt bucket, over the most recent n_recent flushes. A single
    flush's counts are too small for rare actions (PLATFORM_SWAP) to read
    directly, so this pools several flushes' {count, sum, sumsq} exactly
    (see RolloutBuffer.reward_variance_report() in transition_buffer.py)
    rather than eyeballing one row's JSON.

    No-ops (returns None) if reward_variance_json isn't in the CSV yet --
    i.e. it's from a run predating this logging addition.
    """
    if "reward_variance_json" not in df.columns:
        return None

    recent = df.tail(n_recent)
    parsed = [json.loads(s) for s in recent["reward_variance_json"].dropna()]
    if not parsed:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    fig.suptitle(f"Reward-rate variance breakdown -- last {len(parsed)} flushes", fontsize=12)

    for ax, key, title in zip(
        axes,
        ["by_action_rate", "by_dt_bucket_rate"],
        ["By action type", "By SMDP option duration (dt) bucket"],
    ):
        rows = _pool_reward_variance(parsed, key)
        ax.axis("off")
        ax.set_title(title, fontsize=10)
        table_data = [["category", "n", "mean (reward/s)", "std (reward/s)"]] + [
            [r[0], str(r[1]), f"{r[2]:.2f}", f"{r[3]:.2f}"] for r in rows
        ]
        table = ax.table(cellText=table_data, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)

    fig.tight_layout(rect=(0, 0, 1, 0.94))

    if out_path:
        fig.savefig(out_path, dpi=150)
        print(f"Saved to {out_path}")
    if show:
        plt.show()
    return fig

def add_stage_lines(ax, gate_log_path, label=True, xmax=None):
    gate_log_path = Path(gate_log_path)
    if not gate_log_path.exists():
        return
    g = pd.read_csv(gate_log_path)
    g = g[g["role"] == "gate"]
    for _, r in g[g["advanced_to"] > g["stage"]].iterrows():
        x = r["episode"] + 0.5
        if xmax is not None and x > xmax:
            continue
        ax.axvline(x, ls="--", lw=0.8, color="tab:red" if r["forced"] else "0.4", alpha=0.8)
        if label:
            ax.annotate(f"{r['new_t_traffic']:.1f}/{r['new_t_disturbance']:.1f}",
                        xy=(x, 1.0), xycoords=("data", "axes fraction"),
                        rotation=90, va="top", ha="right", fontsize=6, color="0.4")


def plot_training_log(csv_path: str, out_path: str | None = None,
                       rolling: int = 1, show: bool = True,
                       gate_log_path: str | None = None) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"{csv_path} has no rows yet -- nothing to plot.")
    df = df.sort_values("episode").reset_index(drop=True)
    x = df["episode"]

    fig, axes = plt.subplots(9, 2, figsize=(13, 29))
    fig.suptitle(f"Training convergence -- {Path(csv_path).name} ({len(df)} flushes)", fontsize=14)

    # 1. True cost vs. the unavoidable floor -- kept for reference/absolute
    #    scale, but NOT the metric to read a training trend off of once
    #    vehicle count varies episode to episode (more vehicles = more total
    #    cost, largely independent of policy quality). See panel 7 for the
    #    vehicle-count-invariant and fully episode-invariant versions.
    ax = axes[0, 0]
    ax.plot(x, _smooth(df["episode_societal_cost_sek"], rolling), color="tab:red", label="Societal cost")
    ax.plot(x, _smooth(df["episode_unavoidable_cost_sek"], rolling), color="tab:gray", linestyle="--", label="Unavoidable cost (floor)")
    ax.set_title("True episode cost (raw, not vehicle-count-normalized)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("SEK")
    ax.legend(fontsize=8)

    # 2. 
    ax = axes[0, 1]
    mean = _smooth(df["return_norm_mean"], rolling)
    std = _smooth(df["return_norm_std"], rolling)
    ax.plot(x, mean, color="tab:blue", label="return_norm_mean")
    ax.fill_between(x, mean - std, mean + std, color="tab:blue", alpha=0.15)
    ax.set_ylabel("Return (ValueNorm units)", color="tab:blue")
    ax.set_xlabel("Episode")
    handles, labels = ax.get_legend_handles_labels()
    if "training_reward_mean" in df.columns:
        ax2 = ax.twinx()
        r_mean = _smooth(df["training_reward_mean"], rolling)
        r_std = _smooth(df["training_reward_std"], rolling)
        ax2.plot(x, r_mean, color="tab:red", linestyle="--", label="training_reward_mean (per option)")
        ax2.fill_between(x, r_mean - r_std, r_mean + r_std, color="tab:red", alpha=0.10)
        ax2.set_ylabel("Training reward per option", color="tab:red")
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.set_title("Return (normalized) vs. training reward")
    ax.legend(handles, labels, fontsize=7)

    # 3. PPO losses. value_loss is normalized-space (O(1)) post-normalizer;
    #    policy_loss is always small by construction -- both share an axis
    #    reasonably now, which they would not have before normalization.
    ax = axes[1, 0]
    ax.plot(x, _smooth(df["policy_loss"], rolling), color="tab:orange", label="policy_loss")
    ax.plot(x, _smooth(df["value_loss"], rolling), color="tab:purple", label="value_loss (Huber, normalized)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("PPO losses")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)

    # 4. Critic fit + policy entropy, dual axis: EV is bounded [~0, 1],
    #    entropy is on a different natural scale (ln(5) ~= 1.6 max for 5
    #    actions).
    ax = axes[1, 1]
    _dual_axis(
        ax, x,
        _smooth(df["explained_variance"], rolling), "explained_variance", "tab:green",
        _smooth(df["entropy"], rolling), "entropy", "tab:brown",
        "Critic fit & policy entropy",
    )
    ax.set_ylim(-1.05, 1.05)

    # 5. Stability pair: approx_kl and clip_frac are both near-zero but on
    #    different natural scales, and both are the early-warning signals
    #    for an update that moved the policy too far.
    ax = axes[2, 0]
    _dual_axis(
        ax, x,
        _smooth(df["approx_kl"], rolling), "approx_kl", "tab:cyan",
        _smooth(df["clip_frac"], rolling), "clip_frac", "tab:pink",
        "Update stability",
    )

    # 6. Advantage normalization sanity check -- NOT smoothed, since the
    #    whole point is to see every update's actual adv_mean/adv_std, which
    #    should sit close to 0/1 given normalize_advantages=True. A drift
    #    away from that line signals a bug in compute_gae()/to_arrays(),
    #    not a training-progress trend worth smoothing over.
    ax = axes[2, 1]
    ax.plot(x, df["adv_mean"], color="tab:blue", label="adv_mean")
    ax.plot(x, df["adv_std"], color="tab:red", label="adv_std")
    ax.axhline(0, color="tab:blue", linewidth=0.5, linestyle=":")
    ax.axhline(1, color="tab:red", linewidth=0.5, linestyle=":")
    ax.set_title("Advantage normalization sanity check")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8)

    # 7. The two vehicle-count-robust cost measures, together since they're
    #    meant to be read side by side. vehicle_invariant_cost (SEK/vehicle)
    #    removes the "more vehicles = more total cost" confound but still
    #    moves with fleet composition (load, cost rate, type mix) --
    #    cost_fraction (bounded [0, 1]) removes that too, since numerator
    #    and denominator scale together with vehicle count, load, cost rate,
    #    AND type mix. cost_fraction -> 0 is the actual convergence target
    #    once vehicle count varies episode to episode; vehicle_invariant_cost
    #    is the SEK-denominated companion for when you also care about
    #    absolute scale.
    if "episode_vehicle_invariant_cost_sek" in df.columns and "episode_cost_fraction" in df.columns:
        ax = axes[3, 0]
        _dual_axis(
            ax, x,
            _smooth(df["episode_vehicle_invariant_cost_sek"], rolling), "vehicle_invariant_cost (SEK/vehicle)", "tab:orange",
            _smooth(df["episode_cost_fraction"], rolling), "cost_fraction", "tab:green",
            "Vehicle-invariant & episode-invariant cost",
        )

    # 8. Completion ratio on its own axis -- own panel rather than sharing
    #    with cost, since it's a fundamentally different question ("did the
    #    vehicles finish" vs. "how much did delay cost").
    if "episode_completion_ratio" in df.columns:
        ax = axes[3, 1]
        ax.plot(x, _smooth(df["episode_completion_ratio"], rolling), color="tab:green")
        ax.set_title("Completion ratio")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Completed / total vehicles")
        ax.set_ylim(-0.05, 1.05)

    # 9. Mask-aware entropy split -- entropy_reroute is entropy restricted to
    #    decision points where OVERTAKE/LET_PASS/PLATFORM_SWAP was offered by
    #    the mask; entropy_common covers everything else (mostly STOP/PROCEED-
    #    only decisions). Plotted on a shared axis, not dual -- both are
    #    bounded by the same ln(|valid actions|) ceiling and are meant to be
    #    compared directly. entropy_reroute collapsing toward 0 while
    #    entropy_common stays healthy is the exploration-starvation pattern
    #    entropy_coef_reroute exists to prevent.
    if "entropy_common" in df.columns and "entropy_reroute" in df.columns:
        ax = axes[4, 0]
        ax.plot(x, _smooth(df["entropy_common"], rolling), color="tab:brown", label="entropy_common")
        ax.plot(x, _smooth(df["entropy_reroute"], rolling), color="tab:olive", label="entropy_reroute")
        ax.set_title("Entropy: reroute-available vs. common decisions")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Entropy (nats)")
        ax.legend(fontsize=8)

    # 10. Disturbance counts per episode -- a feel for how hard each flush's
    #     episode was, read alongside panel 7's cost_fraction and panel 9's
    #     entropy split (e.g. does entropy_reroute actually rise once
    #     infra-block disturbances start showing up more often).
    if "episode_n_vehicle_stop_disturbances" in df.columns and "episode_n_infra_block_disturbances" in df.columns:
        ax = axes[4, 1]
        ax.plot(x, _smooth(df["episode_n_vehicle_stop_disturbances"], rolling), color="tab:blue", label="vehicle-stop")
        ax.plot(x, _smooth(df["episode_n_infra_block_disturbances"], rolling), color="tab:red", label="infra-block")
        ax.set_title("Disturbance count per episode")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    if "value_norm_mean" in df.columns:
        _dual_axis(axes[5, 0], x,
                   _smooth(df["value_norm_mean"], rolling), "value_norm_mean", "tab:blue",
                   _smooth(df["value_norm_std"], rolling), "value_norm_std", "tab:red",
                   "ValueNorm running stats")
    if "own_cost_mean" in df.columns:
        ax = axes[5, 1]
        ax.plot(x, _smooth(df["own_cost_mean"], rolling), color="tab:blue", label="own")
        ax.plot(x, _smooth(df["partner_cost_mean"], rolling), color="tab:orange", label="partner")
        ax.plot(x, _smooth(df["rest_per_vehicle_mean"], rolling), color="tab:green", label="rest / vehicle")
        ax.set_title("Reward components per option (SEK, before weights)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("SEK")
        ax.legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.97))

    # Second figure, created (not shown) before the main figure's plt.show()
    # call below, so a single --out/window covers both rather than
    # triggering two separate blocking windows.
    variance_out = (str(Path(out_path).with_stem(Path(out_path).stem + "_variance"))
                     if out_path else None)
    plot_reward_variance_tables(df, out_path=variance_out, show=False)

    
    feasibility_fig = plot_feasibility(df, rolling=rolling, show=False, axes=axes[6:8, :])


    # Unique vehicle-pair/block conflicts observed during each episode.
    if "episode_n_unique_conflicts" in df.columns:
        ax = axes[8, 0]
        ax.plot(
            x,
            _smooth(df["episode_n_unique_conflicts"], rolling),
            color="tab:red",
            label="Unique conflicts",
        )
        ax.set_title("Unique conflicts per episode")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Unique conflict count")
        ax.legend(fontsize=8)

    # Keep the unused slot hidden.
    axes[8, 1].axis("off")

    # --- stage lines: after all panels exist, before saving ---
    if gate_log_path is None:
        gate_log_path = Path(csv_path).parent / "Baseline_comparison" / "gate_log.csv"
    first = True
    for ax in axes.flat:
        if not ax.axison:                       # skip the hidden slots
            continue
        add_stage_lines(ax, gate_log_path, label=first, xmax=df["episode"].max())
        first = False

    if out_path:
        fig.savefig(out_path, dpi=150)
        print(f"Saved to {out_path}")
    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot train.py's training_log.csv")
    parser.add_argument("csv_path", type=str, help="Path to training_log.csv")
    parser.add_argument("--out", type=str, default=None,
                         help="Optional path to save the figure, e.g. training_curves.png")
    parser.add_argument("--rolling", type=int, default=1,
                         help="Rolling-mean window in flushes, for de-noising. Default 1 = no smoothing.")
    parser.add_argument("--no-show", action="store_true",
                         help="Don't open an interactive window (useful when running headless/over SSH).")
    args = parser.parse_args()

    plot_training_log(args.csv_path, out_path=args.out, rolling=args.rolling, show=not args.no_show)