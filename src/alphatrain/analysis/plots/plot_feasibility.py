"""
plot_feasibility.py -- is the completion drop infeasibility or policy?

Companion to plot_training_log.py: reads the same training_log.csv and draws
one extra 2x2 figure from the columns added by feasibility.py
(FEASIBILITY_FIELDS) plus t_traffic. Rows written before those columns
existed are NaN and are skipped; if none are present the function prints a
note and returns None.

Panels
  (0,0) Where the episode's vehicles end up (stacked, sums to 1):
        completed / missed although feasible (policy side) /
        missed and infeasible (environment side).

  (1,0) Slack in seconds: mean / p10 / min over the episode's vehicles.
        Below zero = cannot finish even with perfect dispatching.
  (1,1) Share of vehicles that never entered the network, and share whose
        unavoidable delay already exceeds DELAY_NORM_S.

Caveat: feasible_ceiling counts only forced holds and dwell excess as
unavoidable (see metrics.compute_unavoidable), not infrastructure blocks or
knock-on blocking. It is an upper bound, so (ceiling - completion) is an
upper bound on what a better policy could recover.
"""

from __future__ import annotations
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Reference palette slots (light mode): blue, orange, aqua; muted gray = "not attributable".
_BLUE, _ORANGE, _AQUA = "#2a78d6", "#eb6834", "#1baf7a"
_GRAY = "#898781"
_SURFACE, _INK, _INK2, _GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"

_REQUIRED = ("feasible_ceiling", "episode_completion_ratio", "episode")


def _smooth(s: pd.Series, window: int) -> pd.Series:
    return s if window <= 1 else s.rolling(window=window, min_periods=1).mean()


def _style(ax, title: str, xlabel: str | None = None, ylabel: str | None = None) -> None:
    ax.set_facecolor(_SURFACE)
    ax.set_title(title, fontsize=10, color=_INK, loc="left")
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_INK2, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=_INK2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=_INK2)


def plot_feasibility(
    df: pd.DataFrame,
    out_path: str | None = None,
    rolling: int = 1,
    show: bool = True,
    axes=None,
):
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing or df["feasible_ceiling"].notna().sum() == 0:
        print(
            "plot_feasibility: feasibility columns not in this CSV "
            f"(missing: {missing or ['feasible_ceiling values']}) -- skipped."
        )
        return None

    d = df.sort_values("episode").reset_index(drop=True)
    d = d.dropna(subset=["feasible_ceiling"]).reset_index(drop=True)
    x = d["episode"]

    # Reuse supplied axes when embedding in the training figure.
    # Otherwise, create a standalone feasibility figure.
    owns_fig = axes is None
    if owns_fig:
        fig, axes = plt.subplots( 2, 2, figsize=(13, 8), facecolor=_SURFACE)
    else:
        fig = axes.flat[0].figure

    fig.suptitle(
        f"Feasibility vs. policy -- {len(d)} flushes",
        fontsize=13,
        color=_INK,
        x=0.02,
        ha="left",
    )

    # (0,0) stacked outcome shares
    ax = axes[0, 0]
    done = _smooth(d["episode_completion_ratio"], rolling)
    miss_f = _smooth(d["uncompleted_feasible_frac"], rolling)
    miss_i = _smooth(d["uncompleted_infeasible_frac"], rolling)
    ax.stackplot(x, done, miss_f, miss_i, colors=[_BLUE, _ORANGE, _GRAY],
                 edgecolor=_SURFACE, linewidth=1.5,
                 labels=["completed", "missed, feasible (policy side)", "missed, infeasible (environment side)"])
    ax.set_ylim(0, 1)
    # Below the axes: inside, it would sit on the filled areas and be unreadable.
    ax.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.9,
          facecolor=_SURFACE, edgecolor=_GRID, labelcolor=_INK2)
    _style(ax, "Where the episode's vehicles end up", "Episode", "Share of vehicles")

    axes[0, 1].axis("off")

    # (1,0) slack in seconds
    ax = axes[1, 0]
    for col, label, color in (("slack_mean_s", "mean", _BLUE),
                              ("slack_p10_s", "p10", _ORANGE),
                              ("slack_min_s", "min", _AQUA)):
        if col in d.columns:
            ax.plot(x, _smooth(d[col], rolling), lw=1.8, color=color, label=label)
    ax.axhline(0, color=_INK2, lw=0.8)
    ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=_INK2)
    _style(ax, "Per-vehicle slack (negative = cannot finish)", "Episode", "Seconds")

    # (1,1) never departed / unavoidable over norm
    ax = axes[1, 1]
    for col, label, color in (("never_departed_frac", "never entered the network", _BLUE),
                              ("frac_unavoidable_over_norm", "unavoidable delay > DELAY_NORM_S", _ORANGE)):
        if col in d.columns:
            ax.plot(x, _smooth(d[col], rolling), lw=1.8, color=color, label=label)
    ax.set_ylim(0, None)
    ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=_INK2)
    _style(ax, "Entry failures and long unavoidable delays", "Episode", "Share of vehicles")

    if owns_fig:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
            print(f"Saved to {out_path}")
        if show:
            plt.show()

    return fig