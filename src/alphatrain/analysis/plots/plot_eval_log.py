"""
plot_eval_log.py -- evolution of the fixed-seed regression checks.

Reads eval_log.csv (written by train.run_regression_check): one row per
(train_episode, t, eval_seed). Rows whose `policy` column equals "rule"
(optional column) are treated as the rule-based baseline and drawn as dotted
horizontal lines; everything else is the learned policy.

If the rows carry `feasible_ceiling` (see feasibility_report), it is drawn as
a dashed line in the completion panel and the gap panel shows
ceiling - completion.

Usage:
    python -m alphatrain.analysis.plots.plot_eval_log outputs/Training_data/eval_log.csv --out outputs/plots/eval_evolution.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

BASELINE_NAME = "rule"

PANELS = [
    ("completion_ratio", "Completion ratio", (0.0, 1.02)),
    ("cost_fraction", "Cost fraction (policy-attributable share)", (0.0, 1.0)),
    ("vehicle_invariant_cost", "Avoidable cost per vehicle [SEK]", None),
    ("completion_gap", "Completion gap = feasible ceiling - actual", None),
]


def agg(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby("train_episode")[col].agg(["mean", "std"]).reset_index()
    g["std"] = g["std"].fillna(0.0)
    return g.sort_values("train_episode")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="eval_evolution.png")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "policy" not in df.columns:
        df["policy"] = "learned"
    df["policy"] = df["policy"].fillna("learned")

    has_ceiling = "feasible_ceiling" in df.columns
    if has_ceiling and "completion_ratio" in df.columns:
        # Not clipped on purpose: a negative gap means the ceiling is wrong.
        df["completion_gap"] = df["feasible_ceiling"] - df["completion_ratio"]

    base = df[df["policy"] == BASELINE_NAME]
    learned = df[df["policy"] != BASELINE_NAME]

    ts = sorted(learned["t"].unique())
    cmap = plt.cm.viridis
    color = {t: cmap(i / max(len(ts) - 1, 1)) for i, t in enumerate(ts)}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, (col, title, ylim) in zip(axes.flat, PANELS):
        if col not in df.columns:
            ax.set_visible(False)
            continue
        for t in ts:
            sub = learned[learned["t"] == t]
            g = agg(sub, col)
            ax.plot(g["train_episode"], g["mean"], color=color[t], marker="o", ms=3, lw=1.4)
            ax.fill_between(g["train_episode"], g["mean"] - g["std"], g["mean"] + g["std"],
                            color=color[t], alpha=0.15, lw=0)
            if col == "completion_ratio" and has_ceiling:
                gc = agg(sub, "feasible_ceiling")
                ax.plot(gc["train_episode"], gc["mean"], color=color[t], ls="--", lw=1.0)
        for t in sorted(base["t"].unique()):
            m = base.loc[base["t"] == t, col].mean()
            ax.axhline(m, color=color.get(t, "gray"), ls=":", lw=1.3)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        if ylim:
            ax.set_ylim(*ylim)
        if col == "completion_gap":
            ax.axhline(0.0, color="k", lw=0.6)
    for ax in axes[-1]:
        ax.set_xlabel("training episode")

    handles = [Line2D([0], [0], color=color[t], lw=2, label=f"t={t:g}") for t in ts]
    if has_ceiling:
        handles.append(Line2D([0], [0], color="gray", ls="--", label="feasible ceiling"))
    if len(base):
        handles.append(Line2D([0], [0], color="gray", ls=":", label="rule baseline"))
    fig.legend(handles=handles, loc="upper right", ncol=min(len(handles), 6), fontsize=8)
    fig.suptitle("Fixed-seed regression checks (mean +/- std over eval seeds)", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")

    # Quick numeric summary: first vs last checkpoint per t.
    if "completion_ratio" in learned.columns:
        print("\ncompletion_ratio, first -> last checkpoint:")
        for t in ts:
            g = agg(learned[learned["t"] == t], "completion_ratio")
            b = (f"  baseline={base.loc[base['t'] == t, 'completion_ratio'].mean():.3f}"
                 if len(base) and (base["t"] == t).any() else "")
            print(f"  t={t:g}: {g['mean'].iloc[0]:.3f} -> {g['mean'].iloc[-1]:.3f}"
                  f" (min {g['mean'].min():.3f}){b}")


if __name__ == "__main__":
    main()