"""
plot_training.py
================
Learning-curve plots from the per-run training logs.

Reads  <base-dir>/Training_data_<seed>/metrics.csv  for each training seed
(default seeds 0-4), keeps only the per-episode "Total" rows, and writes two plots:

    training_controllable_cost.<ext>   controllable societal cost (SEK) vs episode
    training_completion_rate.<ext>     completion rate vs episode

Each plot shows the mean over seeds (line) and the spread over seeds (shaded band).

    python -m alphatrain.analysis.plots.plot_training                          # seeds 0 1 2 3 4, no smoothing
    python -m alphatrain.analysis.plots.plot_training --window 50              # 50-episode moving average
    python -m alphatrain.analysis.plots.plot_training --window 50 --spread minmax --show-runs
    python -m alphatrain.analysis.plots.plot_training --seeds 0 1 2 --base-dir path/to/project --out-dir path/to/plots
    python -m alphatrain.analysis.plots.plot_training --cost-metric per-vehicle      # cost per vehicle instead of episode total

Notes
-----
* metrics.csv has no "controllable cost" column. Controllable cost is taken as
  Societal Cost - Unavoidable Cost (the policy-attributable "excess" cost, SEK). This is
  the final-timetable cost, so it is close to but not identical to the controllable_cost
  that experiment_a_run.py logs from the step-level accumulators.
* Smoothing is a trailing moving average applied to each run first; the mean / spread over
  seeds is then computed from the smoothed runs. The first episodes use however many
  episodes are available (min_periods=1), so there are no gaps at the start.
  --window 1 reports the raw per-episode numbers.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FuncFormatter
import numpy as np
import pandas as pd

COST_METRICS = {
    "excess": ("Controllable societal cost (SEK)", "controllable_cost_sek"),
    "per-vehicle": ("Controllable societal cost per vehicle (SEK)", "controllable_cost_per_vehicle_sek"),
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_run(path: Path, mode: str) -> pd.DataFrame:
    """Per-episode Total rows of one metrics.csv -> DataFrame indexed by episode number."""
    cols = ["Episode", "Type", "Societal Cost (SEK)", "Unavoidable Cost (SEK)",
            "Completed", "Vehicles", "Vehicle-Invariant Cost (SEK)"]
    df = pd.read_csv(path, usecols=cols)
    df = df[df["Type"] == "Total"].copy()

    label = df["Episode"].astype(str)
    if mode != "all":
        df = df[label.str.contains(mode, case=False)]
        label = df["Episode"].astype(str)
    df["episode"] = label.str.extract(r"(\d+)\s*$", expand=False).astype(int)

    out = pd.DataFrame({
        "controllable_cost_sek": df["Societal Cost (SEK)"] - df["Unavoidable Cost (SEK)"],
        "controllable_cost_per_vehicle_sek": df["Vehicle-Invariant Cost (SEK)"],
        "completion_rate": df["Completed"],
        "episode": df["episode"],
    })
    out = out.drop_duplicates("episode", keep="last").set_index("episode").sort_index()
    return out


def collect(base_dir: Path, seeds: list[int], mode: str) -> dict[int, pd.DataFrame]:
    runs = {}
    for s in seeds:
        p = base_dir / f"Training_data_{s}" / "metrics.csv"
        if not p.exists():
            print(f"[warn] seed {s}: {p} not found, skipping")
            continue
        run = load_run(p, mode)
        if run.empty:
            print(f"[warn] seed {s}: no '{mode}' Total rows in {p}, skipping")
            continue
        runs[s] = run
        print(f"[load] seed {s}: {len(run)} episodes ({run.index.min()}-{run.index.max()})")
    if not runs:
        raise SystemExit("No usable metrics.csv files found.")
    lengths = {len(r) for r in runs.values()}
    if len(lengths) > 1:
        print("[warn] runs have different lengths; the right end of the plot averages over fewer seeds")
    return runs


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate(runs: dict[int, pd.DataFrame], column: str, window: int, spread: str):
    """Smooth each run, then take mean and spread over seeds at every episode."""
    wide = pd.DataFrame({s: r[column] for s, r in runs.items()}).sort_index()
    smooth = wide.rolling(window=window, min_periods=1).mean() if window > 1 else wide
    mean = smooth.mean(axis=1)
    n = smooth.notna().sum(axis=1)
    if spread == "std":
        half = smooth.std(axis=1, ddof=1).fillna(0.0)
        lo, hi = mean - half, mean + half
    elif spread == "sem":
        half = (smooth.std(axis=1, ddof=1) / np.sqrt(n)).fillna(0.0)
        lo, hi = mean - half, mean + half
    else:  # minmax
        lo, hi = smooth.min(axis=1), smooth.max(axis=1)
    return smooth, mean, lo, hi


# Fixed margins (fractions of the figure) instead of tight_layout(): tight_layout fits each
# figure to its own tick labels, so the plot area ends up a different width in each figure.
# Identical figsize + identical margins = identical, aligned plot boxes in LaTeX/Overleaf.
# Increase `left` if a y-label ever gets clipped (e.g. cost values above 10 million).
MARGINS = dict(left=0.17, right=0.97, bottom=0.13, top=0.91)

SPREAD_LABEL = {
    "std": "mean ± 1 std over seeds",
    "sem": "mean ± 1 s.e.m. over seeds",
    "minmax": "min–max over seeds",
}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def make_plot(runs, column, ylabel, title, window, spread, show_runs,
              clip_unit: bool, thousands: bool, figsize=(8.0, 4.8)):
    smooth, mean, lo, hi = aggregate(runs, column, window, spread)
    x = mean.index.values

    fig, ax = plt.subplots(figsize=figsize)
    if show_runs:
        for s in smooth.columns:
            ax.plot(smooth.index, smooth[s], lw=0.8, alpha=0.35, color="tab:gray",
                    label="individual runs" if s == smooth.columns[0] else None)

    if clip_unit:                       # completion rate cannot leave [0, 1]
        lo, hi = lo.clip(0, 1), hi.clip(0, 1)
    ax.fill_between(x, lo.values, hi.values, alpha=0.25, color="tab:blue", linewidth=0,
                    label=SPREAD_LABEL[spread])
    ax.plot(x, mean.values, color="tab:blue", lw=1.8,
            label=f"mean over {smooth.shape[1]} seeds")

    # y-axis always includes zero
    ymin = min(0.0, float(np.nanmin(lo.values)))
    ymax = float(np.nanmax(np.r_[hi.values, mean.values]))
    if clip_unit:
        ax.set_ylim(0.0, max(1.0, ymax) * 1.03)
    else:
        pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
        ax.set_ylim(ymin - (pad if ymin < 0 else 0.0), ymax + pad)
    ax.axhline(0, color="black", lw=0.8)

    ax.set_xlim(x.min(), x.max())
    ax.set_xlabel("Episodes")
    ax.set_ylabel(ylabel)
    if thousands:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(True, which="major", axis="both", color="0.8", lw=0.7)
    ax.grid(True, which="minor", axis="x", color="0.92", lw=0.5)
    ax.set_axisbelow(True)

    ax.set_title(title)
    ax.legend(loc="best", frameon=True)
    fig.subplots_adjust(**MARGINS)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot training curves (controllable cost, completion rate) over seeds.")
    ap.add_argument("--base-dir", type=Path, default=Path("."),
                    help="Folder containing Training_data_<seed>/ directories (default: current dir).")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Where to save the plots (default: <base-dir>/Training_plots).")
    ap.add_argument("--window", type=int, default=1,
                    help="Moving-average window in episodes; 1 = raw values (default).")
    ap.add_argument("--spread", choices=["std", "minmax", "sem"], default="std",
                    help="Shaded band: ±1 std (default), min-max, or ±1 standard error over seeds.")
    ap.add_argument("--mode", choices=["training", "evaluation", "all"], default="training",
                    help="Which episode labels to use (default: training).")
    ap.add_argument("--cost-metric", choices=list(COST_METRICS), default="excess",
                    help="excess = Societal - Unavoidable cost per episode (default); "
                         "per-vehicle = Vehicle-Invariant Cost column.")
    ap.add_argument("--show-runs", action="store_true", help="Also draw each individual seed faintly.")
    ap.add_argument("--formats", nargs="+", default=["png"])
    ap.add_argument("--figsize", type=float, nargs=2, default=[8.0, 4.8], metavar=("W", "H"),
                    help="Figure size in inches, same for both plots (default: 8 4.8).")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--show", action="store_true", help="Open the plots in a window.")
    args = ap.parse_args()

    if args.window < 1:
        raise SystemExit("--window must be >= 1")
    if not args.show:
        matplotlib.use("Agg")

    out_dir = args.out_dir or (args.base_dir / "Training_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = collect(args.base_dir, args.seeds, args.mode)
    ylabel, col = COST_METRICS[args.cost_metric]

    _, cost_mean, _, _ = aggregate(runs, col, 1, args.spread)
    _, completion_mean, _, _ = aggregate(
        runs, "completion_rate", 1, args.spread
    )

    print("\n========== TRAINING PROGRESS ==========")

    for count, episode in enumerate(cost_mean.index, start=1):
        if count % 50 == 0:
            cost = cost_mean.loc[episode]
            completion = completion_mean.loc[episode]

            print(
                f"Episode {episode}: "
                f"Cost = {cost:,.2f} SEK | "
                f"Completion rate = {completion:.2%}"
            )

    print("=======================================\n")

    # --------------------------------------------------
    # Average cost in 100-episode intervals
    # --------------------------------------------------

    # Calculate mean cost across the 5 runs at each episode
    _, cost_mean_raw, _, _ = aggregate(
        runs, col, 1, args.spread
    )

    # Calculate average cost for every 100 episodes
    interval_size = 100

    interval_costs = cost_mean_raw.groupby(
        (np.arange(len(cost_mean_raw)) // interval_size)
    ).mean()

    print("\n========== AVERAGE COST PER 100 EPISODES ==========")

    for i, avg_cost in enumerate(interval_costs):
        start = cost_mean_raw.index[i * interval_size]
        end_idx = min((i + 1) * interval_size, len(cost_mean_raw)) - 1
        end = cost_mean_raw.index[end_idx]

        print(f"Episodes {start}-{end}: Average cost = {avg_cost:,.2f} SEK")

    print("===================================================\n")

    jobs = [
        ("training_controllable_cost", col, ylabel, "Global controllable societal cost",
         False, True),
        ("training_completion_rate", "completion_rate", "Completion rate", "Train completion rate",
         True, False),
    ]
    for name, column, yl, title, clip_unit, thousands in jobs:
        fig = make_plot(runs, column, yl, title, args.window, args.spread, args.show_runs,
                        clip_unit, thousands, figsize=tuple(args.figsize))
        for ext in args.formats:
            path = out_dir / f"{name}.{ext}"
            fig.savefig(path, dpi=args.dpi)
            print(f"[save] {path}")
        if not args.show:
            plt.close(fig)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()