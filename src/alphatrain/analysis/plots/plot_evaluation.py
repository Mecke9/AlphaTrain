"""
plot_evaluation.py

Plots the output of evaluate.py for one leaf folder, i.e. the folder that
directly holds all three policy files:

    Evaluation_data/<disturbance>/<train preset>/
        safety.csv       pure safety logic
        rl.csv           RL (MAPPO)
        rule_based.csv   rule-based dispatcher

Every metric gets one panel with the three policies overlaid, so the legend
tells you which controller produced which curve. The figure is written to
<leaf folder>/comparison.png, next to the csv files. Exits with an error if
any of the three files is missing or empty.

The policies share seeds within a leaf (episode k is the same scenario for
all of them), so the per-episode panels are like-for-like comparisons.

Usage:
    python -m alphatrain.analysis.plots.plot_evaluation outputs/Evaluation_data/all_mixed/trains_mid
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

POLICIES = {
    # file stem: (legend label, colour)
    "safety":     ("Pure safety logic (greedy)", "tab:gray"),
    "rl":         ("RL (MAPPO)",                 "tab:blue"),
    "rule_based": ("Rule-based (rule_cost)",     "tab:orange"),
}


def load_leaf(leaf: Path) -> dict[str, pd.DataFrame]:
    data = {}
    for stem in POLICIES:
        p = leaf / f"{stem}.csv"
        if p.exists():
            df = pd.read_csv(p)
            if not df.empty:
                data[stem] = df.sort_values("episode").reset_index(drop=True)
    return data


def _ci95(values: np.ndarray) -> float:
    n = len(values)
    return 1.96 * values.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0


def _has(data: dict, col: str) -> bool:
    return any(col in df.columns for df in data.values())


def _line_panel(ax, data, col, title, ylabel, ylim=None, floor_col=None):
    """One metric per episode, one line per policy."""
    for stem, df in data.items():
        if col not in df.columns:
            continue
        label, color = POLICIES[stem]
        ax.plot(df["episode"], df[col], color=color, label=label, linewidth=1.2)
    if floor_col is not None:
        for df in data.values():
            if floor_col in df.columns:
                ax.plot(df["episode"], df[floor_col], color="black",
                        linestyle="--", linewidth=1, label="Unavoidable cost (floor)")
                break
    ax.set_title(title)
    ax.set_xlabel("Episode (same seed across policies)")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8)


def _box_panel(ax, data, col, title, ylabel, ylim=None):
    """Distribution over episodes, one box per policy."""
    stems = [s for s, df in data.items() if col in df.columns]
    if not stems:
        ax.axis("off")
        return
    ax.boxplot([data[s][col].dropna().values for s in stems],
               tick_labels=[POLICIES[s][0].split(" (")[0] for s in stems], patch_artist=True,
               boxprops=dict(alpha=0.6), medianprops=dict(color="black"))
    for patch, s in zip(ax.patches, stems):
        patch.set_facecolor(POLICIES[s][1])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(axis="x", labelsize=8)


def _table_panel(ax, data):
    """Summary table: mean +/- std over episodes per policy."""
    ax.axis("off")
    ax.set_title("Summary (mean ± std over episodes)", fontsize=10)
    cols = [("total_cost", "cost (SEK)", "{:,.0f}"),
            ("cost_fraction", "cost frac.", "{:.3f}"),
            ("vehicle_invariant_cost", "SEK/veh", "{:,.0f}"),
            ("total_delay", "delay (s)", "{:,.0f}"),
            ("completion_ratio", "completion", "{:.3f}")]
    cols = [c for c in cols if _has(data, c[0])]
    rows = [["policy", "n"] + [c[1] for c in cols]]
    for s, df in data.items():
        row = [POLICIES[s][0].split(" (")[0], str(len(df))]
        for c, _, fmt in cols:
            row.append(f"{fmt.format(df[c].mean())} ± {fmt.format(df[c].std(ddof=1) if len(df) > 1 else 0.0)}"
                       if c in df.columns else "-")
        rows.append(row)
    table = ax.table(cellText=rows, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.auto_set_column_width(list(range(len(rows[0]))))
    table.scale(1, 1.8)


def plot_leaf(leaf: Path) -> Path:
    data = load_leaf(leaf)
    if not data:
        raise SystemExit(f"{leaf} has no non-empty policy csv files.")
    missing = [f"{s}.csv" for s in POLICIES if s not in data]
    if missing:
        print(f"[plot] note: {', '.join(missing)} missing, plotting available policies only")

    n_ep = {s: len(df) for s, df in data.items()}
    fig, axes = plt.subplots(4, 2, figsize=(13, 17))
    scenario = "/".join(leaf.parts[-2:]) if len(leaf.parts) >= 2 else leaf.name
    fig.suptitle(f"Policy comparison -- {scenario}  (episodes: "
                 + ", ".join(f"{POLICIES[s][0].split(' (')[0]}={n}" for s, n in n_ep.items()) + ")",
                 fontsize=13)

    _line_panel(axes[0, 0], data, "total_cost", "Episode cost (raw)", "SEK", floor_col="unavoidable_cost")
    _line_panel(axes[0, 1], data, "cost_fraction", "Cost fraction (episode-invariant)", "cost_fraction")
    _line_panel(axes[1, 0], data, "vehicle_invariant_cost", "Vehicle-invariant cost", "SEK / vehicle")
    _line_panel(axes[1, 1], data, "completion_ratio", "Completion ratio", "Completed / total vehicles",
                ylim=(-0.05, 1.05))
    _line_panel(axes[2, 0], data, "total_delay", "Total delay", "Total delay (s)")
    _box_panel(axes[2, 1], data, "cost_fraction", "Cost fraction distribution", "cost_fraction")
    _box_panel(axes[3, 0], data, "completion_ratio", "Completion ratio distribution",
               "Completed / total vehicles", ylim=(-0.05, 1.05))
    _table_panel(axes[3, 1], data)

    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out_path = leaf / "comparison.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved to {out_path}")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot evaluate.py results for one leaf folder.")
    parser.add_argument("folder", type=Path, help="Leaf folder holding safety.csv, rl.csv and rule_based.csv.")
    plot_leaf(parser.parse_args().folder)