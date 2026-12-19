"""
experiment_A_action.py
======================
Action-preference analysis for Experiment A: how does the MAPPO policy's choice of dispatching
actions differ from the rule-based dispatcher's, and does that difference relate to cost?
Reads episodes.csv written by experiment_a_run.py (the n_chosen_<ACTION> / n_offered_<ACTION>
columns); never touches SUMO or the checkpoint.

    python -m alphatrain.analysis.experiment_A_action
    python -m alphatrain.analysis.experiment_A_action --run-dir outputs/Experiment_A_stochastic
    python -m alphatrain.analysis.experiment_A_action --run-dir outputs/Experiment_A_stochastic --out-dir outputs/Experiment_A_stochastic/analysis_actions

Definitions (all paired by seed; RL vs rule-based on the identical scenario)
-------------------------------------------------------------------------
Counts are per option decision (one call of decide()), not per simulation step.

Action share        100 * n_chosen_X / sum_a(n_chosen_a), per episode.   "What does the controller do?"
Conditional rate    100 * n_chosen_X / n_offered_X, per episode.          "How often does it take X when X
                    was legal?"  Controls for how often the situation allowed the action. Reported for
                    all five actions (STOP and PROCEED included).
Differences are RL - BL in percentage points, computed per paired seed first; all statistics are taken
over those per-seed values. Episodes where either side has no decisions (share) or no offers (rate) are
undefined and excluded from that cell; a cell with no valid episodes is shown as n/a (never as zero).

Statistic per (condition, action): the mean paired difference with the interval returned by robust_stats()
in experiment_a_analyze.py (unchanged). Only the mean and its interval are reported.

Link to outcome: per seed, Spearman rank correlation between the RL-BL difference in an action's share and
the relative controllable-cost difference (100*(RL-BL)/BL, negative = RL cheaper), per condition and pooled.
Caveats: shares sum to 100, so the five share differences are not independent of each other; the pooled
correlation mixes conditions; correlation is not causation.

Outputs (out-dir), tables as .csv and .tex (tabular only, booktabs); cells are 'mean [lo, hi]' in pp:
    table_action_share              9 conditions x 5 actions, mean share difference (RL - BL)
    heatmap_action_share.png        same values as a diverging heatmap
    table_action_conditional_rate   9 x 5, mean conditional-rate difference (RL - BL)
    heatmap_action_conditional_rate.png   same values as a diverging heatmap
    table_action_cost_correlation   Spearman rho (action share difference vs cost difference)
    fig_action_mix.png              stacked mean action shares, RL vs rule-based, 3x3 condition grid
    fig_action_cost_corr.png        heatmap of the Spearman rho
"""
from __future__ import annotations

from alphatrain.paths import OUTPUT_DIR

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# Same statistics as the main analysis, so numbers are computed identically.
from alphatrain.analysis.experiment_a_analyze import KEYS, rel_diff, robust_stats, spearman, _write_tex, _m

ACTION_ORDER = ["STOP", "PROCEED", "OVERTAKE", "LET_PASS", "PLATFORM_SWAP"]   # Action enum, actions.py
ACTION_COLORS = {"STOP": "#d62728", "PROCEED": "#2ca02c", "OVERTAKE": "#1f77b4",
                 "LET_PASS": "#ff7f0e", "PLATFORM_SWAP": "#9467bd"}
POOLED = -1


# ---------------------------------------------------------------------------
# Per-seed frame
# ---------------------------------------------------------------------------
def detect_actions(df: pd.DataFrame) -> list:
    found = {m.group(1) for c in df.columns if (m := re.fullmatch(r"n_chosen_(\w+)", c))}
    actions = [a for a in ACTION_ORDER if a in found] + sorted(found - set(ACTION_ORDER))
    missing = [a for a in actions if f"n_offered_{a}" not in df.columns]
    if not actions or missing:
        raise SystemExit("episodes.csv has no n_chosen_*/n_offered_* columns (or they are incomplete). "
                         "Re-run experiment_a_run.py with the CountingPolicy logging into a fresh --out-dir.")
    return actions


def build_seed_frame(paired: pd.DataFrame, actions: list) -> pd.DataFrame:
    """One row per paired seed: per-policy action share / conditional rate (%) and the cost difference (%)."""
    out = paired[KEYS].copy()
    for tag in ("rl", "bl"):
        chosen = np.column_stack([paired[f"n_chosen_{a}_{tag}"].to_numpy(float) for a in actions])
        total = chosen.sum(axis=1)
        out[f"total_{tag}"] = total
        for i, a in enumerate(actions):
            out[f"share_{a}_{tag}"] = np.where(total > 0, 100 * chosen[:, i] / np.where(total > 0, total, 1), np.nan)
            off = paired[f"n_offered_{a}_{tag}"].to_numpy(float)
            out[f"rate_{a}_{tag}"] = np.where(off > 0, 100 * chosen[:, i] / np.where(off > 0, off, 1), np.nan)
    out["d_cost"] = 100 * rel_diff(paired.controllable_cost_rl, paired.controllable_cost_bl)
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def build_difference_table(sf: pd.DataFrame, actions: list, prefix: str) -> pd.DataFrame:
    """Long result frame: one row per (condition, action) with the paired mean difference (RL - BL, pp)
    and its interval from robust_stats() (unchanged). Single source for the table and the heatmap.
    Undefined episodes stay NaN inside robust_stats (never zero-filled)."""
    rows = []
    for cid, g in sf.groupby("condition_id", sort=True):
        for a in actions:
            diff = g[f"{prefix}_{a}_rl"].to_numpy(float) - g[f"{prefix}_{a}_bl"].to_numpy(float)
            st = robust_stats(diff)
            rows.append({
                "condition_id": cid, "traffic_t": g.traffic_t.iloc[0], "disturbance_t": g.disturbance_t.iloc[0],
                "action": a,
                "diff_pp_mean": st["mean"], "diff_pp_mean_ci_lo": st["mean_lo"], "diff_pp_mean_ci_hi": st["mean_hi"],
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Wide 9 x 5 layout shared by the numerical tables and the heatmaps
# ---------------------------------------------------------------------------
def _pp(v: float) -> str:
    """Signed, one decimal; -0.0 is shown as +0.0."""
    if not np.isfinite(v):
        return "n/a"
    r = round(float(v), 1) + 0.0
    return f"{(0.0 if r == 0 else r):+.1f}"


def format_cell(mean: float, lo: float, hi: float) -> str:
    """'+4.2 [+1.1, +7.3]' in percentage points; 'n/a' where the mean is undefined (not zero)."""
    if not np.isfinite(mean):
        return "n/a"
    return f"{_pp(mean)} [{_pp(lo)}, {_pp(hi)}]"


def to_wide(res: pd.DataFrame, actions: list) -> dict:
    conds = res.drop_duplicates("condition_id").sort_values("condition_id")
    wide = {"traffic": [f"{t:g}" for t in conds.traffic_t],
            "disturbance": [f"{d:g}" for d in conds.disturbance_t],
            "condition_id": conds.condition_id.tolist()}
    for key, col in (("mean", "diff_pp_mean"), ("lo", "diff_pp_mean_ci_lo"), ("hi", "diff_pp_mean_ci_hi")):
        wide[key] = (res.pivot(index="condition_id", columns="action", values=col)
                     .loc[conds.condition_id, actions].to_numpy(float))
    return wide


def build_correlation_table(sf: pd.DataFrame, actions: list) -> pd.DataFrame:
    rows = []
    scopes = [(POOLED, sf)] + [(cid, g) for cid, g in sf.groupby("condition_id", sort=True)]
    for cid, g in scopes:
        for a in actions:
            d_share = g[f"share_{a}_rl"] - g[f"share_{a}_bl"]
            rho, n = spearman(d_share, g.d_cost)
            rows.append({"condition_id": cid,
                         "traffic_t": np.nan if cid == POOLED else g.traffic_t.iloc[0],
                         "disturbance_t": np.nan if cid == POOLED else g.disturbance_t.iloc[0],
                         "action": a, "spearman_rho": rho, "n": n})
    return pd.DataFrame(rows)


def _tex_action(a: str) -> str:
    return a.replace("_", "\\_")


def _tex_level(r, col: str) -> str:
    return "all" if r.condition_id == POOLED else f"{r[col]:g}"


def write_difference_table(out: Path, name: str, wide: dict, actions: list) -> None:
    """Numerical 9 x 5 table (.csv + .tex), cells 'mean [lo, hi]' in pp (RL - BL), from the same arrays as the heatmap."""
    cells = [[format_cell(wide["mean"][i, j], wide["lo"][i, j], wide["hi"][i, j]) for j in range(len(actions))]
             for i in range(len(wide["traffic"]))]
    tbl = pd.DataFrame(cells, columns=actions)
    tbl.insert(0, "Disturbance", wide["disturbance"])
    tbl.insert(0, "Traffic", wide["traffic"])
    tbl.to_csv(out / f"{name}.csv", index=False)
    header = ["Traffic", "Disturbance"] + [f"{_tex_action(a)} (pp)" for a in actions]
    rows = [[t, d] + row for t, d, row in zip(wide["traffic"], wide["disturbance"], cells)]
    _write_tex(out / f"{name}.tex", header, rows, "cc" + "c" * len(actions))


def write_correlation_tex(out: Path, name: str, df: pd.DataFrame) -> None:
    rows = [[_tex_level(r, "traffic_t"), _tex_level(r, "disturbance_t"), _tex_action(r.action),
             _m(r.spearman_rho, 2), str(int(r.n))] for _, r in df.iterrows()]
    _write_tex(out / f"{name}.tex", ["Traffic", "Disturbance", "Action", "Spearman $\\rho$", "$n$"],
               rows, "cclrr")


def write_all(out: Path, name: str, df: pd.DataFrame, tex_writer) -> None:
    df = df.round(6)
    df.to_csv(out / f"{name}.csv", index=False)
    tex_writer(out, name, df)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_action_mix(sf: pd.DataFrame, actions: list, path: Path) -> None:
    ts, ds = sorted(sf.traffic_t.unique()), sorted(sf.disturbance_t.unique())
    fig, axes = plt.subplots(len(ts), len(ds), figsize=(2.9 * len(ds) + 1.6, 2.7 * len(ts) + 0.8),
                             sharey=True, squeeze=False)
    for i, t in enumerate(ts):
        for j, d in enumerate(ds):
            ax = axes[i, j]
            g = sf[(sf.traffic_t == t) & (sf.disturbance_t == d)]
            for x, tag in ((0, "rl"), (1, "bl")):
                bottom = 0.0
                for a in actions:
                    col = g[f"share_{a}_{tag}"].to_numpy(float)
                    v = float(np.nanmean(col)) if np.isfinite(col).any() else 0.0
                    ax.bar(x, v, bottom=bottom, width=0.7, color=ACTION_COLORS.get(a, "grey"))
                    bottom += v
            ax.set_xticks([0, 1], ["RL", "Rule"])
            ax.set_title(f"Traffic {t:g} / Dist. {d:g}", fontsize=9)
            ax.set_ylim(0, 100)
            if j == 0:
                ax.set_ylabel("Share of decisions (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ACTION_COLORS.get(a, "grey")) for a in actions]
    fig.legend(handles, actions, loc="center right", frameon=False)
    fig.suptitle("Mean action share per episode, RL vs rule-based", fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.86, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_difference_heatmap(wide: dict, actions: list, title: str, path: Path) -> None:
    """9 x 5 heatmap of the mean RL - BL difference (pp); diverging scale centred at 0; n/a cells hatched grey."""
    mat = wide["mean"]
    m = float(np.nanmax(np.abs(mat))) if np.isfinite(mat).any() else 1.0
    m = m if m > 0 else 1.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e6e6e6")
    fig, ax = plt.subplots(figsize=(1.35 * len(actions) + 3.4, 0.5 * len(mat) + 2.2))
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m), aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                dark = abs(v) > 0.6 * m
                ax.text(j, i, _pp(v), ha="center", va="center", fontsize=8, color="white" if dark else "black")
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color="#555555")
    ax.set_xticks(range(len(actions)), actions, fontsize=9)
    # Two row-label columns (Traffic, Disturbance), matching the numerical table.
    ax.set_yticks([])
    tr = ax.get_yaxis_transform()   # x in axes coordinates, y in data coordinates
    for i, (t, d) in enumerate(zip(wide["traffic"], wide["disturbance"])):
        ax.text(-0.14, i, t, transform=tr, ha="center", va="center", fontsize=9)
        ax.text(-0.04, i, d, transform=tr, ha="center", va="center", fontsize=9)
    ax.text(-0.14, -0.75, "Traffic", transform=tr, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(-0.04, -0.75, "Disturbance", transform=tr, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="Mean difference, RL - RB baseline (percentage points)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_corr_heatmap(corr: pd.DataFrame, actions: list, path: Path) -> None:
    keys = [POOLED] + sorted(k for k in corr.condition_id.unique() if k != POOLED)
    mat = np.full((len(actions), len(keys)), np.nan)
    labels = []
    for j, k in enumerate(keys):
        sub = corr[corr.condition_id == k]
        labels.append("all" if k == POOLED else f"T{sub.traffic_t.iloc[0]:g}\nD{sub.disturbance_t.iloc[0]:g}")
        for i, a in enumerate(actions):
            v = sub[sub.action == a].spearman_rho
            if len(v):
                mat[i, j] = v.iloc[0]
    fig, ax = plt.subplots(figsize=(1.0 * len(keys) + 2.5, 0.7 * len(actions) + 2.0))
    im = ax.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect="auto")
    for i in range(len(actions)):
        for j in range(len(keys)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(keys)), labels, fontsize=8)
    ax.set_yticks(range(len(actions)), actions, fontsize=9)
    ax.set_title("Spearman rho: (RL - BL action share) vs relative cost difference\n"
                 "positive = more of this action goes with RL being relatively costlier", fontsize=10)
    fig.colorbar(im, ax=ax, label="rho")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment A: action-preference analysis (RL vs rule-based).")
    ap.add_argument("--run-dir", type=Path, default=OUTPUT_DIR / "Experiment_A")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir or (args.run_dir / "analysis_actions")
    out.mkdir(parents=True, exist_ok=True)

    info_path = args.run_dir / "run_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        mode = "argmax" if info.get("rl_deterministic_argmax", True) else "stochastic"
        print(f"[actions] RL policy mode in this run: {mode}")

    df = pd.read_csv(args.run_dir / "episodes.csv")
    actions = detect_actions(df)
    rl, bl = df[df.policy == "rl"], df[df.policy == "rule_based"]
    paired = rl.merge(bl, on=KEYS, suffixes=("_rl", "_bl"))
    print(f"[actions] {len(paired)} paired seeds, actions: {', '.join(actions)}")

    sf = build_seed_frame(paired, actions)
    for tag in ("rl", "bl"):
        n0 = int((sf[f"total_{tag}"] == 0).sum())
        if n0:
            print(f"[WARNING] {n0} {tag} episodes made no decisions; excluded from share statistics")

    share = build_difference_table(sf, actions, "share")
    rate = build_difference_table(sf, actions, "rate")      # all five actions, incl. STOP and PROCEED
    corr = build_correlation_table(sf, actions)

    for res, tname, hname, title in (
        (share, "table_action_share", "heatmap_action_share",
         "Action share: mean difference RL - RB baseline (pp)"),
        (rate, "table_action_conditional_rate", "heatmap_action_conditional_rate",
         "Conditional selection rate: mean difference RL - RB baseline (pp)"),
    ):
        wide = to_wide(res, actions)
        assert wide["mean"].shape == (9, len(actions)), f"{tname}: expected 9 conditions x {len(actions)} actions"
        write_difference_table(out, tname, wide, actions)
        fig_difference_heatmap(wide, actions, title, out / f"{hname}.png")

    write_all(out, "table_action_cost_correlation", corr, lambda o, n, d: write_correlation_tex(o, n, d))

    fig_action_mix(sf, actions, out / "fig_action_mix.png")
    fig_corr_heatmap(corr, actions, out / "fig_action_cost_corr.png")

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.2f}".format):
        cols = ["traffic_t", "disturbance_t", "action", "diff_pp_mean", "diff_pp_mean_ci_lo", "diff_pp_mean_ci_hi"]
        print("\ntable_action_share\n", share[cols].to_string(index=False))
        print("\ntable_action_conditional_rate\n", rate[cols].to_string(index=False))
        print("\ntable_action_cost_correlation (pooled)\n",
              corr[corr.condition_id == POOLED][["action", "spearman_rho", "n"]].to_string(index=False))
    print(f"\n[actions] wrote tables and figures to {out}")


if __name__ == "__main__":
    main()