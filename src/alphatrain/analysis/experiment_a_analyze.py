"""
experiment_a_analyze.py
=======================
Statistics, tables and figures for Experiment A. Reads episodes.csv written by
experiment_a_run.py; never touches SUMO or the checkpoint.

    python -m alphatrain.analysis.experiment_a_analyze
    python -m alphatrain.analysis.experiment_a_analyze --run-dir outputs/Experiment_A --out-dir outputs/Experiment_A/analysis
    

Definitions (all paired by seed; RL vs rule-based on the identical scenario)
-------------------------------------------------------------------------
Every difference is computed per paired seed first; all statistics are then taken over those
per-seed values (never from aggregated RL and BL means).

Relative cost difference         100 * (RL - BL) / BL of controllable cost (%). Negative = RL cheaper.
Relative controllable delay      100 * (RL - BL) / BL of controllable delay (%). Negative = RL better.
Completion difference            RL - BL completion rate, in percentage points. Positive = RL better.
Seeds with BL value <= 0 are undefined for the relative differences and are excluded from them (the
valid count is exported as n_valid). Completion differences need no division, so every paired seed is
kept. Extreme but valid seeds are never removed, winsorised or down-weighted.

Statistics per condition for each difference
    mean            Student t-interval over seeds
    median          percentile bootstrap interval, N_BOOT resamples of the seeds
    10% trimmed     10% of the observations removed from each tail (floor(0.1 n) per tail), then the
    mean            mean; percentile bootstrap interval with the same trimming inside every resample
    win rate        (cost only) share of seeds with RL controllable cost strictly lower than BL
                    (ties = loss), Wilson score 95% interval
The bootstrap uses a fixed random seed (BOOT_SEED), so repeated runs give identical numbers. The median
and the trimmed mean share the same resamples within a condition.

Outputs (out-dir), each as .csv and .tex (tabular only, booktabs):
    table_cost_absolute          BL / RL mean controllable cost, RL cost per vehicle and per conflict
    table_cost_difference        relative controllable-cost difference + win rate
    table_delay_difference       relative controllable-delay difference
    table_completion_difference  completion-rate difference (percentage points)
    table_computational_scaling  one row per train-count level (traffic level not shown): RL median runtime
                                 per episode and per train, RL/BL runtime ratio
Figures (unchanged): fig_heatmap_cost.png, fig_dotplot_cost.png, fig_tradeoff.png, fig_runtime.png
Table files from earlier versions of this script are moved to out-dir/legacy_tables (--keep-legacy
leaves them where they are). The .tex files hold only the tabular; table environment, caption and
label go in the thesis.
"""
from __future__ import annotations

from alphatrain.paths import OUTPUT_DIR

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

try:
    from scipy import stats
except ImportError:
    stats = None

N_BOOT = 10_000
BOOT_SEED = 20261105
TRIM = 0.10

COLORS = {"rl": "#1f77b4", "bl": "#d95f02"}
TRAFFIC_COLORS = ["#2ca02c", "#ff7f0e", "#9467bd", "#1f77b4", "#d62728"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
KEYS = ["condition_id", "traffic_t", "disturbance_t", "seed"]

LEGACY_TABLES = [
    "table_main.csv", "table_main.tex", "table_operational.csv", "table_operational.tex",
    "table_all_metrics.csv", "table_tradeoff.tex", "table_secondary.tex", "table_runtime.csv",
    "table_runtime_per_train.csv", "table_runtime_per_train.tex", "table_runtime_fit.csv",
    "table_runtime_fit.tex",
]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def t_crit(n: int, conf: float = 0.95) -> float:
    if n < 2:
        return float("nan")
    return float(stats.t.ppf(0.5 + conf / 2, n - 1)) if stats is not None else 1.96


def mean_ci(x) -> tuple:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    m = float(x.mean())
    if n < 2:
        return m, float("nan"), float("nan"), n
    half = t_crit(n) * float(x.std(ddof=1)) / np.sqrt(n)
    return m, m - half, m + half, n


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def rel_diff(rl, bl) -> np.ndarray:
    """Per-seed (RL - BL) / BL; NaN where BL <= 0."""
    rl, bl = np.asarray(rl, float), np.asarray(bl, float)
    out = np.full(rl.shape, np.nan)
    ok = bl > 0
    out[ok] = (rl[ok] - bl[ok]) / bl[ok]
    return out


def trimmed_mean(x, prop: float = TRIM) -> float:
    """Mean after removing floor(prop * n) observations from each tail (same rule as scipy.stats.trim_mean)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0:
        return float("nan")
    k = int(prop * n)
    return float(x[k:n - k].mean())


def bootstrap_median_trimmed(x, n_boot: int = N_BOOT, seed: int = BOOT_SEED, prop: float = TRIM,
                             conf: float = 0.95, chunk: int = 2000) -> tuple:
    """Percentile bootstrap CIs for the median and the trimmed mean from the same resamples of the seeds.

    Returns (median_lo, median_hi, trimmed_lo, trimmed_hi). A fresh generator with a fixed seed makes the
    result depend only on the data, not on the order in which conditions are processed.
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (float("nan"),) * 4
    rng = np.random.default_rng(seed)
    k = int(prop * n)
    meds, tms = np.empty(n_boot), np.empty(n_boot)
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        s = x[rng.integers(0, n, size=(b, n))]
        meds[done:done + b] = np.median(s, axis=1)
        s.sort(axis=1)
        tms[done:done + b] = s[:, k:n - k].mean(axis=1)
        done += b
    a = 100 * (1 - conf) / 2
    med_lo, med_hi = np.percentile(meds, [a, 100 - a])
    tm_lo, tm_hi = np.percentile(tms, [a, 100 - a])
    return float(med_lo), float(med_hi), float(tm_lo), float(tm_hi)


def robust_stats(x) -> dict:
    """Mean (t-interval), median and 10% trimmed mean (bootstrap intervals) of the finite values in x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    nan = float("nan")
    if len(x) == 0:
        return dict(mean=nan, mean_lo=nan, mean_hi=nan, median=nan, median_lo=nan, median_hi=nan,
                    trimmed=nan, trimmed_lo=nan, trimmed_hi=nan, n_valid=0)
    m, lo, hi, n = mean_ci(x)
    med_lo, med_hi, tm_lo, tm_hi = bootstrap_median_trimmed(x)
    return dict(mean=m, mean_lo=lo, mean_hi=hi,
                median=float(np.median(x)), median_lo=med_lo, median_hi=med_hi,
                trimmed=trimmed_mean(x), trimmed_lo=tm_lo, trimmed_hi=tm_hi, n_valid=n)


def spearman(x, y) -> tuple:
    """Spearman rank correlation (Pearson on ranks) over finite pairs; returns (rho, n)."""
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float)}).dropna()
    if len(d) < 3:
        return float("nan"), len(d)
    return float(d.x.rank().corr(d.y.rank())), len(d)


def add_ci(row: dict, name: str, x, with_n: bool = False) -> None:
    m, lo, hi, n = mean_ci(x)
    row[f"{name}_mean"], row[f"{name}_lo"], row[f"{name}_hi"] = m, lo, hi
    if with_n:
        row[f"{name}_n_valid"] = n


def completion_scale(df: pd.DataFrame) -> float:
    """Factor that turns completion-rate differences into percentage points.

    Completion rates stored as fractions (max <= 1) are multiplied by 100; rates already stored
    in percent are left unchanged. The decision is read from the data and printed in main().
    """
    mx = np.nanmax(df.completion_rate.to_numpy(float))
    return 100.0 if mx <= 1.0 + 1e-9 else 1.0


def per_seed_difference(g: pd.DataFrame, metric: str, scale: float) -> np.ndarray:
    """Per-seed RL - BL difference for one condition (relative % for cost and delay, pp for completion)."""
    if metric == "cost":
        return 100 * rel_diff(g.controllable_cost_rl, g.controllable_cost_bl)
    if metric == "delay":
        return 100 * rel_diff(g.controllable_delay_s_rl, g.controllable_delay_s_bl)
    if metric == "completion":
        return scale * (g.completion_rate_rl - g.completion_rate_bl).to_numpy(float)
    raise ValueError(metric)


STEMS = {"cost": "cost_diff_pct", "delay": "delay_diff_pct", "completion": "completion_diff_pp"}


# ---------------------------------------------------------------------------
# Tables (DataFrames; written by write_table)
# ---------------------------------------------------------------------------
def build_main_table(paired: pd.DataFrame) -> pd.DataFrame:
    """Per-condition summary used for Table 1 and for the figures."""
    rows = []
    for cid, g in paired.groupby("condition_id", sort=True):
        r = {"condition_id": cid, "traffic_t": g.traffic_t.iloc[0], "disturbance_t": g.disturbance_t.iloc[0],
             "n_pairs": len(g), "mean_n_vehicles": g.n_vehicles_rl.mean()}
        for tag in ("rl", "bl"):
            for col in ("controllable_cost", "uncontrollable_cost", "total_cost_actual",
                        "cost_per_vehicle", "cost_per_conflict", "n_conflicts", "n_completed",
                        "completion_rate", "controllable_delay_s", "total_delay_s"):
                r[f"{tag}_{col}"] = g[f"{col}_{tag}"].mean()   # NaN-skipping mean
            r[f"{tag}_runtime_mean_s"] = g[f"runtime_s_{tag}"].mean()
            r[f"{tag}_runtime_median_s"] = g[f"runtime_s_{tag}"].median()
            r[f"{tag}_runtime_p95_s"] = g[f"runtime_s_{tag}"].quantile(0.95)

        # Delta_s on controllable cost (percent); mean and t-interval are what the figures draw
        add_ci(r, "delta_cost_pct", 100 * rel_diff(g.controllable_cost_rl, g.controllable_cost_bl), with_n=True)
        wins = int((g.controllable_cost_rl < g.controllable_cost_bl).sum())
        r["win_rate"] = wins / len(g)
        r["win_lo"], r["win_hi"] = wilson(wins, len(g))

        # Trade-off categories (for fig_tradeoff's companion statistics)
        cost_better = g.controllable_cost_rl < g.controllable_cost_bl
        delay_worse = g.controllable_delay_s_rl > g.controllable_delay_s_bl
        compl_worse = g.completion_rate_rl < g.completion_rate_bl
        n = len(g)
        r["share_cost_better_no_sacrifice"] = int((cost_better & ~delay_worse & ~compl_worse).sum()) / n
        r["share_cost_better_delay_worse"] = int((cost_better & delay_worse & ~compl_worse).sum()) / n
        r["share_cost_better_compl_worse"] = int((cost_better & compl_worse).sum()) / n
        r["share_cost_not_better"] = int((~cost_better).sum()) / n

        add_ci(r, "completion_diff", g.completion_rate_rl - g.completion_rate_bl)
        add_ci(r, "delay_ctrl_rel_pct", 100 * rel_diff(g.controllable_delay_s_rl, g.controllable_delay_s_bl), with_n=True)
        rows.append(r)
    return pd.DataFrame(rows)


def build_cost_absolute(main: pd.DataFrame) -> pd.DataFrame:
    """Table 1: mean absolute controllable cost (BL, RL) and RL cost per vehicle / per conflict."""
    return pd.DataFrame({
        "condition_id": main.condition_id,
        "traffic_t": main.traffic_t,
        "disturbance_t": main.disturbance_t,
        "bl_controllable_cost_mean": main.bl_controllable_cost,
        "rl_controllable_cost_mean": main.rl_controllable_cost,
        "rl_cost_per_vehicle_mean": main.rl_cost_per_vehicle,
        "rl_cost_per_conflict_mean": main.rl_cost_per_conflict,
    })


def build_difference_table(paired: pd.DataFrame, metric: str, scale: float) -> pd.DataFrame:
    """Tables 2-4: mean / median / 10% trimmed mean of the per-seed difference, one row per condition."""
    stem = STEMS[metric]
    rows = []
    for cid, g in paired.groupby("condition_id", sort=True):
        st = robust_stats(per_seed_difference(g, metric, scale))
        r = {"condition_id": cid, "traffic_t": g.traffic_t.iloc[0], "disturbance_t": g.disturbance_t.iloc[0],
             f"{stem}_mean": st["mean"], f"{stem}_mean_ci_lo": st["mean_lo"], f"{stem}_mean_ci_hi": st["mean_hi"],
             f"{stem}_median": st["median"], f"{stem}_median_ci_lo": st["median_lo"], f"{stem}_median_ci_hi": st["median_hi"],
             f"{stem}_trimmed10": st["trimmed"], f"{stem}_trimmed10_ci_lo": st["trimmed_lo"],
             f"{stem}_trimmed10_ci_hi": st["trimmed_hi"]}
        if metric == "cost":
            wins = int((g.controllable_cost_rl < g.controllable_cost_bl).sum())
            lo, hi = wilson(wins, len(g))
            r.update(win_rate_pct=100 * wins / len(g), win_ci_lo_pct=100 * lo, win_ci_hi_pct=100 * hi,
                     win_n_trials=len(g))
        r["n_valid"] = st["n_valid"]
        rows.append(r)
    return pd.DataFrame(rows)


def runtime_tables(df: pd.DataFrame) -> tuple:
    """Per-condition runtime summary and linear fits; only the fits are used (by fig_runtime)."""
    def agg(g):
        return pd.Series({
            "n": len(g), "mean_n_vehicles": g.n_vehicles.mean(),
            "runtime_mean_s": g.runtime_s.mean(), "runtime_median_s": g.runtime_s.median(),
            "runtime_p95_s": g.runtime_s.quantile(0.95),
        })
    per_cond = df.groupby(["condition_id", "traffic_t", "disturbance_t", "policy"]).apply(agg).reset_index()
    overall = df.groupby("policy").apply(agg).reset_index()
    overall.insert(0, "condition_id", "all")
    table = pd.concat([per_cond, overall], ignore_index=True)

    fits = []
    for pol, g in df.groupby("policy"):
        if g.n_vehicles.nunique() > 1:
            slope, icpt = np.polyfit(g.n_vehicles, g.runtime_s, 1)
            r2 = np.corrcoef(g.n_vehicles, g.runtime_s)[0, 1] ** 2
        else:
            slope = icpt = r2 = np.nan
        fits.append({"policy": pol, "slope_s_per_vehicle": slope, "intercept_s": icpt, "r2": r2})
    return table, pd.DataFrame(fits)


def build_scaling_table(df: pd.DataFrame) -> pd.DataFrame:
    """Table 5: one row per traffic level (disturbance levels pooled), identified by its mean train count.

    The traffic level itself is not exported; rows are ordered by traffic level, i.e. by increasing train
    count. Medians are taken over the episodes of that level. Runtime per train = episode runtime / number
    of scheduled trains. The ratio is median RL episode runtime divided by median BL episode runtime of the
    same level.
    """
    d = df[df.n_vehicles > 0].copy()
    if len(d) != len(df):
        print(f"[WARNING] {len(df) - len(d)} episodes with no scheduled trains excluded from the runtime table")
    d["runtime_per_train_s"] = d.runtime_s / d.n_vehicles
    rows = []
    for _, g in d.groupby("traffic_t", sort=True):
        rl, bl = g[g.policy == "rl"], g[g.policy == "rule_based"]
        rl_med, bl_med = rl.runtime_s.median(), bl.runtime_s.median()
        rows.append({
            "mean_scheduled_trains": g.n_vehicles.mean(),
            "rl_median_episode_runtime_s": rl_med,
            "rl_median_runtime_per_train_s": rl.runtime_per_train_s.median(),
            "runtime_ratio_rl_over_bl": rl_med / bl_med if bl_med > 0 else np.nan,
            "n_episodes_rl": len(rl),
            "n_episodes_bl": len(bl),
        })
    return pd.DataFrame(rows)


def report_valid_n(tables: dict, n_pairs: dict) -> None:
    """Print every condition where a statistic uses fewer seeds than there are pairs."""
    found = False
    for name, t in tables.items():
        for r in t.to_dict("records"):
            if r["n_valid"] != n_pairs[r["condition_id"]]:
                found = True
                print(f"[valid-n] {name}, condition {r['condition_id']}: {int(r['n_valid'])} of "
                      f"{int(n_pairs[r['condition_id']])} seeds valid (BL value <= 0 excluded from relative differences)")
    if not found:
        print("[valid-n] all statistics use every paired seed")


def archive_legacy_tables(out: Path) -> None:
    """Move table files written by earlier versions of this script into out/legacy_tables."""
    moved = []
    for name in LEGACY_TABLES:
        p = out / name
        if p.exists():
            dest = out / "legacy_tables"
            dest.mkdir(exist_ok=True)
            p.replace(dest / name)
            moved.append(name)
    if moved:
        print(f"[cleanup] moved {len(moved)} earlier table files to {out / 'legacy_tables'}: {', '.join(moved)}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_heatmap(main: pd.DataFrame, path: Path) -> None:
    ts, ds = sorted(main.traffic_t.unique()), sorted(main.disturbance_t.unique())
    def grid(col):
        return main.pivot(index="traffic_t", columns="disturbance_t", values=col).reindex(index=ts, columns=ds)
    m, lo, hi = grid("delta_cost_pct_mean"), grid("delta_cost_pct_lo"), grid("delta_cost_pct_hi")
    vmax = max(np.nanmax(np.abs(m.values)), 1e-9)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(m.values, origin="lower", cmap="RdYlGn_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    for i in range(len(ts)):
        for j in range(len(ds)):
            v = m.values[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center")
                continue
            sig = "*" if (lo.values[i, j] > 0 or hi.values[i, j] < 0) else ""
            ax.text(j, i, f"{v:+.1f}%{sig}\n[{lo.values[i, j]:+.1f}, {hi.values[i, j]:+.1f}]",
                    ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(ds)), [f"{d:g}" for d in ds])
    ax.set_yticks(range(len(ts)), [f"{t:g}" for t in ts])
    ax.set_xlabel("Disturbance level t")
    ax.set_ylabel("Traffic level t")
    ax.set_title("Relative controllable-cost difference, RL vs rule-based\n(negative = RL cheaper; * = 95% CI excludes 0)")
    fig.colorbar(im, ax=ax, label="Mean Δs (%)")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_dotplot(main: pd.DataFrame, path: Path) -> None:
    """Figure 1: forest plot of the mean relative controllable-cost difference per condition.

    One row per condition, sorted by traffic level then disturbance level; colour = traffic level.
    Bars are the 95% Student t-intervals over seeds (same data as the mean columns of the cost-difference
    table). A hollow marker means no interval could be computed (fewer than two valid seeds).
    """
    m = main.sort_values(["traffic_t", "disturbance_t"]).reset_index(drop=True)
    traffic = sorted(m.traffic_t.unique())

    ypos, y, prev = [], 0.0, None
    for t in m.traffic_t:
        if prev is not None and t != prev:
            y += 0.6                       # visual gap between traffic groups
        ypos.append(y)
        y += 1.0
        prev = t
    m["y"] = ypos

    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(m) + 2.8))
    for i, t in enumerate(traffic):
        c = TRAFFIC_COLORS[i % len(TRAFFIC_COLORS)]
        s = m[m.traffic_t == t]
        mean = s.delta_cost_pct_mean.to_numpy(float)
        lo = s.delta_cost_pct_lo.to_numpy(float)
        hi = s.delta_cost_pct_hi.to_numpy(float)
        yy = s.y.to_numpy(float)
        ok = np.isfinite(lo) & np.isfinite(hi)
        if ok.any():
            ax.errorbar(mean[ok], yy[ok], xerr=np.vstack([mean[ok] - lo[ok], hi[ok] - mean[ok]]),
                        fmt="o", color=c, ecolor=c, elinewidth=1.6, capsize=3, ms=6)
        if (~ok).any():
            ax.plot(mean[~ok], yy[~ok], "o", color=c, mfc="white", ms=6)

    ax.axvline(0, color="k", lw=0.9)
    ax.set_yticks(m.y.to_numpy(float), [f"Traffic {t:g} / Disturbance {d:g}"
                                        for t, d in zip(m.traffic_t, m.disturbance_t)])
    ax.invert_yaxis()
    ax.set_xlabel("Mean relative controllable-cost difference (%)\n(RL − rule-based) / rule-based × 100")
    ax.set_title("Controllable cost of RL relative to the rule-based baseline\n"
                 "mean per condition with 95% confidence interval over seeds", pad=26)
    ax.text(0.0, 1.015, "← RL cheaper", transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color="0.35")
    ax.text(1.0, 1.015, "Rule-based cheaper →", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color="0.35")
    ax.grid(axis="x", alpha=0.3)
    handles = [Line2D([0], [0], marker="o", ls="-", color=TRAFFIC_COLORS[i % len(TRAFFIC_COLORS)],
                      label=f"Traffic level {t:g}") for i, t in enumerate(traffic)]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_tradeoff(paired: pd.DataFrame, path: Path, scale: float = 1.0) -> None:
    """Per-seed paired changes: does a cost gain come with more delay or lower completion?

    One point = one seed (RL vs baseline on the identical scenario). x = change in controllable
    cost, y = change in controllable delay (left) / completion rate in percentage points (right).
    The shaded quadrant is 'RL better on both'. Colour = traffic level, marker = disturbance level.
    """
    d = paired.copy()
    d["d_cost"] = 100 * rel_diff(d.controllable_cost_rl, d.controllable_cost_bl)
    d["d_delay"] = 100 * rel_diff(d.controllable_delay_s_rl, d.controllable_delay_s_bl)
    d["d_compl"] = scale * (d.completion_rate_rl - d.completion_rate_bl)
    traffic, dist = sorted(d.traffic_t.unique()), sorted(d.disturbance_t.unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    panels = (
        (axes[0], "d_delay", "Controllable delay change, RL vs rule-based (%)   (↓ RL better)", True),
        (axes[1], "d_compl", "Completion-rate difference, RL − rule-based (percentage points)   (↑ RL better)", False),
    )
    for ax, ycol, ylabel, lower_is_better in panels:
        for i, t in enumerate(traffic):
            for j, s in enumerate(dist):
                m = (d.traffic_t == t) & (d.disturbance_t == s)
                ax.scatter(d.d_cost[m], d[ycol][m], s=20, alpha=0.6, linewidths=0,
                           color=TRAFFIC_COLORS[i % len(TRAFFIC_COLORS)], marker=MARKERS[j % len(MARKERS)])
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        xr = (x0, min(0.0, x1))
        yr = (y0, min(0.0, y1)) if lower_is_better else (max(0.0, y0), y1)
        if xr[0] < xr[1] and yr[0] < yr[1]:
            ax.fill_between(list(xr), yr[0], yr[1], color="#2ca02c", alpha=0.08, lw=0)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0, color="k", lw=0.8)
        rho, n = spearman(d.d_cost, d[ycol])
        ax.set_title(f"Spearman ρ = {rho:+.2f}  (n = {n} seeds)", fontsize=10)
        ax.set_xlabel("Controllable cost change, RL vs rule-based (%)   (← RL better)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    handles = [Line2D([0], [0], marker="o", ls="", color=TRAFFIC_COLORS[i % len(TRAFFIC_COLORS)],
                      label=f"traffic {t:g}") for i, t in enumerate(traffic)]
    handles += [Line2D([0], [0], marker=MARKERS[j % len(MARKERS)], ls="", color="gray",
                       label=f"disturbance {s:g}") for j, s in enumerate(dist)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_runtime(df: pd.DataFrame, fits: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for pol, name in (("rule_based", "Rule-based"), ("rl", "RL")):
        d = df[df.policy == pol]
        if d.empty:
            continue
        c = COLORS["bl" if pol == "rule_based" else "rl"]
        ax.scatter(d.n_vehicles, d.runtime_s, s=10, alpha=0.25, color=c)
        med = d.groupby("n_vehicles").runtime_s.median()
        ax.plot(med.index, med.values, color=c, lw=1.6, label=f"{name} (median per train count)")
        f = fits[fits.policy == pol].iloc[0]
        if np.isfinite(f.slope_s_per_vehicle):
            xs = np.linspace(d.n_vehicles.min(), d.n_vehicles.max(), 50)
            ax.plot(xs, f.slope_s_per_vehicle * xs + f.intercept_s, "--", color=c, lw=1,
                    label=f"{name} linear fit ({f.slope_s_per_vehicle:.2f} s/train, R²={f.r2:.2f})")
    ax.set_xlabel("Number of scheduled trains per episode"); ax.set_ylabel("Episode runtime (s)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
# Export: CSV and LaTeX written from the same rounded frame
# ---------------------------------------------------------------------------
def _fin(x) -> bool:
    return x is not None and np.isfinite(x)


def _dec(values, lo: int = 1, hi: int = 3) -> int:
    """Decimals giving about three significant digits for the typical magnitude, within [lo, hi]."""
    v = np.abs(np.asarray(values, float))
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return lo
    return int(np.clip(2 - np.floor(np.log10(np.median(v))), lo, hi))


def _m(x, d: int = 2) -> str:
    """Single number in math mode, or '--' if missing."""
    return f"${x:.{d}f}$" if _fin(x) else "--"


def _iv(lo, hi, d: int = 1) -> str:
    """Confidence interval '[lo, hi]' in math mode, or '--' if missing."""
    return f"$[{lo:.{d}f},\\,{hi:.{d}f}]$" if (_fin(lo) and _fin(hi)) else "--"


def _write_tex(path: Path, header: list, rows: list, colspec: str, pre_header: list | None = None) -> None:
    """Write only the tabular. Table environment, \\resizebox, caption and label go in the thesis:
        \\resizebox{\\textwidth}{!}{\\input{path/to/table_x}}
    Requires \\usepackage{booktabs} (and graphicx for \\resizebox)."""
    lines = [
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        *(pre_header or []),
        " & ".join(header) + " \\\\",
        "\\midrule",
        *[" & ".join(r) + " \\\\" for r in rows],
        "\\bottomrule",
        "\\end{tabular}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _cells(r, spec: list) -> list:
    """Formatted LaTeX cells for one row. spec items: ('label', col, None), ('num', col, d), ('interval', (lo, hi), d)."""
    cells = []
    for kind, col, d in spec:
        if kind == "label":
            cells.append(f"{r[col]:g}")
        elif kind == "num":
            cells.append(_m(r[col], d))
        else:
            cells.append(_iv(r[col[0]], r[col[1]], d))
    return cells


def write_table(out: Path, name: str, df: pd.DataFrame, spec: list, header: list, colspec: str,
                pre_header: list | None = None) -> None:
    """Write name.csv and name.tex from the same frame (rounded to 6 decimals), so both hold identical numbers."""
    df = df.round(6)
    df.to_csv(out / f"{name}.csv", index=False)
    rows = [_cells(r, spec) for _, r in df.iterrows()]
    _write_tex(out / f"{name}.tex", header, rows, colspec, pre_header)


def _group_header(labels: list) -> list:
    """Two-column group captions above the Estimate / CI sub-headings (booktabs cmidrules)."""
    first = "\\multicolumn{2}{c}{}" + "".join(f" & \\multicolumn{{2}}{{c}}{{{g}}}" for g in labels) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(labels)))
    return [first, rules]


def difference_layout(metric: str, dec: int) -> tuple:
    """(spec, header, colspec, pre_header) for Tables 2-4."""
    stem = STEMS[metric]
    unit = "pp" if metric == "completion" else "\\%"
    spec = [("label", "traffic_t", None), ("label", "disturbance_t", None)]
    for key in ("mean", "median", "trimmed10"):
        spec += [("num", f"{stem}_{key}", dec),
                 ("interval", (f"{stem}_{key}_ci_lo", f"{stem}_{key}_ci_hi"), dec)]
    groups = [f"Mean ({unit})", f"Median ({unit})", f"10\\% trimmed mean ({unit})"]
    if metric == "cost":
        spec += [("num", "win_rate_pct", 1), ("interval", ("win_ci_lo_pct", "win_ci_hi_pct"), 1)]
        groups.append("Win rate (\\%)")
    header = ["Traffic", "Disturbance"] + ["Estimate", "95\\% CI"] * len(groups)
    return spec, header, "cc" + "rc" * len(groups), _group_header(groups)


def table_layouts(tables: dict) -> dict:
    """Decimal precision and column layout for every table; shared by the writer and the verifier."""
    t1 = tables["table_cost_absolute"]
    d_cost = _dec(pd.concat([t1.bl_controllable_cost_mean, t1.rl_controllable_cost_mean]))
    layouts = {
        "table_cost_absolute": (
            [("label", "traffic_t", None), ("label", "disturbance_t", None),
             ("num", "bl_controllable_cost_mean", d_cost), ("num", "rl_controllable_cost_mean", d_cost),
             ("num", "rl_cost_per_vehicle_mean", _dec(t1.rl_cost_per_vehicle_mean)),
             ("num", "rl_cost_per_conflict_mean", _dec(t1.rl_cost_per_conflict_mean))],
            ["Traffic", "Disturbance", "BL cost", "RL cost", "RL cost per vehicle", "RL cost per conflict"],
            "ccrrrr", None),
    }
    for name, metric, dec in (("table_cost_difference", "cost", 1), ("table_delay_difference", "delay", 1),
                              ("table_completion_difference", "completion", 2)):
        layouts[name] = difference_layout(metric, dec)
    t5 = tables["table_computational_scaling"]
    layouts["table_computational_scaling"] = (
        [("num", "mean_scheduled_trains", 1),
         ("num", "rl_median_episode_runtime_s", _dec(t5.rl_median_episode_runtime_s)),
         ("num", "rl_median_runtime_per_train_s", _dec(t5.rl_median_runtime_per_train_s, lo=2, hi=4)),
         ("num", "runtime_ratio_rl_over_bl", 2)],
        ["Scheduled trains (mean)", "RL median episode runtime (s)", "RL median runtime per train (s/train)",
         "Runtime ratio (RL/BL)"],
        "rrrr", None)
    return layouts


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
def _tex_numbers(path: Path) -> list:
    """Numbers appearing in each data row of a .tex tabular (between \\midrule and \\bottomrule)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    body = lines[lines.index("\\midrule") + 1: lines.index("\\bottomrule")]
    return [re.findall(r"-?\d+(?:\.\d+)?", ln) for ln in body]


def _expected_numbers(r, spec: list) -> list:
    out = []
    for kind, col, d in spec:
        if kind == "label":
            out.append(f"{r[col]:g}")
        elif kind == "num":
            if _fin(r[col]):
                out.append(f"{r[col]:.{d}f}")
        elif _fin(r[col[0]]) and _fin(r[col[1]]):
            out += [f"{r[col[0]]:.{d}f}", f"{r[col[1]]:.{d}f}"]
    return out


def verify_outputs(paired: pd.DataFrame, df: pd.DataFrame, main_t: pd.DataFrame, out: Path, scale: float,
                   layouts: dict) -> bool:
    """Check the exported tables against an independent recomputation and check .tex against .csv.

    Independent route: per-seed differences recomputed here; t-intervals from scipy.stats.t.interval; Wilson
    intervals from scipy.stats.binomtest; trimmed means from scipy.stats.trim_mean; bootstrap intervals from a
    separate loop-based bootstrap with another seed (agreement within Monte-Carlo tolerance, since two
    different random streams cannot match exactly). SciPy-dependent checks are skipped without SciPy.
    """
    ok_all = True

    def chk(label, got, want, atol=2e-3):
        nonlocal ok_all
        if pd.isna(got) and pd.isna(want):
            return
        if np.isfinite(got) and np.isfinite(want) and abs(got - want) <= atol:
            return
        ok_all = False
        print(f"[verify] MISMATCH {label}: exported={got} recomputed={want}")

    def indep_bootstrap(x, seed=7, b=2000):
        rng = np.random.default_rng(seed)
        meds, tms = [], []
        for _ in range(b):
            s = rng.choice(x, size=len(x), replace=True)
            meds.append(np.median(s))
            tms.append(stats.trim_mean(s, TRIM) if stats is not None else trimmed_mean(s))
        return np.percentile(meds, [2.5, 97.5]), np.percentile(tms, [2.5, 97.5])

    def chk_stats(label, x, r, stem):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        chk(f"{label} n_valid", r["n_valid"], len(x), atol=0)
        if len(x) == 0:
            return
        chk(f"{label} mean", r[f"{stem}_mean"], x.mean())
        chk(f"{label} median", r[f"{stem}_median"], np.median(x))
        chk(f"{label} trimmed mean", r[f"{stem}_trimmed10"],
            stats.trim_mean(x, TRIM) if stats is not None else trimmed_mean(x))
        if len(x) < 2:
            return
        if stats is not None and x.std(ddof=1) > 0:
            lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
            chk(f"{label} mean CI lo", r[f"{stem}_mean_ci_lo"], lo)
            chk(f"{label} mean CI hi", r[f"{stem}_mean_ci_hi"], hi)
        (m_lo, m_hi), (t_lo, t_hi) = indep_bootstrap(x)
        for nm, got_lo, got_hi, w_lo, w_hi in (
                ("median", r[f"{stem}_median_ci_lo"], r[f"{stem}_median_ci_hi"], m_lo, m_hi),
                ("trimmed mean", r[f"{stem}_trimmed10_ci_lo"], r[f"{stem}_trimmed10_ci_hi"], t_lo, t_hi)):
            tol = max(0.25 * (w_hi - w_lo), 2e-3)
            chk(f"{label} {nm} bootstrap CI lo (MC tolerance)", got_lo, w_lo, atol=tol)
            chk(f"{label} {nm} bootstrap CI hi (MC tolerance)", got_hi, w_hi, atol=tol)

    csv = {n: pd.read_csv(out / f"{n}.csv") for n in layouts}

    for cid, g in paired.groupby("condition_id", sort=True):
        tag = f"condition {cid}"
        # Table 1
        r = csv["table_cost_absolute"].query("condition_id == @cid").iloc[0]
        chk(f"{tag} BL cost", r.bl_controllable_cost_mean, g.controllable_cost_bl.mean())
        chk(f"{tag} RL cost", r.rl_controllable_cost_mean, g.controllable_cost_rl.mean())
        chk(f"{tag} RL cost per vehicle", r.rl_cost_per_vehicle_mean, g.cost_per_vehicle_rl.mean())
        chk(f"{tag} RL cost per conflict", r.rl_cost_per_conflict_mean, g.cost_per_conflict_rl.mean())
        # Tables 2-4
        for name, metric in (("table_cost_difference", "cost"), ("table_delay_difference", "delay"),
                             ("table_completion_difference", "completion")):
            r = csv[name].query("condition_id == @cid").iloc[0]
            if metric == "cost":
                x = 100 * (g.controllable_cost_rl - g.controllable_cost_bl) / g.controllable_cost_bl.where(g.controllable_cost_bl > 0)
            elif metric == "delay":
                x = 100 * (g.controllable_delay_s_rl - g.controllable_delay_s_bl) / g.controllable_delay_s_bl.where(g.controllable_delay_s_bl > 0)
            else:
                x = scale * (g.completion_rate_rl - g.completion_rate_bl)
            chk_stats(f"{tag} {metric}", x, r, STEMS[metric])
            if metric == "cost":
                wins = int((g.controllable_cost_rl < g.controllable_cost_bl).sum())
                chk(f"{tag} win rate", r.win_rate_pct, 100 * wins / len(g))
                if stats is not None and hasattr(stats, "binomtest"):
                    ci = stats.binomtest(wins, len(g)).proportion_ci(confidence_level=0.95, method="wilson")
                    chk(f"{tag} Wilson lo", r.win_ci_lo_pct, 100 * ci.low)
                    chk(f"{tag} Wilson hi", r.win_ci_hi_pct, 100 * ci.high)
                # Figure 1 draws main_t; its mean and t-interval must equal the table's.
                f = main_t[main_t.condition_id == cid].iloc[0]
                chk(f"{tag} figure vs table mean", f.delta_cost_pct_mean, r.cost_diff_pct_mean)
                chk(f"{tag} figure vs table CI lo", f.delta_cost_pct_lo, r.cost_diff_pct_mean_ci_lo)
                chk(f"{tag} figure vs table CI hi", f.delta_cost_pct_hi, r.cost_diff_pct_mean_ci_hi)

    # Table 5
    d = df[df.n_vehicles > 0]
    t5 = csv["table_computational_scaling"]
    groups = list(d.groupby("traffic_t", sort=True))
    if len(t5) != len(groups):
        ok_all = False
        print(f"[verify] MISMATCH table_computational_scaling: {len(t5)} rows but {len(groups)} traffic levels")
    else:
        for i, (t, g) in enumerate(groups):
            r = t5.iloc[i]
            rl, bl = g[g.policy == "rl"], g[g.policy == "rule_based"]
            tag = f"scaling, level with {g.n_vehicles.mean():.1f} trains"
            chk(f"{tag} mean trains", r.mean_scheduled_trains, g.n_vehicles.mean())
            chk(f"{tag} RL median episode runtime", r.rl_median_episode_runtime_s, rl.runtime_s.median())
            chk(f"{tag} RL median runtime per train", r.rl_median_runtime_per_train_s,
                (rl.runtime_s / rl.n_vehicles).median())
            chk(f"{tag} runtime ratio", r.runtime_ratio_rl_over_bl, rl.runtime_s.median() / bl.runtime_s.median())

    # .tex must show exactly the numbers of the .csv (to the displayed precision), row by row
    for name, (spec, _h, _c, _p) in layouts.items():
        tex_rows = _tex_numbers(out / f"{name}.tex")
        c = csv[name]
        if len(tex_rows) != len(c):
            ok_all = False
            print(f"[verify] MISMATCH {name}: {len(tex_rows)} rows in .tex but {len(c)} in .csv")
            continue
        for i, (_, r) in enumerate(c.iterrows()):
            if tex_rows[i] != _expected_numbers(r, spec):
                ok_all = False
                print(f"[verify] MISMATCH {name} row {i}: .tex {tex_rows[i]} vs .csv {_expected_numbers(r, spec)}")

    if stats is None:
        print("[verify] SciPy not installed: t-interval, Wilson and trimmed-mean cross-checks use the script's own formulas")
    print("[verify] OK: five tables agree with an independent recomputation and .tex matches .csv" if ok_all
          else "[verify] FAILED: see mismatches above")
    return ok_all


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment A: statistics, tables and figures.")
    ap.add_argument("--run-dir", type=Path, default=OUTPUT_DIR / "Experiment_A")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--keep-legacy", action="store_true",
                    help="leave table files from earlier versions in place instead of moving them to legacy_tables")
    args = ap.parse_args()
    out = args.out_dir or (args.run_dir / "analysis")
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.run_dir / "episodes.csv")
    rl, bl = df[df.policy == "rl"], df[df.policy == "rule_based"]
    paired = rl.merge(bl, on=KEYS, suffixes=("_rl", "_bl"))
    print(f"[analyze] {len(df)} rows; {len(paired)} complete RL/baseline pairs "
          f"({len(rl) - len(paired)} RL and {len(bl) - len(paired)} baseline rows unpaired)")

    # Sanity: identical scenarios must give identical schedules / disturbance counts.
    for col in ("n_vehicles", "n_vehicle_stop_disturbances", "n_infra_block_disturbances"):
        bad = int((paired[f"{col}_rl"] != paired[f"{col}_bl"]).sum())
        if bad:
            print(f"[WARNING] {col} differs between RL and baseline in {bad} pairs -- scenarios are not identical")

    scale = completion_scale(df)
    print(f"[analyze] completion_rate max = {np.nanmax(df.completion_rate.to_numpy(float)):.4g}: "
          + ("read as a fraction, differences multiplied by 100 to give percentage points" if scale == 100.0
             else "read as percent, differences already in percentage points"))
    print(f"[analyze] bootstrap: {N_BOOT} resamples, seed {BOOT_SEED}, {int(TRIM * 100)}% trimming per tail")

    main_t = build_main_table(paired)
    tables = {
        "table_cost_absolute": build_cost_absolute(main_t),
        "table_cost_difference": build_difference_table(paired, "cost", scale),
        "table_delay_difference": build_difference_table(paired, "delay", scale),
        "table_completion_difference": build_difference_table(paired, "completion", scale),
        "table_computational_scaling": build_scaling_table(df),
    }
    layouts = table_layouts(tables)
    for name, t in tables.items():
        spec, header, colspec, pre = layouts[name]
        write_table(out, name, t, spec, header, colspec, pre)

    _, rt_fit = runtime_tables(df)      # only the linear fits are used, by fig_runtime
    fig_heatmap(main_t, out / "fig_heatmap_cost.png")
    fig_dotplot(main_t, out / "fig_dotplot_cost.png")
    fig_tradeoff(paired, out / "fig_tradeoff.png", scale)
    fig_runtime(df, rt_fit, out / "fig_runtime.png")

    if not args.keep_legacy:
        archive_legacy_tables(out)
    n_pairs = paired.groupby("condition_id").size().to_dict()
    report_valid_n({k: tables[k] for k in ("table_cost_difference", "table_delay_difference",
                                           "table_completion_difference")}, n_pairs)
    verify_outputs(paired, df, main_t, out, scale, layouts)

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        for name, t in tables.items():
            print(f"\n{name}")
            print(t.to_string(index=False))
    print(f"\n[analyze] wrote tables and figures to {out}")


if __name__ == "__main__":
    main()