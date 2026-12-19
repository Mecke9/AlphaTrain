"""
evaluate_analyze.py
===================
Statistics, tables and figures for the scenario-grid evaluation written by evaluate.py.
Reads the existing leaf files and presents them the way experiment_a_analyze.py does.
evaluate.py itself is not touched.

    python -m alphatrain.analysis.evaluate_analyze
    python -m alphatrain.analysis.evaluate_analyze --root outputs/Evaluation_data --out-dir outputs/Evaluation_data/analysis
    python -m alphatrain.analysis.evaluate_analyze --level trains_mid          # level used for the headline tables (default)

Input tree (as written by evaluate.py):

    <root>/<disturbance scenario>/<trains_low|trains_mid|trains_high>/{rl,rule_based,safety}.csv

trains_low / trains_mid / trains_high = traffic t of 0.0 / 0.5 / 1.0.
rl.csv and rule_based.csv are paired by seed inside each leaf. safety.csv is optional and only
shown as an absolute reference (it is not part of the paired statistics).

Two sets of tables
------------------
Headline (out-dir):            ONLY the level given by --level (default trains_mid), one row per disturbance
                               scenario. The paired frame is filtered to that level BEFORE any statistic is
                               computed, so no episode from another level enters these numbers. The verifier
                               checks this explicitly.
Appendix (out-dir/full_grid):  the same tables over every scenario x level, with a Traffic column.

Definitions are those of experiment_a_analyze.py (its statistics functions are imported, so keep the two
files in the same folder). All differences are computed per paired seed first:
    Relative cost difference     100 * (RL - BL) / BL of controllable cost (%). Negative = RL cheaper.
    Relative controllable delay  100 * (RL - BL) / BL of controllable delay (%). Negative = RL better.
    Completion difference        RL - BL completion rate in percentage points. Positive = RL better.
    Seeds with BL value <= 0 are excluded from the relative differences (exported as n_valid).
Per difference: mean (Student t-interval), median and 10% trimmed mean (percentile bootstrap, fixed seed),
and for cost the win rate (RL strictly cheaper, ties = loss) with a Wilson 95% interval.
controllable delay = total_delay - unavoidable_delay (approximation, as in Experiment A).
Runtime is not recorded by evaluate.py, so there is no runtime table.

Outputs, each table as .csv and .tex (tabular only, booktabs):
    table_cost_absolute, table_cost_difference, table_delay_difference, table_completion_difference
Appendix additionally: table_main.csv (full per-cell summary) and the figures
    fig_heatmap_cost.png, fig_dotplot_cost.png, fig_completion.png, fig_delay.png
"""
from __future__ import annotations

from alphatrain.paths import OUTPUT_DIR

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

try:
    from scipy import stats
except ImportError:
    stats = None

from alphatrain.analysis.experiment_a_analyze import (COLORS, STEMS, TRIM, _dec, _fin, _iv, _m, _write_tex, add_ci,
                                  completion_scale, per_seed_difference, rel_diff, robust_stats,
                                  trimmed_mean, wilson)

SCENARIO_ORDER = ["dwell_only", "dwell_infra", "dwell_permanent_infra", "dwell_forced_stop", "all_mixed"]
LEVEL_T = {"trains_low": 0.0, "trains_mid": 0.5, "trains_high": 1.0}
LEVEL_ORDER = list(LEVEL_T)
POLICIES = ("rl", "rule_based", "safety")
KEYS = ["scenario", "level", "traffic_t", "seed"]

NEEDED = ["seed", "total_delay", "total_cost", "unavoidable_delay", "unavoidable_cost", "completion_ratio",
          "n_vehicles", "n_vehicle_stop_disturbances", "n_infra_block_disturbances",
          "n_unique_conflicts", "controllable_cost"]
LEVEL_COLORS = {"trains_low": "#2ca02c", "trains_mid": "#ff7f0e", "trains_high": "#9467bd"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def scenario_rank(name: str) -> tuple:
    return (SCENARIO_ORDER.index(name) if name in SCENARIO_ORDER else len(SCENARIO_ORDER), name)


def load_leaves(root: Path) -> pd.DataFrame:
    frames = []
    for scen_dir in sorted((d for d in root.iterdir() if d.is_dir() and d.name != "analysis"),
                           key=lambda d: scenario_rank(d.name)):
        for lvl in LEVEL_ORDER:
            lvl_dir = scen_dir / lvl
            if not lvl_dir.is_dir():
                continue
            for pol in POLICIES:
                p = lvl_dir / f"{pol}.csv"
                if not p.exists():
                    continue
                df = pd.read_csv(p, usecols=lambda c: c in NEEDED)   # skips the large nested columns
                missing = [c for c in NEEDED if c not in df.columns]
                if missing:
                    raise ValueError(f"{p}: missing columns {missing}")
                df["scenario"], df["level"], df["traffic_t"], df["policy"] = scen_dir.name, lvl, LEVEL_T[lvl], pol
                frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no <scenario>/<level>/<policy>.csv files found under {root}")
    df = pd.concat(frames, ignore_index=True)

    df["completion_rate"] = df["completion_ratio"]
    df["n_completed"] = (df["completion_ratio"] * df["n_vehicles"]).round()
    df["n_conflicts"] = df["n_unique_conflicts"]
    df["controllable_delay_s"] = (df["total_delay"] - df["unavoidable_delay"]).clip(lower=0)
    df["total_delay_s"] = df["total_delay"]
    df["cost_per_vehicle"] = df["controllable_cost"] / df["n_vehicles"].replace(0, np.nan)
    df["cost_per_conflict"] = df["controllable_cost"] / df["n_conflicts"].replace(0, np.nan)
    df["total_cost_actual"] = df["total_cost"]
    df["uncontrollable_cost"] = df["unavoidable_cost"]
    return df


# ---------------------------------------------------------------------------
# Per-cell summary (used for the figures and table_main.csv)
# ---------------------------------------------------------------------------
ABS_COLS = ("controllable_cost", "uncontrollable_cost", "total_cost_actual", "cost_per_vehicle",
            "cost_per_conflict", "n_conflicts", "n_completed", "completion_rate",
            "controllable_delay_s", "total_delay_s")


def build_main_table(paired: pd.DataFrame, safety: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scen, lvl), g in paired.groupby(["scenario", "level"], sort=False):
        r = {"scenario": scen, "level": lvl, "traffic_t": LEVEL_T[lvl], "n_pairs": len(g),
             "mean_n_vehicles": g.n_vehicles_rl.mean()}
        for tag in ("rl", "bl"):
            for col in ABS_COLS:
                r[f"{tag}_{col}"] = g[f"{col}_{tag}"].mean()

        add_ci(r, "delta_cost_pct", 100 * rel_diff(g.controllable_cost_rl, g.controllable_cost_bl), with_n=True)
        wins = int((g.controllable_cost_rl < g.controllable_cost_bl).sum())
        r["win_rate"] = wins / len(g)
        r["win_lo"], r["win_hi"] = wilson(wins, len(g))

        add_ci(r, "completion_diff", g.completion_rate_rl - g.completion_rate_bl)
        add_ci(r, "completed_vehicles_diff", g.n_completed_rl - g.n_completed_bl)
        add_ci(r, "delay_ctrl_diff_s", g.controllable_delay_s_rl - g.controllable_delay_s_bl)
        add_ci(r, "delay_ctrl_rel_pct", 100 * rel_diff(g.controllable_delay_s_rl, g.controllable_delay_s_bl), with_n=True)
        add_ci(r, "delay_total_diff_s", g.total_delay_s_rl - g.total_delay_s_bl)
        add_ci(r, "delay_total_rel_pct", 100 * rel_diff(g.total_delay_s_rl, g.total_delay_s_bl), with_n=True)
        add_ci(r, "cost_per_vehicle_diff", g.cost_per_vehicle_rl - g.cost_per_vehicle_bl)
        add_ci(r, "cost_per_conflict_diff", g.cost_per_conflict_rl - g.cost_per_conflict_bl)

        s = safety[(safety.scenario == scen) & (safety.level == lvl)]
        r["safety_n"] = len(s)
        for col in ("controllable_cost", "completion_rate", "controllable_delay_s"):
            r[f"safety_{col}"] = s[col].mean() if len(s) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Experiment-A-style tables (one row per scenario [x level])
# ---------------------------------------------------------------------------
def _base(scen: str, lvl: str) -> dict:
    return {"scenario": scen, "level": lvl, "traffic_t": LEVEL_T[lvl]}


def build_cost_absolute(paired: pd.DataFrame, safety: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute controllable cost (BL, RL), RL cost per vehicle / per conflict, safety-only reference."""
    rows = []
    for (scen, lvl), g in paired.groupby(["scenario", "level"], sort=False):
        s = safety[(safety.scenario == scen) & (safety.level == lvl)]
        rows.append({**_base(scen, lvl), "n_pairs": len(g),
                     "bl_controllable_cost_mean": g.controllable_cost_bl.mean(),
                     "rl_controllable_cost_mean": g.controllable_cost_rl.mean(),
                     "rl_cost_per_vehicle_mean": g.cost_per_vehicle_rl.mean(),
                     "rl_cost_per_conflict_mean": g.cost_per_conflict_rl.mean(),
                     "safety_controllable_cost_mean": s.controllable_cost.mean() if len(s) else np.nan})
    return pd.DataFrame(rows)


def build_difference_table(paired: pd.DataFrame, metric: str, scale: float) -> pd.DataFrame:
    stem = STEMS[metric]
    rows = []
    for (scen, lvl), g in paired.groupby(["scenario", "level"], sort=False):
        st = robust_stats(per_seed_difference(g, metric, scale))
        r = {**_base(scen, lvl), "n_pairs": len(g),
             f"{stem}_mean": st["mean"], f"{stem}_mean_ci_lo": st["mean_lo"], f"{stem}_mean_ci_hi": st["mean_hi"],
             f"{stem}_median": st["median"], f"{stem}_median_ci_lo": st["median_lo"],
             f"{stem}_median_ci_hi": st["median_hi"],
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


def make_tables(paired: pd.DataFrame, safety: pd.DataFrame) -> tuple:
    """Four tables from exactly the frames passed in. Returns (tables, completion scale)."""
    # merged frame has completion_rate_rl / _bl; the scale is read only from the frame passed in
    scale = completion_scale(pd.DataFrame({"completion_rate": pd.concat([paired.completion_rate_rl, paired.completion_rate_bl])}))
    return {
        "table_cost_absolute": build_cost_absolute(paired, safety),
        "table_cost_difference": build_difference_table(paired, "cost", scale),
        "table_delay_difference": build_difference_table(paired, "delay", scale),
        "table_completion_difference": build_difference_table(paired, "completion", scale),
    }, scale


# ---------------------------------------------------------------------------
# Export: CSV and LaTeX written from the same rounded frame
# ---------------------------------------------------------------------------
def _group_header(labels: list, n_label: int) -> list:
    first = f"\\multicolumn{{{n_label}}}{{c}}{{}}" + "".join(f" & \\multicolumn{{2}}{{c}}{{{g}}}" for g in labels) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{n_label + 1 + 2 * i}-{n_label + 2 + 2 * i}}}" for i in range(len(labels)))
    return [first, rules]


def _label_spec(with_level: bool) -> list:
    return [("text", "scenario", None)] + ([("label", "traffic_t", None)] if with_level else [])


def difference_layout(metric: str, dec: int, with_level: bool) -> tuple:
    stem = STEMS[metric]
    unit = "pp" if metric == "completion" else "\\%"
    spec = _label_spec(with_level)
    for key in ("mean", "median", "trimmed10"):
        spec += [("num", f"{stem}_{key}", dec),
                 ("interval", (f"{stem}_{key}_ci_lo", f"{stem}_{key}_ci_hi"), dec)]
    groups = [f"Mean ({unit})", f"Median ({unit})", f"10\\% trimmed mean ({unit})"]
    if metric == "cost":
        spec += [("num", "win_rate_pct", 1), ("interval", ("win_ci_lo_pct", "win_ci_hi_pct"), 1)]
        groups.append("Win rate (\\%)")
    n_label = 2 if with_level else 1
    header = ["Scenario"] + (["Traffic"] if with_level else []) + ["Estimate", "95\\% CI"] * len(groups)
    return spec, header, ("lc" if with_level else "l") + "rc" * len(groups), _group_header(groups, n_label)


def table_layouts(tables: dict, with_level: bool) -> dict:
    t1 = tables["table_cost_absolute"]
    d_cost = _dec(pd.concat([t1.bl_controllable_cost_mean, t1.rl_controllable_cost_mean]))
    layouts = {
        "table_cost_absolute": (
            _label_spec(with_level) +
            [("num", "bl_controllable_cost_mean", d_cost), ("num", "rl_controllable_cost_mean", d_cost),
             ("num", "rl_cost_per_vehicle_mean", _dec(t1.rl_cost_per_vehicle_mean)),
             ("num", "rl_cost_per_conflict_mean", _dec(t1.rl_cost_per_conflict_mean)),
             ("num", "safety_controllable_cost_mean", d_cost)],
            ["Scenario"] + (["Traffic"] if with_level else []) +
            ["BL cost", "RL cost", "RL cost per vehicle", "RL cost per conflict", "Safety-only cost (ref.)"],
            ("lc" if with_level else "l") + "rrrrr", None),
    }
    for name, metric, dec in (("table_cost_difference", "cost", 1), ("table_delay_difference", "delay", 1),
                              ("table_completion_difference", "completion", 2)):
        layouts[name] = difference_layout(metric, dec, with_level)
    return layouts


def _cells(r, spec: list) -> list:
    cells = []
    for kind, col, d in spec:
        if kind == "text":
            cells.append(str(r[col]).replace("_", " "))
        elif kind == "label":
            cells.append(f"{r[col]:g}")
        elif kind == "num":
            cells.append(_m(r[col], d))
        else:
            cells.append(_iv(r[col[0]], r[col[1]], d))
    return cells


HEAD_DROP = ["level", "traffic_t", "n_pairs", "n_valid", "win_n_trials"]   # headline: one level, no bookkeeping columns
FULL_DROP = ["level", "n_pairs", "n_valid", "win_n_trials"]                   # appendix keeps traffic_t to tell rows apart


def write_tables(out: Path, tables: dict, layouts: dict, drop: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        spec, header, colspec, pre = layouts[name]
        t = t.round(6).drop(columns=drop, errors="ignore")
        t.to_csv(out / f"{name}.csv", index=False)
        _write_tex(out / f"{name}.tex", header, [_cells(r, spec) for _, r in t.iterrows()], colspec, pre)


# ---------------------------------------------------------------------------
# Verification (independent recomputation, as in experiment_a_analyze.py)
# ---------------------------------------------------------------------------
def _tex_numbers(path: Path) -> list:
    import re
    lines = path.read_text(encoding="utf-8").splitlines()
    body = lines[lines.index("\\midrule") + 1: lines.index("\\bottomrule")]
    return [re.findall(r"-?\d+(?:\.\d+)?", ln) for ln in body]


def _expected_numbers(r, spec: list) -> list:
    out = []
    for kind, col, d in spec:
        if kind == "text":
            continue
        if kind == "label":
            out.append(f"{r[col]:g}")
        elif kind == "num":
            if _fin(r[col]):
                out.append(f"{r[col]:.{d}f}")
        elif _fin(r[col[0]]) and _fin(r[col[1]]):
            out += [f"{r[col[0]]:.{d}f}", f"{r[col[1]]:.{d}f}"]
    return out


def verify_set(name: str, paired: pd.DataFrame, out: Path, layouts: dict, scale: float, drop: list, only_level=None) -> bool:
    ok_all = True

    def chk(label, got, want, atol=2e-3):
        nonlocal ok_all
        if pd.isna(got) and pd.isna(want):
            return
        if np.isfinite(got) and np.isfinite(want) and abs(got - want) <= atol:
            return
        ok_all = False
        print(f"[verify:{name}] MISMATCH {label}: exported={got} recomputed={want}")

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
        if "n_valid" in r.index:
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
        for nm, gl, gh, wl, wh in (("median", r[f"{stem}_median_ci_lo"], r[f"{stem}_median_ci_hi"], m_lo, m_hi),
                                   ("trimmed mean", r[f"{stem}_trimmed10_ci_lo"], r[f"{stem}_trimmed10_ci_hi"], t_lo, t_hi)):
            tol = max(0.25 * (wh - wl), 2e-3)
            chk(f"{label} {nm} bootstrap CI lo (MC tolerance)", gl, wl, atol=tol)
            chk(f"{label} {nm} bootstrap CI hi (MC tolerance)", gh, wh, atol=tol)

    csv = {n: pd.read_csv(out / f"{n}.csv") for n in layouts}

    if only_level is not None:   # headline tables: no row, and no source episode, from another level
        if set(paired.level) != {only_level}:
            ok_all = False
            print(f"[verify:{name}] MISMATCH source frame contains levels {sorted(set(paired.level))}")
    for n, c in csv.items():
        left = [col for col in drop if col in c.columns]
        if left:
            ok_all = False
            print(f"[verify:{name}] MISMATCH {n}.csv still has dropped columns {left}")

    for (scen, lvl), g in paired.groupby(["scenario", "level"], sort=False):
        tag = f"{scen}/{lvl}"
        sel = lambda t: (t[t.scenario == scen] if "traffic_t" not in t.columns
                         else t[(t.scenario == scen) & np.isclose(t.traffic_t, LEVEL_T[lvl])]).iloc[0]
        r = sel(csv["table_cost_absolute"])
        chk(f"{tag} BL cost", r.bl_controllable_cost_mean, g.controllable_cost_bl.mean())
        chk(f"{tag} RL cost", r.rl_controllable_cost_mean, g.controllable_cost_rl.mean())
        chk(f"{tag} RL cost per vehicle", r.rl_cost_per_vehicle_mean, g.cost_per_vehicle_rl.mean())
        chk(f"{tag} RL cost per conflict", r.rl_cost_per_conflict_mean, g.cost_per_conflict_rl.mean())
        for tname, metric in (("table_cost_difference", "cost"), ("table_delay_difference", "delay"),
                              ("table_completion_difference", "completion")):
            r = sel(csv[tname])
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

    for n, (spec, _h, _c, _p) in layouts.items():
        tex_rows, c = _tex_numbers(out / f"{n}.tex"), csv[n]
        if len(tex_rows) != len(c):
            ok_all = False
            print(f"[verify:{name}] MISMATCH {n}: {len(tex_rows)} rows in .tex but {len(c)} in .csv")
            continue
        for i, (_, r) in enumerate(c.iterrows()):
            if tex_rows[i] != _expected_numbers(r, spec):
                ok_all = False
                print(f"[verify:{name}] MISMATCH {n} row {i}: .tex {tex_rows[i]} vs .csv {_expected_numbers(r, spec)}")

    print(f"[verify:{name}] " + ("OK: tables agree with an independent recomputation and .tex matches .csv"
                                 if ok_all else "FAILED: see mismatches above"))
    return ok_all


def report_valid_n(name: str, tables: dict) -> None:
    found = False
    for tname in ("table_cost_difference", "table_delay_difference", "table_completion_difference"):
        for r in tables[tname].to_dict("records"):
            if r["n_valid"] != r["n_pairs"]:
                found = True
                print(f"[valid-n:{name}] {tname}, {r['scenario']}/{r['level']}: {int(r['n_valid'])} of "
                      f"{int(r['n_pairs'])} seeds valid (BL value <= 0 excluded from relative differences)")
    if not found:
        print(f"[valid-n:{name}] all statistics use every paired seed")


# ---------------------------------------------------------------------------
# Figures (full grid)
# ---------------------------------------------------------------------------
def dot_ci(ax, y, mean, lo, hi, color, label=None) -> None:
    """Dots with 95% interval bars; a hollow dot means no interval could be computed."""
    y, mean, lo, hi = (np.asarray(a, float) for a in (y, mean, lo, hi))
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        ax.errorbar(mean[ok], y[ok], xerr=np.vstack([mean[ok] - lo[ok], hi[ok] - mean[ok]]), fmt="o",
                    color=color, ecolor=color, elinewidth=1.6, capsize=3, ms=6, label=label)
    if (~ok).any():
        ax.plot(mean[~ok], y[~ok], "o", color=color, mfc="white", ms=6)


def nice(s: str) -> str:
    return s.replace("_", " ")


def row_labels(main: pd.DataFrame) -> list:
    return [f"{nice(s)} / traffic {t:g}" for s, t in zip(main.scenario, main.traffic_t)]


def row_positions(main: pd.DataFrame) -> np.ndarray:
    pos, y, prev = [], 0.0, None
    for s in main.scenario:
        if prev is not None and s != prev:
            y += 0.6
        pos.append(y)
        y += 1.0
        prev = s
    return np.array(pos)


def fig_heatmap(main: pd.DataFrame, path: Path) -> None:
    scens = list(dict.fromkeys(main.scenario))
    def grid(col):
        return main.pivot(index="scenario", columns="level", values=col).reindex(index=scens, columns=LEVEL_ORDER)
    m, lo, hi = grid("delta_cost_pct_mean"), grid("delta_cost_pct_lo"), grid("delta_cost_pct_hi")
    vmax = max(np.nanmax(np.abs(m.values)), 1e-9)
    fig, ax = plt.subplots(figsize=(7.2, 1.0 + 0.95 * len(scens)))
    im = ax.imshow(m.values, origin="upper", aspect="auto", cmap="RdYlGn_r",
                   norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    for i in range(len(scens)):
        for j in range(len(LEVEL_ORDER)):
            v = m.values[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center")
                continue
            sig = "*" if (lo.values[i, j] > 0 or hi.values[i, j] < 0) else ""
            ax.text(j, i, f"{v:+.1f}%{sig}\n[{lo.values[i, j]:+.1f}, {hi.values[i, j]:+.1f}]",
                    ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(LEVEL_ORDER)), [f"{LEVEL_T[l]:g}" for l in LEVEL_ORDER])
    ax.set_yticks(range(len(scens)), [nice(s) for s in scens])
    ax.set_xlabel("Traffic level t")
    ax.set_ylabel("Disturbance scenario")
    ax.set_title("Relative controllable-cost difference, RL vs rule-based\n(negative = RL cheaper; * = 95% CI excludes 0)")
    fig.colorbar(im, ax=ax, label="Mean Δs (%)")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_dotplot(main: pd.DataFrame, path: Path) -> None:
    y = row_positions(main)
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(main) + 2))
    for lvl in LEVEL_ORDER:
        s = (main.level == lvl).values
        if s.any():
            dot_ci(ax, y[s], main.delta_cost_pct_mean[s], main.delta_cost_pct_lo[s], main.delta_cost_pct_hi[s],
                   color=LEVEL_COLORS[lvl], label=f"traffic {LEVEL_T[lvl]:g}")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, row_labels(main)); ax.invert_yaxis()
    ax.set_xlabel("Mean Δs of controllable cost (%), 95% CI   (← RL better)")
    ax.legend(loc="best"); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_completion(main: pd.DataFrame, path: Path) -> None:
    y = row_positions(main)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 0.5 * len(main) + 2), sharey=True)
    if main.safety_n.gt(0).any():
        a.scatter(main.safety_completion_rate, y, marker="^", color="#7f7f7f", label="Safety only (reference)")
    a.scatter(main.bl_completion_rate, y, marker="s", color=COLORS["bl"], label="Rule-based")
    a.scatter(main.rl_completion_rate, y, marker="o", color=COLORS["rl"], label="RL")
    a.set_xlabel("Mean completion rate"); a.legend(fontsize=8); a.grid(axis="x", alpha=0.3)
    dot_ci(b, y, main.completion_diff_mean, main.completion_diff_lo, main.completion_diff_hi, color="k")
    b.axvline(0, color="k", lw=0.8)
    b.set_xlabel("Completion difference RL − rule-based (95% CI)   (→ RL better)"); b.grid(axis="x", alpha=0.3)
    a.set_yticks(y, row_labels(main)); a.invert_yaxis()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def fig_delay(main: pd.DataFrame, path: Path) -> None:
    y = row_positions(main)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 0.5 * len(main) + 2), sharey=True)
    dot_ci(a, y - 0.15, main.delta_cost_pct_mean, main.delta_cost_pct_lo, main.delta_cost_pct_hi,
           color="#444444", label="controllable cost")
    dot_ci(a, y + 0.15, main.delay_ctrl_rel_pct_mean, main.delay_ctrl_rel_pct_lo, main.delay_ctrl_rel_pct_hi,
           color=COLORS["rl"], label="controllable delay")
    a.axvline(0, color="k", lw=0.8)
    a.set_xlabel("Relative change RL vs rule-based (%), 95% CI   (← RL better)"); a.legend(); a.grid(axis="x", alpha=0.3)
    dot_ci(b, y, main.delay_ctrl_diff_s_mean, main.delay_ctrl_diff_s_lo, main.delay_ctrl_diff_s_hi, color=COLORS["rl"])
    b.axvline(0, color="k", lw=0.8)
    b.set_xlabel("Controllable delay difference RL − rule-based (s), 95% CI   (← RL better)"); b.grid(axis="x", alpha=0.3)
    a.set_yticks(y, row_labels(main)); a.invert_yaxis()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Scenario-grid evaluation: statistics, tables and figures.")
    ap.add_argument("--root", type=Path, default=OUTPUT_DIR / "Evaluation_data")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--level", choices=LEVEL_ORDER, default="trains_mid",
                    help="level used for the headline tables (default: trains_mid)")
    args = ap.parse_args()
    out = args.out_dir or (args.root / "analysis")
    out_full = out / "full_grid"
    out.mkdir(parents=True, exist_ok=True)
    out_full.mkdir(parents=True, exist_ok=True)

    df = load_leaves(args.root)
    rl, bl, sf = (df[df.policy == p] for p in POLICIES)
    if rl.empty or bl.empty:
        raise SystemExit("need both rl.csv and rule_based.csv in at least one leaf")
    paired = rl.merge(bl, on=KEYS, suffixes=("_rl", "_bl"))
    order = {k: i for i, k in enumerate(dict.fromkeys(zip(df.scenario, df.level)))}
    paired = paired.iloc[np.argsort([order[(s, l)] for s, l in zip(paired.scenario, paired.level)], kind="stable")]
    print(f"[analyze] {len(paired)} paired RL/baseline episodes in {paired.groupby(['scenario', 'level']).ngroups} leaves "
          f"({len(rl) - len(paired)} RL and {len(bl) - len(paired)} baseline rows unpaired); safety rows: {len(sf)}")

    for col in ("n_vehicles", "n_vehicle_stop_disturbances", "n_infra_block_disturbances"):
        bad = int((paired[f"{col}_rl"] != paired[f"{col}_bl"]).sum())
        if bad:
            print(f"[WARNING] {col} differs between RL and baseline in {bad} pairs -- scenarios are not identical")

    # Headline: filter FIRST, then compute. Nothing from the other levels reaches these tables.
    head_p = paired[paired.level == args.level].copy()
    head_s = sf[sf.level == args.level].copy()
    if head_p.empty:
        raise SystemExit(f"no paired episodes at level {args.level}")
    head_tables, head_scale = make_tables(head_p, head_s)
    head_layouts = table_layouts(head_tables, with_level=False)
    write_tables(out, head_tables, head_layouts, HEAD_DROP)

    full_tables, full_scale = make_tables(paired, sf)
    full_layouts = table_layouts(full_tables, with_level=True)
    write_tables(out_full, full_tables, full_layouts, FULL_DROP)

    main_t = build_main_table(paired, sf)
    main_t.round(4).to_csv(out_full / "table_main.csv", index=False)
    fig_heatmap(main_t, out_full / "fig_heatmap_cost.png")
    fig_dotplot(main_t, out_full / "fig_dotplot_cost.png")
    fig_completion(main_t, out_full / "fig_completion.png")
    fig_delay(main_t, out_full / "fig_delay.png")

    print(f"[analyze] headline level {args.level}: {len(head_p)} pairs, "
          f"completion_rate read as {'fraction (x100 -> pp)' if head_scale == 100.0 else 'percent'}")
    report_valid_n("headline", head_tables)
    report_valid_n("full_grid", full_tables)
    verify_set("headline", head_p, out, head_layouts, head_scale, HEAD_DROP, only_level=args.level)
    verify_set("full_grid", paired, out_full, full_layouts, full_scale, FULL_DROP)

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        for name, t in head_tables.items():
            print(f"\n{name} ({args.level})")
            print(t.to_string(index=False))
    print(f"\n[analyze] headline tables in {out}; full-grid tables and figures in {out_full}")


if __name__ == "__main__":
    main()