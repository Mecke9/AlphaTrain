#!/usr/bin/env python3
r"""
Cargo-type distribution of controllable delay for the RL train dispatcher.

Usage
-----
    python -m alphatrain.analysis.cargo_delay_analysis --data-dir path/to/data --out-dir path/to/results
    python -m alphatrain.analysis.cargo_delay_analysis --vehicles /x/vehicles.csv --out-dir results

Input   vehicles.csv  (one row per vehicle x episode x policy), columns:
        condition_id, traffic_t, disturbance_t, seed, policy, vehicle_id, route_id,
        vehicle_type, cargo_type, cost_rate, delay_s, societal_cost,
        unavoidable_delay_s, unavoidable_cost, completed
        Passenger trains have an empty cargo_type and are labelled "passenger".

Output  Only the tables chosen with --tables are created (default: shares_global,
        comparison_global, incomplete_overlap). Each is written as a CSV, and as a LaTeX
        table in <out-dir>/tex/ where one exists (+ tex/preview.tex that inputs them all;
        needs \usepackage{booktabs} and \usepackage{graphicx}). All available tables:
        episode_cargo                 per (episode, cargo) base table, all shares
        shares_global / _by_condition aggregates of the base table
        comparison_global / _by_condition   RL vs baseline, paired
        episode_inequality, inequality_global / _by_condition   Gini, Jain
        incomplete_by_cargo / _by_cargo_condition / _by_route / _overlap

Method notes
------------
* controllable delay = delay_s - unavoidable_delay_s (same for cost). Every share uses controllable.
* Order: per-episode first, then aggregate. Aggregates are pooled ratio-of-sums.
* Vehicles in one episode share conflicts, so they are not independent. All confidence
  intervals resample whole episodes (seeds), never vehicles; for RL-vs-baseline the same
  resampled seeds are used for both policies (paired).
* By default ALL vehicles are included, also those with completed == 0. Their delay_s is the
  delay accrued by the end of the simulation (for vehicles that never departed: from their
  scheduled departure to the end), so it is a lower bound on what it would have become.
  --completed-only leaves them out of the delay tables. The incomplete_* tables count them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CARGO_ORDER = ["passenger", "high_value", "process", "industrial", "bulk_low"]  # by cost rate
COND = ["condition_id", "traffic_t", "disturbance_t"]
EPISODE_KEYS = COND + ["seed", "policy"]
PAIR_KEYS = COND + ["seed"]
REQUIRED = EPISODE_KEYS + ["vehicle_id", "route_id", "vehicle_type", "cargo_type", "delay_s",
                           "societal_cost", "unavoidable_delay_s", "unavoidable_cost", "completed"]


# ----------------------------------------------------------------------------- loading
def load_vehicles(path, clip_negative=True, basis="controllable"):
    """basis="controllable": delay_s - unavoidable_delay_s (cost likewise).
    basis="raw": delay_s and societal_cost as logged, no subtraction. The columns are still
    named controllable_delay / controllable_cost so every table has the same layout; in raw mode they
    simply hold the raw values."""
    v = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in REQUIRED if c not in v.columns]
    if missing:
        sys.exit(f"{path}: missing columns {missing}")
    v["cargo_type"] = v["cargo_type"].replace("", "passenger")
    unknown = set(v.cargo_type) - set(CARGO_ORDER)
    if unknown:
        sys.exit(f"Unknown cargo types {unknown}; add them to CARGO_ORDER")
    v["cargo_type"] = pd.Categorical(v["cargo_type"], CARGO_ORDER, ordered=True)

    v["controllable_delay_raw"] = v.delay_s - v.unavoidable_delay_s
    v["controllable_cost_raw"] = v.societal_cost - v.unavoidable_cost
    lo = 0 if clip_negative else None
    v["controllable_delay"] = v.controllable_delay_raw.clip(lower=lo)
    v["controllable_cost"] = v.controllable_cost_raw.clip(lower=lo)
    if basis == "raw":
        v["controllable_delay"] = v.delay_s.astype(float)
        v["controllable_cost"] = v.societal_cost.astype(float)
    return v


# ----------------------------------------------------------------------------- statistics
def bootstrap(arrs, stat_fn, n_boot, seed=0):
    """Episode bootstrap. arrs: name -> (E episodes, C groups) additive arrays; stat_fn maps
    summed arrays -> name -> (rows, C). Same resampled indices for every array (paired).
    Returns name -> (point, lo, hi), 95% percentile interval."""
    E = len(next(iter(arrs.values())))
    rng = np.random.default_rng(seed)
    point = stat_fn({k: a.sum(0, keepdims=True) for k, a in arrs.items()})
    idx = rng.integers(0, E, (n_boot, E))
    boot = stat_fn({k: a[idx].sum(1) for k, a in arrs.items()})
    out = {}
    with np.errstate(all="ignore"):
        for name in point:
            lo, hi = np.nanpercentile(boot[name], [2.5, 97.5], axis=0)
            out[name] = (point[name][0], lo, hi)
    return out


def mean_ci(x, n_boot, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def gini(x):
    """0 = all vehicles equal, ->1 = one vehicle carries everything."""
    x = np.sort(np.asarray(x, float))
    n, s = len(x), x.sum()
    if n < 2 or s <= 0:
        return np.nan
    return 2 * np.sum(np.arange(1, n + 1) * x) / (n * s) - (n + 1) / n


def jain(x):
    """1 = all groups equal, 1/k = one group carries everything."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0 or x.sum() <= 0:
        return np.nan
    return x.sum() ** 2 / (len(x) * (x ** 2).sum())


# ----------------------------------------------------------------------------- shares
def episode_cargo_table(v, completed_only=False):
    """One row per (episode, cargo); all cargo types present in every episode (n=0 if none).
    fleet_share, delay_share, cost_share are within-episode shares (of all vehicles, or of
    completed vehicles only if completed_only);
    burden_index = delay_share / fleet_share; cost_delay_ratio = cost_share / delay_share."""
    d = v[v.completed == 1] if completed_only else v
    g = (d.groupby(EPISODE_KEYS + ["cargo_type"], observed=True)
           .agg(n=("vehicle_id", "size"), controllable_delay=("controllable_delay", "sum"),
                controllable_cost=("controllable_cost", "sum")).reset_index())
    eps = v[EPISODE_KEYS].drop_duplicates()
    cargo = pd.DataFrame({"cargo_type": pd.Categorical(CARGO_ORDER, CARGO_ORDER, ordered=True)})
    ep = (eps.merge(cargo, how="cross")
             .merge(g, on=EPISODE_KEYS + ["cargo_type"], how="left")
             .fillna({"n": 0, "controllable_delay": 0.0, "controllable_cost": 0.0}))
    tot = ep.groupby(EPISODE_KEYS, observed=True)[["n", "controllable_delay", "controllable_cost"]].transform("sum")
    ep["fleet_share"] = ep.n / tot.n
    ep["delay_share"] = ep.controllable_delay / tot.controllable_delay.where(tot.controllable_delay > 0)
    ep["cost_share"] = ep.controllable_cost / tot.controllable_cost.where(tot.controllable_cost > 0)
    ep["burden_index"] = ep.delay_share / ep.fleet_share.where(ep.n > 0)
    ep["cost_delay_ratio"] = ep.cost_share / ep.delay_share
    ep["mean_controllable_delay"] = ep.controllable_delay / ep.n.where(ep.n > 0)
    return ep


def _wide(g, col):
    return (g.pivot_table(index=["condition_id", "seed"], columns="cargo_type", values=col,
                          aggfunc="sum", observed=False)
             .reindex(columns=CARGO_ORDER).fillna(0).to_numpy())


def _share_stats(s):
    with np.errstate(all="ignore"):
        fleet = s["n"] / s["n"].sum(1, keepdims=True)
        dshare = s["delay"] / s["delay"].sum(1, keepdims=True)
        cshare = s["cost"] / s["cost"].sum(1, keepdims=True)
        return {"fleet_share": fleet, "delay_share": dshare, "cost_share": cshare,
                "burden_index": dshare / fleet, "cost_delay_ratio": cshare / dshare,
                "mean_controllable_delay": s["delay"] / s["n"]}


def aggregate(ep, by, n_boot):
    """Pooled ratio-of-sums over episodes (by=[] -> global); CIs resample episodes."""
    keys = list(by) + ["policy"]
    rows = []
    for key, g in ep.groupby(keys, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        arrs = {"n": _wide(g, "n"), "delay": _wide(g, "controllable_delay"), "cost": _wide(g, "controllable_cost")}
        res = bootstrap(arrs, _share_stats, n_boot)
        for j, c in enumerate(CARGO_ORDER):
            row = dict(zip(keys, key))
            row.update(cargo_type=c, n_vehicles=int(arrs["n"][:, j].sum()), n_episodes=len(arrs["n"]))
            for name, (p, lo, hi) in res.items():
                row[name], row[name + "_lo"], row[name + "_hi"] = p[j], lo[j], hi[j]
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- comparison
def paired_episode_table(v, agent, baseline, completed_only=False):
    """Per (episode, cargo) totals over the same vehicles under both policies (all vehicles, or only
    those that completed under BOTH policies if completed_only)."""
    k = PAIR_KEYS + ["vehicle_id"]
    a, b = v[v.policy == agent], v[v.policy == baseline]
    if completed_only:
        a, b = a[a.completed == 1], b[b.completed == 1]
    b = b[k + ["controllable_delay", "controllable_cost"]]
    m = a.merge(b, on=k, suffixes=("_agent", "_base"))
    return (m.groupby(PAIR_KEYS + ["cargo_type"], observed=True)
              .agg(n=("vehicle_id", "size"),
                   delay_agent=("controllable_delay_agent", "sum"), delay_base=("controllable_delay_base", "sum"),
                   cost_agent=("controllable_cost_agent", "sum"), cost_base=("controllable_cost_base", "sum"))
              .reset_index())


def _paired_stats(s):
    with np.errstate(all="ignore"):
        n, da, db, ca, cb = (s[k] for k in ("n", "da", "db", "ca", "cb"))
        fleet = n / n.sum(1, keepdims=True)
        sa, sb = da / da.sum(1, keepdims=True), db / db.sum(1, keepdims=True)
        return {"mean_controllable_agent": da / n, "mean_controllable_base": db / n,
                "delta_mean_controllable": (da - db) / n, "rel_change": (da - db) / db,
                "delta_mean_controllable_cost": (ca - cb) / n,
                "burden_agent": sa / fleet, "burden_base": sb / fleet,
                "delta_burden": (sa - sb) / fleet, "delta_delay_share": sa - sb}


def compare(pe, by, n_boot):
    """Rows per (group, cargo) plus an ALL row (share/burden columns are NaN for ALL)."""
    rows = []
    groups = pe.groupby(list(by), observed=True) if by else [((), pe)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        arrs = {"n": _wide(g, "n"), "da": _wide(g, "delay_agent"), "db": _wide(g, "delay_base"),
                "ca": _wide(g, "cost_agent"), "cb": _wide(g, "cost_base")}
        per_cargo = bootstrap(arrs, _paired_stats, n_boot)
        total = bootstrap({k: a.sum(1, keepdims=True) for k, a in arrs.items()}, _paired_stats, n_boot)
        for j, c in enumerate(CARGO_ORDER + ["ALL"]):
            row = dict(zip(by, key))
            row.update(cargo_type=c, n_episodes=len(arrs["n"]))
            row["n_vehicles"] = int(arrs["n"][:, j].sum()) if c != "ALL" else int(arrs["n"].sum())
            for name in per_cargo:
                p, lo, hi = (per_cargo if c != "ALL" else total)[name]
                i = j if c != "ALL" else 0
                nan = c == "ALL" and name in ("burden_agent", "burden_base", "delta_burden", "delta_delay_share")
                row[name] = np.nan if nan else p[i]
                row[name + "_lo"] = np.nan if nan else lo[i]
                row[name + "_hi"] = np.nan if nan else hi[i]
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- inequality
INEQ_METRICS = ["gini_vehicle", "jain_cargo_mean"]


def episode_inequality(v, completed_only=False):
    """gini_vehicle: Gini of controllable delay across vehicles in the episode.
    jain_cargo_mean: Jain's index of mean controllable delay across cargo types present."""
    d = v[v.completed == 1] if completed_only else v

    def f(g):
        cm = g.groupby("cargo_type", observed=True).controllable_delay.mean()
        return pd.Series({"gini_vehicle": gini(g.controllable_delay.to_numpy()),
                          "jain_cargo_mean": jain(cm.to_numpy()), "n_groups": len(cm)})

    return d.groupby(EPISODE_KEYS, observed=True).apply(f).reset_index()


def inequality_summary(ei, by, agent, baseline, n_boot):
    a = ei[ei.policy == agent].set_index(PAIR_KEYS)[INEQ_METRICS]
    b = ei[ei.policy == baseline].set_index(PAIR_KEYS)[INEQ_METRICS]
    w = a.join(b, lsuffix="_agent", rsuffix="_base", how="inner").reset_index()
    rows = []
    groups = w.groupby(list(by)) if by else [((), w)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key), n_episodes=len(g))
        for m in INEQ_METRICS:
            for name, x in (("agent", g[m + "_agent"]), ("base", g[m + "_base"]),
                            ("delta", g[m + "_agent"] - g[m + "_base"])):
                row[f"{m}_{name}"], row[f"{m}_{name}_lo"], row[f"{m}_{name}_hi"] = mean_ci(x.to_numpy(), n_boot)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- incomplete
def incomplete_table(v, by):
    g = (v.assign(incomplete=(v.completed == 0).astype(int))
           .groupby(list(by), observed=True)
           .agg(n_vehicles=("vehicle_id", "size"), n_incomplete=("incomplete", "sum")).reset_index())
    g["incomplete_rate"] = g.n_incomplete / g.n_vehicles
    return g


def incomplete_overlap(v, agent, baseline):
    """Per cargo type: failed under agent only / baseline only / both."""
    k = PAIR_KEYS + ["vehicle_id", "cargo_type"]
    w = (v.pivot_table(index=k, columns="policy", values="completed", aggfunc="first", observed=True)
           .reset_index())
    w["status"] = "both_complete"
    w.loc[(w[agent] == 0) & (w[baseline] == 1), "status"] = "agent_only_incomplete"
    w.loc[(w[agent] == 1) & (w[baseline] == 0), "status"] = "baseline_only_incomplete"
    w.loc[(w[agent] == 0) & (w[baseline] == 0), "status"] = "both_incomplete"
    return w.groupby(["cargo_type", "status"], observed=True).size().unstack(fill_value=0).reset_index()


# ----------------------------------------------------------------------------- LaTeX export
CARGO_LABEL = {"passenger": "Passenger", "high_value": "High value", "process": "Process",
               "industrial": "Industrial", "bulk_low": "Bulk low", "ALL": "All"}
POLICY_LABEL = {"rl": "RL", "rule_based": "Rule-based"}
_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def _esc(s):
    return "".join(_TEX_SPECIAL.get(ch, ch) for ch in str(s))


def _num(x, d=2, pct=False):
    """Format a number for LaTeX: proper minus sign, '--' for NaN, optional percent scaling."""
    if x is None or pd.isna(x):
        return "--"
    s = f"{x * (100 if pct else 1):.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return "$-$" + s[1:] if s.startswith("-") else s


def _ci(p, lo, hi, d=2):
    if pd.isna(p):
        return "--"
    return f"{_num(p, d)} [{_num(lo, d)}, {_num(hi, d)}]"


def _cond(t, d):
    return [f"{t:.1f}", f"{d:.1f}"]


def _write_table(path, header, rows, colspec, caption, label):
    """One booktabs table float. Needs \\usepackage{booktabs} and \\usepackage{graphicx}.
    The resizebox only shrinks a table that is wider than \\textwidth; narrow ones keep their size."""
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             rf"\caption{{{caption}}}", rf"\label{{tab:{label}}}",
             r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    lines += header + [r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ctx(agent, baseline, basis, completed_only):
    """Wording shared by all table captions."""
    plab = lambda p: POLICY_LABEL.get(p, _esc(p))
    ctrl = basis == "controllable"
    scope = ("Completed vehicles only." if completed_only else
             "All vehicles are included; for vehicles that did not complete, delay is the delay "
             "accrued by the end of the simulation.")
    return {"agent": agent, "baseline": baseline, "plab": plab, "A": plab(agent), "B": plab(baseline),
            "cl": lambda k: CARGO_LABEL.get(k, _esc(k)),
            "dl": "controllable delay" if ctrl else "delay",
            "cc": "controllable cost" if ctrl else "societal cost",
            "note": scope + r" 95\% intervals are from a bootstrap over episodes "
                            r"(whole episodes are resampled, not vehicles)."}


# Each builder returns (header lines, rows, column spec, caption).
def _t_shares_global(saved, c):
    s = saved["shares_global"]
    rows = []
    for k, p in enumerate([c["agent"], c["baseline"]]):
        if k:
            rows.append("MID")
        g = s[s.policy == p].set_index("cargo_type")
        for i, cg in enumerate(CARGO_ORDER):
            r = g.loc[cg]
            rows.append([c["plab"](p) if i == 0 else "", c["cl"](cg), _num(r.delay_share, 1, True),
                         _ci(r.burden_index, r.burden_index_lo, r.burden_index_hi),
                         _num(r.cost_share, 1, True)])
    header = [r"Policy & Cargo & Delay share (\%) & Burden index [95\% CI] & Cost share (\%) \\"]
    caption = (f"Share of the total {c['dl']} carried by each cargo type, and the burden index: the delay share "
               f"divided by the cargo type's share of all vehicles ($>1$: the cargo type carries more than its "
               f"share of the delay). Cost share is the share of the total {c['cc']}. " + c["note"])
    return header, rows, "llrrr", caption


def _t_burden(saved, c, p):
    sc = saved["shares_by_condition"]
    g = (sc[sc.policy == p]
         .pivot_table(index=["condition_id", "traffic_t", "disturbance_t"], columns="cargo_type",
                      values="burden_index", observed=True).reindex(columns=CARGO_ORDER))
    rows = [_cond(t, d) + [_num(x, 2) for x in r.to_numpy()] for (_, t, d), r in g.iterrows()]
    header = ["Traffic & Disturbance & " + " & ".join(c["cl"](k) for k in CARGO_ORDER) + r" \\"]
    caption = (f"Burden index of {c['dl']} by cargo type and scenario difficulty ({c['plab'](p)}). "
               f"Traffic and disturbance are the evaluation grid levels. " + c["note"])
    return header, rows, "ll" + "r" * len(CARGO_ORDER), caption


def _t_comparison_global(saved, c):
    t = saved["comparison_global"].set_index("cargo_type")
    rows = []
    for k in CARGO_ORDER:
        r = t.loc[k]
        rows.append([c["cl"](k), _num(r.mean_controllable_agent, 0), _num(r.mean_controllable_base, 0),
                     _ci(r.delta_mean_controllable, r.delta_mean_controllable_lo,
                         r.delta_mean_controllable_hi, 0),
                     _num(r.rel_change, 1, True)])
    header = [rf" & \multicolumn{{2}}{{c}}{{Mean {c['dl']} (s)}} & & \\", r"\cmidrule(lr){2-3}",
              rf"Cargo & {c['A']} & {c['B']} & $\Delta$ (s) [95\% CI] & Rel. change (\%) \\"]
    caption = (f"Paired comparison of {c['A']} and {c['B']} on the same vehicles in the same episodes. "
               f"$\\Delta$ is the difference in mean {c['dl']} per vehicle, {c['A']} minus {c['B']} "
               f"(negative: {c['A']} is better); the relative change is $\\Delta$ divided by the "
               f"{c['B']} mean. " + c["note"])
    return header, rows, "lrrrr", caption


def _t_comparison_by_condition(saved, c):
    cc = (saved["comparison_by_condition"]
          .pivot_table(index=["condition_id", "traffic_t", "disturbance_t"], columns="cargo_type",
                       values="delta_mean_controllable").reindex(columns=CARGO_ORDER + ["ALL"]))
    rows = [_cond(t, d) + [_num(x, 0) for x in r.to_numpy()] for (_, t, d), r in cc.iterrows()]
    header = ["Traffic & Disturbance & " + " & ".join(c["cl"](k) for k in CARGO_ORDER + ["ALL"]) + r" \\"]
    caption = (f"Paired difference in mean {c['dl']} per vehicle (s), {c['A']} minus {c['B']}, by scenario "
               f"difficulty. Negative values: {c['A']} is better. " + c["note"])
    return header, rows, "ll" + "r" * (len(CARGO_ORDER) + 1), caption


def _t_inequality_global(saved, c):
    ig = saved["inequality_global"].iloc[0]
    rows = []
    for lab, m in (("Gini, across vehicles", "gini_vehicle"), ("Jain, across cargo types", "jain_cargo_mean")):
        rows.append([lab] + [_ci(ig[f"{m}_{k}"], ig[f"{m}_{k}_lo"], ig[f"{m}_{k}_hi"], 3)
                             for k in ("agent", "base", "delta")])
    header = [rf"Measure & {c['A']} & {c['B']} & $\Delta$ ({c['A']} $-$ {c['B']}) \\"]
    caption = (f"Inequality of {c['dl']}, computed per episode and then averaged. Gini: 0 = equal, larger = "
               f"more unequal. Jain's index: 1 = equal, $1/k$ = one group carries everything ($k=5$ cargo "
               f"types). 95\\% intervals are from a bootstrap over episodes; $\\Delta$ is paired by episode.")
    return header, rows, "lrrr", caption


def _t_inequality_by_condition(saved, c):
    ic = saved["inequality_by_condition"]
    rows = [_cond(r.traffic_t, r.disturbance_t) +
            [_num(r.gini_vehicle_agent, 3), _num(r.gini_vehicle_base, 3),
             _num(r.jain_cargo_mean_agent, 3), _num(r.jain_cargo_mean_base, 3)] for r in ic.itertuples()]
    header = [r" & & \multicolumn{2}{c}{Gini (vehicles)} & \multicolumn{2}{c}{Jain (cargo types)} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              rf"Traffic & Disturbance & {c['A']} & {c['B']} & {c['A']} & {c['B']} \\"]
    caption = (f"Inequality of {c['dl']} by scenario difficulty (mean over episodes). "
               f"Gini: lower is more equal; Jain: higher is more equal.")
    return header, rows, "llrrrr", caption


def _t_incomplete_by_cargo(saved, c):
    ib = saved["incomplete_by_cargo"]
    ga, gb = (ib[ib.policy == p].set_index("cargo_type") for p in (c["agent"], c["baseline"]))
    rows = [[c["cl"](k), f"{int(ga.loc[k].n_vehicles)}", f"{int(ga.loc[k].n_incomplete)}",
             _num(ga.loc[k].incomplete_rate, 1, True), f"{int(gb.loc[k].n_incomplete)}",
             _num(gb.loc[k].incomplete_rate, 1, True)] for k in CARGO_ORDER]
    header = [rf" & & \multicolumn{{2}}{{c}}{{{c['A']}}} & \multicolumn{{2}}{{c}}{{{c['B']}}} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"Cargo & Vehicles & Incomplete & Rate (\%) & Incomplete & Rate (\%) \\"]
    caption = "Vehicles that did not reach their final stop, by cargo type, over all episodes."
    return header, rows, "lrrrrr", caption


def _t_incomplete_overlap(saved, c):
    io = saved["incomplete_overlap"].set_index("cargo_type")
    cols = ["both_complete", "agent_only_incomplete", "baseline_only_incomplete", "both_incomplete"]
    rows = [[c["cl"](k)] + [f"{int(io.loc[k].get(col, 0))}" for col in cols] for k in CARGO_ORDER]
    header = [rf"Cargo & Complete in both & Incomplete, {c['A']} only & Incomplete, {c['B']} only "
              rf"& Incomplete in both \\"]
    caption = "Number of vehicles (same vehicle, same episode) by completion status under the two policies."
    return header, rows, "lrrrr", caption


def _t_incomplete_by_condition(saved, c):
    icc = (saved["incomplete_by_cargo_condition"]
           .groupby(COND + ["policy"])[["n_vehicles", "n_incomplete"]].sum().reset_index())
    rows = []
    for (_, t, d), g in icc.groupby(COND):
        ga, gb = (g[g.policy == p].iloc[0] for p in (c["agent"], c["baseline"]))
        rows.append(_cond(t, d) + [f"{int(ga.n_vehicles)}", _num(ga.n_incomplete / ga.n_vehicles, 1, True),
                                   _num(gb.n_incomplete / gb.n_vehicles, 1, True)])
    header = [rf"Traffic & Disturbance & Vehicles & {c['A']} (\%) & {c['B']} (\%) \\"]
    caption = "Share of vehicles that did not complete, by scenario difficulty."
    return header, rows, "llrrr", caption


# (tex file name, result tables it needs, builder). A tex table is written only if all the
# result tables it needs were requested with --tables.
TEX_TABLES = [
    ("tab_shares_global", ["shares_global"], _t_shares_global),
    ("tab_burden_by_condition_agent", ["shares_by_condition"], lambda s, c: _t_burden(s, c, c["agent"])),
    ("tab_burden_by_condition_baseline", ["shares_by_condition"], lambda s, c: _t_burden(s, c, c["baseline"])),
    ("tab_comparison_global", ["comparison_global"], _t_comparison_global),
    ("tab_comparison_by_condition", ["comparison_by_condition"], _t_comparison_by_condition),
    ("tab_inequality_global", ["inequality_global"], _t_inequality_global),
    ("tab_inequality_by_condition", ["inequality_by_condition"], _t_inequality_by_condition),
    ("tab_incomplete_by_cargo", ["incomplete_by_cargo"], _t_incomplete_by_cargo),
    ("tab_incomplete_overlap", ["incomplete_overlap"], _t_incomplete_overlap),
    ("tab_incomplete_by_condition", ["incomplete_by_cargo_condition"], _t_incomplete_by_condition),
]


def write_tex_tables(saved, tdir, agent, baseline, basis, completed_only):
    """Write the LaTeX tables whose result tables were produced, plus preview.tex that inputs them all.
    In Overleaf: upload the .tex files and use \\input{tab_name} where you want a table."""
    tdir = Path(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    c = _ctx(agent, baseline, basis, completed_only)
    names = []
    for name, needs, build in TEX_TABLES:
        if all(n in saved for n in needs):
            header, rows, colspec, caption = build(saved, c)
            _write_table(tdir / f"{name}.tex", header, rows, colspec, caption, name)
            names.append(name)
    prev = [r"\documentclass{article}", r"\usepackage[margin=2.5cm]{geometry}",
            r"\usepackage{booktabs,graphicx}", r"\begin{document}"]
    prev += [rf"\input{{{n}}}" + "\n" for n in names]
    prev += [r"\end{document}"]
    (tdir / "preview.tex").write_text("\n".join(prev) + "\n", encoding="utf-8")
    return names


# ----------------------------------------------------------------------------- main
ALL_TABLES = ["episode_cargo", "shares_global", "shares_by_condition", "comparison_global",
              "comparison_by_condition", "episode_inequality", "inequality_global",
              "inequality_by_condition", "incomplete_by_cargo", "incomplete_by_cargo_condition",
              "incomplete_by_route", "incomplete_overlap"]
DEFAULT_TABLES = ["shares_global", "comparison_global", "incomplete_overlap"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data-dir", default=".", help="folder containing vehicles.csv")
    ap.add_argument("--vehicles", default=None, help="explicit path to vehicles.csv (overrides --data-dir)")
    ap.add_argument("--out-dir", default="out", help="folder for the output tables (created if missing)")
    ap.add_argument("--tables", nargs="+", default=DEFAULT_TABLES, choices=ALL_TABLES + ["all"],
                    help="which result tables to create (CSV, plus the matching LaTeX table where one exists)")
    ap.add_argument("--agent", default="rl", help="policy label of the RL agent in the CSV")
    ap.add_argument("--baseline", default="rule_based", help="policy label of the baseline in the CSV")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--completed-only", action="store_true",
                    help="leave vehicles that did not complete out of the delay tables "
                         "(default: all vehicles are included)")
    ap.add_argument("--no-clip", action="store_true",
                    help="keep negative controllable delay (delay < unavoidable) instead of clipping to 0")
    ap.add_argument("--delay-basis", choices=["controllable", "raw"], default="controllable",
                    help="controllable = delay_s - unavoidable_delay_s; raw = delay_s as logged (sensitivity check)")
    ap.add_argument("--no-tex", action="store_true", help="skip the LaTeX tables (written to <out-dir>/tex/)")
    ap.add_argument("--quiet", action="store_true", help="do not print the summary")
    a = ap.parse_args()

    path = Path(a.vehicles) if a.vehicles else Path(a.data_dir) / "vehicles.csv"
    if not path.is_file():
        sys.exit(f"Not found: {path}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pols = set(pd.read_csv(path, usecols=["policy"]).policy)
    for p in (a.agent, a.baseline):
        if p not in pols:
            sys.exit(f"Policy '{p}' not in {path} (found {sorted(pols)}); use --agent/--baseline")

    want = set(ALL_TABLES) if "all" in a.tables else set(a.tables)
    co = a.completed_only
    saved = {}

    def save(df, name):
        df.to_csv(out / f"{name}.csv", index=False)
        saved[name] = df
        return df

    v = load_vehicles(path, clip_negative=not a.no_clip, basis=a.delay_basis)

    if want & {"episode_cargo", "shares_global", "shares_by_condition"}:
        ep = episode_cargo_table(v, co)
        if "episode_cargo" in want:
            save(ep, "episode_cargo")
        if "shares_global" in want:
            save(aggregate(ep, [], a.n_boot), "shares_global")
        if "shares_by_condition" in want:
            save(aggregate(ep, COND, a.n_boot), "shares_by_condition")

    if want & {"comparison_global", "comparison_by_condition"}:
        pe = paired_episode_table(v, a.agent, a.baseline, co)
        if "comparison_global" in want:
            save(compare(pe, [], a.n_boot), "comparison_global")
        if "comparison_by_condition" in want:
            save(compare(pe, COND, a.n_boot), "comparison_by_condition")

    if want & {"episode_inequality", "inequality_global", "inequality_by_condition"}:
        ei = episode_inequality(v, co)
        if "episode_inequality" in want:
            save(ei, "episode_inequality")
        if "inequality_global" in want:
            save(inequality_summary(ei, [], a.agent, a.baseline, a.n_boot), "inequality_global")
        if "inequality_by_condition" in want:
            save(inequality_summary(ei, COND, a.agent, a.baseline, a.n_boot), "inequality_by_condition")

    if "incomplete_by_cargo" in want:
        save(incomplete_table(v, ["policy", "cargo_type"]), "incomplete_by_cargo")
    if "incomplete_by_cargo_condition" in want:
        save(incomplete_table(v, ["policy", "cargo_type"] + COND), "incomplete_by_cargo_condition")
    if "incomplete_by_route" in want:
        save(incomplete_table(v, ["policy", "route_id"]), "incomplete_by_route")
    if "incomplete_overlap" in want:
        save(incomplete_overlap(v, a.agent, a.baseline), "incomplete_overlap")

    tex_names = [] if a.no_tex else write_tex_tables(saved, out / "tex", a.agent, a.baseline,
                                                     a.delay_basis, co)

    if not a.quiet:
        pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format)
        print(f"Read {len(v)} rows from {path}; wrote {len(saved)} tables to {out}/"
              + (f" and {len(tex_names)} LaTeX tables to {out / 'tex'}/" if tex_names else ""))
        print(f"delay basis: {a.delay_basis}; vehicles: {'completed only' if co else 'all'}")
        if a.delay_basis == "controllable":
            neg = (v.controllable_delay_raw < 0).mean()
            print(f"delay_s < unavoidable_delay_s: {100 * neg:.2f}% of vehicles "
                  f"({'kept' if a.no_clip else 'set to 0'})")
        if "shares_global" in saved:
            print("\nShare of controllable delay by cargo type, global")
            print(saved["shares_global"][["policy", "cargo_type", "delay_share", "burden_index",
                  "burden_index_lo", "burden_index_hi", "cost_share"]].to_string(index=False))
        if "comparison_global" in saved:
            print("\nComparison agent - baseline (paired, global)")
            print(saved["comparison_global"][["cargo_type", "mean_controllable_agent", "mean_controllable_base",
                  "delta_mean_controllable", "delta_mean_controllable_lo", "delta_mean_controllable_hi",
                  "rel_change"]].to_string(index=False))
        if "inequality_global" in saved:
            print("\nInequality (global)")
            print(saved["inequality_global"].T.to_string(header=False))
        if "incomplete_by_cargo" in saved:
            print("\nIncomplete vehicles by cargo type")
            print(saved["incomplete_by_cargo"].to_string(index=False))
        if "incomplete_overlap" in saved:
            print("\nIncomplete vehicles, overlap between policies")
            print(saved["incomplete_overlap"].to_string(index=False))


if __name__ == "__main__":
    main()