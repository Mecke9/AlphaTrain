"""
eval_final_policies.py

Validation of the FINAL policies of several independent training runs
(Training_data_<seed>/saved_parameters/final.pt) on a FIXED validation set:

  * 9 difficulty levels = (t_traffic, t_disturbance) in {0, 0.25, 0.5} x {0, 0.25, 0.5}
  * n_seeds scenarios per level (default 6), the SAME seeds for every policy
    (paired comparison, so absolute values are directly comparable between runs)

No baseline policy is used. All quantities are ABSOLUTE and CONTROLLABLE:
  controllable_cost    = step-accumulated cost minus refunded (dwell / forced-hold) steps  [SEK]
  controllable_delay_s = step-accumulated delay (sum of _cumulative_delay, read BEFORE
                         apply_full_horizon_penalty overwrites it) minus sum of _excluded_delay  [s]
Delay is plain seconds: unweighted by passenger load or cargo rate, unlike cost.
The unavoidable part (sum of _excluded_cost / _excluded_delay) is only used for the
secondary controllable / unavoidable ratio.

For each family (cost / delay) the script reports mean and spread (std over training
runs) of
  * mean controllable cost / delay per scenario (overall and per level)
  * controllable / unavoidable ratio per level
  * completion ratio
and selects the MEDIAN-performing policy.

Selection rule: each run's score = mean over the 9 levels of the mean controllable
quantity per scenario (family chosen with --select-metric, default cost; lower = better).
Runs are sorted by score and the run at index (n-1)//2 is the median (exact median for an
odd number of runs, lower-middle for an even number).

Results are cached in <out_dir>/results.jsonl, keyed by training seed. A run is
re-evaluated automatically if its final.pt changed (mtime) or its rows are incomplete,
so you can re-run after retraining a single seed. --force re-evaluates everything.
(Rows from an older version that contained baseline data are dropped.)

Usage:
    python -m alphatrain.experiments.eval_final_policies                          # runs 0 1 2 3 4, evaluate + plot
    python -m alphatrain.experiments.eval_final_policies --runs 0 1 2             # subset of runs
    python -m alphatrain.experiments.eval_final_policies --select-metric delay    # choose median by controllable delay
    python -m alphatrain.experiments.eval_final_policies --plot-only              # redraw / re-summarise from cache
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path

import numpy as np
import csv

from alphatrain.paths import OUTPUT_DIR
from alphatrain.config.simulation_config import ExperimentConfig, load_config

T_TRAFFIC = [0.0, 0.25, 0.5]
T_DISTURB = [0.0, 0.25, 0.5]
# Traffic-major ordering: reshape(len(T_TRAFFIC), len(T_DISTURB)) gives a (traffic x disturbance) grid.
LEVELS = list(itertools.product(T_TRAFFIC, T_DISTURB))
EVAL_SEED_BASE = 9_000_000      # disjoint from training (seed*100_000) and gate (3_000_000) seeds


# --------------------------------------------------------------------------- I/O
def read_rows(path: Path):
    if not path.exists():
        return []
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return [r for r in rows if r["run_seed"] >= 0]      # drop legacy baseline rows


def write_rows(path: Path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def _is_num(v) -> bool:
    return isinstance(v, (int, float, bool, np.integer, np.floating))


# --------------------------------------------------------------------------- evaluation
def run_scenarios_full(ctx, cfg, trainer, tt, td, seeds, base_diff, base_dist, stochastic=False):
    """Like train.run_scenarios, but keeps EVERY numeric field of the episode log
    (so delay fields are captured) plus the unavoidable delay from the metrics object."""
    import random
    import torch
    from alphatrain.experiments.evaluate import MAPPOPolicy
    from alphatrain.rl.transition_buffer import RolloutBuffer
    from alphatrain.config.difficulty import interpolate_difficulty, interpolate_disturbance
    from alphatrain.sim.traci_simulation import run_episode

    policy = MAPPOPolicy(trainer, deterministic=False) if stochastic else None

    m = ctx.metrics
    # apply_full_horizon_penalty() overwrites _cumulative_delay for never-departed vehicles,
    # but controllable_cost is never touched by it. To mirror the cost definition, snapshot
    # the step-accumulated delay just before the penalty runs.
    orig_penalty = m.apply_full_horizon_penalty

    def penalty_with_snapshot(*a, **k):
        m._step_delay_pre_penalty = float(sum(m._cumulative_delay.values()))
        return orig_penalty(*a, **k)

    scratch = RolloutBuffer()
    saved = (cfg.difficulty, cfg.disturbance)
    cfg.difficulty = interpolate_difficulty(tt, base_diff)
    cfg.disturbance = interpolate_disturbance(td, base_dist)
    m.apply_full_horizon_penalty = penalty_with_snapshot
    out = []
    try:
        for seed in seeds:
            if stochastic:
                torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            run_episode(ctx, trainer, scratch, cfg, seed, mode="eval", policy=policy)
            e = m.episode_log.pop()
            row = {k: float(v) for k, v in e.items() if _is_num(v) and k != "episode"}
            unav_delay = float(sum(m._excluded_delay.values()))
            row["unavoidable_delay_s"] = unav_delay
            row["controllable_delay_s"] = m._step_delay_pre_penalty - unav_delay
            row["seed"] = seed
            out.append(row)
            scratch.clear()
    finally:
        m.apply_full_horizon_penalty = orig_penalty
        cfg.difficulty, cfg.disturbance = saved
    return out


def final_ckpt_path(run_seed: int) -> Path:
    return OUTPUT_DIR / f"Training_data_{run_seed}" / "saved_parameters" / "final.pt"


def evaluate(cfg: ExperimentConfig, out_dir: Path, runs, n_seeds: int, force: bool, stochastic:bool=False):
    res_path = out_dir / "results.jsonl"
    rows = read_rows(res_path)
    expected = len(LEVELS) * n_seeds

    def is_current(run, mtime):
        rr = [r for r in rows if r["run_seed"] == run]
        return (not force and len(rr) == expected
                and all(r.get("ckpt_mtime") == mtime for r in rr))

    todo = []
    for run in runs:
        p = final_ckpt_path(run)
        if not p.exists():
            print(f"[warn] {p} not found, skipping run {run}")
            continue
        if not is_current(run, p.stat().st_mtime):
            todo.append((run, p))
    if not todo:
        print("Cache is up to date, nothing to evaluate.")
        return

    # Imported here so --plot-only does not need SUMO/torch.
    from alphatrain.sim.traci_simulation import build_episode_context
    from alphatrain.rl import parameter_saver
    from alphatrain.config.difficulty import DifficultyConfig, DisturbanceConfig

    ctx = build_episode_context(cfg)
    base_diff, base_dist = DifficultyConfig(), DisturbanceConfig()

    def level_seeds(li):
        # Independent seed block per level; identical for every policy.
        return [EVAL_SEED_BASE + li * 1000 + k for k in range(n_seeds)]

    for run, path in todo:
        trainer, last_completed = parameter_saver.load(path, device=cfg.ppo.device)
        print(f"[run {run}] final.pt (episode {last_completed})")
        meta = dict(ckpt_episode=int(last_completed), ckpt_mtime=path.stat().st_mtime)
        new_rows = []
        for li, (tt, td) in enumerate(LEVELS):
            res = run_scenarios_full(ctx, cfg, trainer, tt, td, level_seeds(li), base_diff, base_dist, stochastic)
            new_rows += [{**r, **meta, "run_seed": run, "level": li,
                          "t_traffic": tt, "t_disturbance": td} for r in res]
        rows = [r for r in rows if r["run_seed"] != run] + new_rows
        write_rows(res_path, rows)       # write per run so progress survives a crash


# --------------------------------------------------------------------------- analysis
FAMILIES = {
    "cost": dict(label="Cost", unit="SEK",
                 ctrl=lambda r: r["controllable_cost"], unav=lambda r: r["unavoidable_cost"]),
    "delay": dict(label="Delay", unit="s",
                  ctrl=lambda r: r["controllable_delay_s"], unav=lambda r: r["unavoidable_delay_s"]),
}


def aggregate(rows, runs, fam):
    """Per (run, level): mean controllable quantity per scenario, controllable/unavoidable
    ratio (summed over the level's seeds) and mean completion ratio."""
    n_levels = len(LEVELS)
    by = {}
    for r in rows:
        by.setdefault((r["run_seed"], r["level"]), []).append(r)

    shape = (len(runs), n_levels)
    mean_c, cu, done = (np.full(shape, np.nan) for _ in range(3))
    for ri, run in enumerate(runs):
        for li in range(n_levels):
            rs = by.get((run, li), [])
            if not rs:
                continue
            mean_c[ri, li] = np.mean([fam["ctrl"](r) for r in rs])
            u = sum(fam["unav"](r) for r in rs)
            cu[ri, li] = sum(fam["ctrl"](r) for r in rs) / u if abs(u) > 1e-9 else np.nan
            done[ri, li] = np.mean([r["completion_ratio"] for r in rs])
    return dict(mean=mean_c, cu=cu, done=done)


def spread(a, axis=0):
    """Sample std (ddof=1) across runs; 0 if only one run."""
    if a.shape[axis] < 2:
        return np.zeros(a.shape[1 - axis]) if a.ndim == 2 else 0.0
    return np.nanstd(a, axis=axis, ddof=1)


def select_median(scores):
    valid = [i for i, s in enumerate(scores) if not np.isnan(s)]
    order = sorted(valid, key=lambda i: scores[i])
    return order[(len(order) - 1) // 2]


def analyze(rows, select_metric, wanted):
    runs = sorted({r["run_seed"] for r in rows} & set(wanted))
    if not runs:
        return None
    rows = [r for r in rows if r["run_seed"] in runs]
    aggs = {name: aggregate(rows, runs, fam) for name, fam in FAMILIES.items()}
    scores = np.nanmean(aggs[select_metric]["mean"], axis=1)
    return runs, aggs, select_median(scores)


def summarize(out_dir: Path, runs, aggs, sel, select_metric):
    c, d = aggs["cost"], aggs["delay"]
    print("\n" + "=" * 86)
    print(f"Validation over {len(runs)} final policies, {len(LEVELS)} levels "
          f"-- absolute CONTROLLABLE cost / delay per scenario (mean over levels; lower = better)")
    print("=" * 86)
    hdr = (f"{'run':>5} | {'ctrl cost [SEK]':>15} {'c/u':>7} | {'ctrl delay [s]':>14} {'c/u':>7} | "
           f"{'completion':>10}")
    print(hdr)
    print("-" * len(hdr))
    keys = ["cost", "cost_cu", "delay", "delay_cu", "completion"]
    summary = {"runs": runs, "select_metric": select_metric, "per_run": {}, "across_runs": {}}
    for ri, run in enumerate(runs):
        v = dict(cost=float(np.nanmean(c["mean"][ri])), cost_cu=float(np.nanmean(c["cu"][ri])),
                 delay=float(np.nanmean(d["mean"][ri])), delay_cu=float(np.nanmean(d["cu"][ri])),
                 completion=float(np.nanmean(c["done"][ri])))
        summary["per_run"][str(run)] = v
        mark = "  <- median" if ri == sel else ""
        print(f"{run:>5} | {v['cost']:>15.1f} {v['cost_cu']:>7.3f} | {v['delay']:>14.1f} "
              f"{v['delay_cu']:>7.3f} | {v['completion']:>10.3f}{mark}")
    print("-" * len(hdr))
    for k in keys:
        arr = np.array([summary["per_run"][str(r)][k] for r in runs])
        summary["across_runs"][k] = dict(mean=float(arr.mean()),
                                         std=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                                         median=float(np.median(arr)), min=float(arr.min()),
                                         max=float(arr.max()))
    for stat in ["mean", "std", "min", "max"]:
        a = summary["across_runs"]
        print(f"{stat:>5} | {a['cost'][stat]:>15.1f} {a['cost_cu'][stat]:>7.3f} | {a['delay'][stat]:>14.1f} "
              f"{a['delay_cu'][stat]:>7.3f} | {a['completion'][stat]:>10.3f}")
    print(f"\nMedian policy (by controllable {select_metric}): run {runs[sel]}  ->  {final_ckpt_path(runs[sel])}")
    summary["median_run"] = runs[sel]
    summary["median_checkpoint"] = str(final_ckpt_path(runs[sel]))
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_dir / 'summary.json'}")
    write_table(out_dir, runs, summary, sel, select_metric)


def write_table(out_dir: Path, runs, summary, sel, select_metric):
    """Write the final-policy table as a LaTeX tabular body + CSV.
    Rows sorted by the selection metric, so the selected (median) run is the middle row.
    Ranks: 1 = lowest controllable value (best)."""
    pr, ac = summary["per_run"], summary["across_runs"]
    cost = np.array([pr[str(r)]["cost"] for r in runs])
    delay = np.array([pr[str(r)]["delay"] for r in runs])
    comp = np.array([pr[str(r)]["completion"] for r in runs])

    def rank(a):
        return np.argsort(np.argsort(a, kind="stable"), kind="stable") + 1
    r_cost, r_delay = rank(cost), rank(delay)

    key = cost if select_metric == "cost" else delay
    order = np.argsort(key, kind="stable")

    head = ["Run", "Ctrl. cost [SEK]", "Rank", "Ctrl. delay [s]", "Rank", "Completion"]
    body = []
    for i in order:
        cells = [str(runs[i]) + (" (selected)" if i == sel else ""),
                 f"{cost[i]:.1f}", str(r_cost[i]),
                 f"{delay[i]:.1f}", str(r_delay[i]), f"{comp[i]:.3f}"]
        if i == sel:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        body.append(cells)

    pm = lambda k, f: rf"{ac[k]['mean']:{f}} $\pm$ {ac[k]['std']:{f}}"
    mm = lambda k, f: f"{ac[k]['min']:{f}} / {ac[k]['max']:{f}}"
    stats = [
        ["Mean $\\pm$ std", pm("cost", ".1f"), "", pm("delay", ".1f"), "", pm("completion", ".3f")],
        ["Min / max", mm("cost", ".1f"), "", mm("delay", ".1f"), "", mm("completion", ".3f")],
    ]

    lines = [r"\begin{tabular}{lrcrcr}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in body]
    lines += [r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in stats]
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex_path = out_dir / "table_final_policies.tex"
    tex_path.write_text("\n".join(lines) + "\n")

    csv_path = out_dir / "table_final_policies.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "selected", "ctrl_cost_sek", "cost_rank",
                    "ctrl_delay_s", "delay_rank", "completion"])
        for i in order:
            w.writerow([runs[i], int(i == sel), f"{cost[i]:.4f}", r_cost[i],
                        f"{delay[i]:.4f}", r_delay[i], f"{comp[i]:.4f}"])
    print(f"Saved {tex_path}\nSaved {csv_path}")

# --------------------------------------------------------------------------- plotting
def level_labels():
    return [f"T{t:g}\nD{d:g}" for t, d in LEVELS]


def band(ax, x, M, ylabel="", title="", sel=None, runs=None):
    """Per-level mean +/- std across runs, individual runs as faint dots, median run highlighted."""
    mean = np.nanmean(M, axis=0)
    std = spread(M, axis=0)
    for ri in range(M.shape[0]):
        ax.scatter(x, M[ri], s=14, color="grey", alpha=.5, zorder=2)
    if sel is not None:
        ax.plot(x, M[sel], color="C3", lw=1.2, marker="s", ms=4, alpha=.9,
                label=f"median run ({runs[sel]})", zorder=3)
    ax.errorbar(x, mean, yerr=std, fmt="o-", color="C0", capsize=3, lw=1.8,
                label="mean +/- std over runs", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(level_labels(), fontsize=7)
    ax.set(title=title, ylabel=ylabel)
    ax.grid(alpha=.3)


def plot(out_dir: Path, select_metric: str, show: bool, wanted, stochastic=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_rows(out_dir / "results.jsonl")
    res = analyze(rows, select_metric, wanted) if rows else None
    if res is None:
        print("No results to plot/summarise.")
        return
    runs, aggs, sel = res
    n_runs = len(runs)
    x = np.arange(len(LEVELS))
    n_seeds = len({r["seed"] for r in rows if r["level"] == 0 and r["run_seed"] == runs[0]})
    summarize(out_dir, runs, aggs, sel, select_metric)
    nT, nD = len(T_TRAFFIC), len(T_DISTURB)

    for name, fam in FAMILIES.items():
        A = aggs[name]
        L, U = fam["label"], fam["unit"]
        fig, ax = plt.subplots(2, 3, figsize=(19, 10))

        band(ax[0, 0], x, A["mean"], ylabel=U, sel=sel, runs=runs,
             title=f"Mean controllable {L.lower()} per scenario (lower = better)")
        ax[0, 0].legend(fontsize=8)

        band(ax[0, 1], x, A["cu"], ylabel="ratio", sel=sel, runs=runs,
             title=f"Controllable / unavoidable {L.lower()}")

        band(ax[0, 2], x, A["done"], ylabel="share of vehicles completed", sel=sel, runs=runs,
             title="Completion ratio")

        # per-run overall score
        a = ax[1, 0]
        overall = np.nanmean(A["mean"], axis=1)
        colors = ["C3" if i == sel else "C0" for i in range(n_runs)]
        a.bar(range(n_runs), overall, color=colors, alpha=.85)
        m = np.nanmean(overall)
        s = np.nanstd(overall, ddof=1) if n_runs > 1 else 0.0
        a.axhline(m, color="k", lw=1.5, label=f"mean {m:.1f}")
        a.axhspan(m - s, m + s, color="k", alpha=.12, label=f"+/- std {s:.1f}")
        a.set_xticks(range(n_runs)); a.set_xticklabels([f"run {r}" for r in runs])
        a.set(title=f"Overall controllable {L.lower()} per final policy (red = median)", ylabel=U)
        a.legend(fontsize=8); a.grid(alpha=.3, axis="y")

        # heatmap of mean over runs on the traffic x disturbance grid
        a = ax[1, 1]
        grid = np.nanmean(A["mean"], axis=0).reshape(nT, nD)
        im = a.imshow(grid, cmap="RdYlGn_r", origin="lower")
        for i in range(nT):
            for j in range(nD):
                a.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=10)
        a.set_xticks(range(nD)); a.set_xticklabels([f"{dd:g}" for dd in T_DISTURB])
        a.set_yticks(range(nT)); a.set_yticklabels([f"{t:g}" for t in T_TRAFFIC])
        a.set(title=f"Mean controllable {L.lower()} over runs [{U}]", xlabel="t_disturbance",
              ylabel="t_traffic")
        fig.colorbar(im, ax=a, fraction=.046)

        # spread across runs per level
        a = ax[1, 2]
        a.bar(x, spread(A["mean"], axis=0), color="C0", alpha=.85)
        a.set_xticks(x); a.set_xticklabels(level_labels(), fontsize=7)
        a.set(title=f"Std of controllable {L.lower()} across runs, per level", ylabel=U)
        a.grid(alpha=.3, axis="y")

        fig.suptitle(f"Controllable {L.lower()}: final policies of {n_runs} training runs on fixed "
                     f"validation scenarios ({len(LEVELS)} levels x {n_seeds} seeds, {'stochastic' if stochastic else 'greedy'} policy)",
                     fontsize=13)
        fig.tight_layout()
        out = out_dir / f"validation_{name}.png"
        fig.savefig(out, dpi=150)
        print(f"Saved {out}")

    # cost vs delay consistency
    c, d = aggs["cost"], aggs["delay"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    a = ax[0]
    co, do = np.nanmean(c["mean"], axis=1), np.nanmean(d["mean"], axis=1)
    for i, r in enumerate(runs):
        a.scatter(co[i], do[i], s=80 if i == sel else 45, color="C3" if i == sel else "C0", zorder=3)
        a.annotate(str(r), (co[i], do[i]), textcoords="offset points", xytext=(5, 5))
    a.set(title="Per-run overall controllable cost vs delay (red = median)",
          xlabel="controllable cost [SEK]", ylabel="controllable delay [s]")
    a.grid(alpha=.3)

    a = ax[1]
    for arr, lab, col in ((c["mean"], "cost", "C0"), (d["mean"], "delay", "C1")):
        cv = spread(arr, axis=0) / np.abs(np.nanmean(arr, axis=0))
        a.plot(x, cv, "o-", color=col, label=lab)
    a.set_xticks(x); a.set_xticklabels(level_labels(), fontsize=7)
    a.set(title="Coefficient of variation across runs, per level", ylabel="std / mean")
    a.legend(); a.grid(alpha=.3)

    fig.suptitle("Cost vs delay: is the learned behaviour consistent across weightings?", fontsize=13)
    fig.tight_layout()
    out = out_dir / "validation_cost_vs_delay.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

    if show:
        plt.show()


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--runs", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="Training seeds (folders Training_data_<seed>)")
    ap.add_argument("--n-seeds", type=int, default=6, help="Scenarios per difficulty level")
    ap.add_argument("--select-metric", choices=["cost", "delay"], default="cost",
                    help="Family whose overall mean controllable value defines the median policy")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "eval_validation")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--force", action="store_true", help="Re-evaluate everything, ignoring the cache")
    ap.add_argument("--stochastic", action="store_true", help="Sample RL actions from the masked policy instead of argmax.")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        cfg = load_config(args.config) if args.config is not None else ExperimentConfig()
        # Keep all scratch files local so this can run next to live training.
        cfg.paths.vehicles_episode_file = str(out_dir / "vehicles_episode.rou.xml")
        cfg.paths.training_log_csv = str(out_dir / "eval_scratch_log.csv")
        evaluate(cfg, out_dir, args.runs, args.n_seeds, args.force, args.stochastic)
    plot(out_dir, args.select_metric, show=not args.no_show, wanted=args.runs, stochastic=args.stochastic)