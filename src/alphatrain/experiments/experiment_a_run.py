"""
experiment_a_run.py
===================
Experiment A data generation: 9 (traffic t, disturbance t) conditions x 100 seeds,
MAPPO policy (argmax or sample) vs rule-based dispatcher (rule_cost) on identical scenarios,
with per-episode wall-clock runtime.

    python -m alphatrain.experiments.experiment_a_run                            # outputs/Training_data_1/saved_parameters/final.pt
    python -m alphatrain.experiments.experiment_a_run --train-seed 2             # outputs/Training_data_2/saved_parameters/final.pt
    python -m alphatrain.experiments.experiment_a_run --checkpoint path/to/episode_3000.pt
    python -m alphatrain.experiments.experiment_a_run --episodes 3 --out-dir outputs/Experiment_A_smoke   # smoke test

Output (default Experiment_A/):
    episodes.csv    one row per (condition, seed, policy), flushed after every episode
    vehicles.csv
    run_info.json   hardware/software info, seeds, checkpoint, metric definitions
    config.yaml     ExperimentConfig used

The run is resumable: re-running skips (condition, seed, policy) rows already in episodes.csv.
Visualisation / statistics live in experiment_a_analyze.py.

Design notes
------------
* Scenario = (traffic t, disturbance t) -> interpolate_difficulty / interpolate_disturbance,
  exactly as in train.run_scenarios (the gate evaluation). permanent closures are forced off.
  The per-episode vtype-mix jitter (difficulty.sample_difficulty) is NOT applied by default,
  matching the gate; --jitter-vtype applies it (seeded by the scenario seed, same for both policies).
* Seed for condition c, episode k:  SEED_BASE + c * SEED_STRIDE + k   (5_000_000 + 900*c + k).
  run_episode(mode="eval") uses the seed directly as the scenario seed.
* Runtime = perf_counter around one full run_episode() call (schedule generation, TraCI start,
  the whole simulation, metrics). Checkpoint loading, build_episode_context() and logging are outside.
  No warm-up episode. Within each seed the two policies alternate in which runs first.
* The RL policy is run through MAPPOPolicy (evaluate.py) so run_episode does not also call the critic.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import importlib.metadata as md
import itertools
import json
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from alphatrain.paths import OUTPUT_DIR
from alphatrain.config.simulation_config import ExperimentConfig, load_config, save_config
from alphatrain.rl.transition_buffer import RolloutBuffer
from alphatrain.rl import parameter_saver
from alphatrain.sim.traci_simulation import build_episode_context, run_episode
from alphatrain.config.difficulty import (
    DifficultyConfig, DisturbanceConfig,
    interpolate_difficulty, interpolate_disturbance, sample_difficulty,
)
from alphatrain.baselines.rule_based_policy import make_policy
from alphatrain.experiments.evaluate import MAPPOPolicy

from collections import Counter
from alphatrain.actions.actions import Action

LEVELS = (0.0, 0.5, 1.0)
CONDITIONS = list(itertools.product(LEVELS, LEVELS))   # (traffic_t, disturbance_t), traffic outer
SEED_BASE = 5_000_000
SEED_STRIDE = 900
POLICIES = ("rl", "rule_based")

COLUMNS = [
    "condition_id", "traffic_t", "disturbance_t", "seed", "policy", "order_in_pair",
    "runtime_s",
    "n_vehicles", "n_completed", "completion_rate", "n_conflicts",
    "controllable_cost", "uncontrollable_cost", "total_cost_step",
    "total_cost_actual", "excess_cost_actual",
    "total_delay_s", "uncontrollable_delay_s", "controllable_delay_s",
    "cost_per_vehicle", "cost_per_conflict",
    "n_vehicle_stop_disturbances", "n_infra_block_disturbances",
    "extras_json",
]

VEHICLE_COLUMNS = [
    "condition_id", "traffic_t", "disturbance_t", "seed", "policy",
    "vehicle_id", "route_id", "vehicle_type", "cargo_type", "load",
    "cost_rate", "delay_s", "societal_cost",
    "unavoidable_delay_s", "unavoidable_cost", "completed",
]

# Keys run_episode / log_episode always put in the episode entry; anything else numeric
# (e.g. the feasibility_report fields) is stored in extras_json.
KNOWN_ENTRY_KEYS = {
    "label", "episode", "vehicles", "unavoidable_per_vehicle", "total_delay", "total_cost",
    "unavoidable_delay", "unavoidable_cost", "completion_ratio", "n_vehicles",
    "vehicle_invariant_cost", "cost_fraction", "n_vehicle_stop_disturbances",
    "n_infra_block_disturbances", "n_unique_conflicts", "controllable_cost",
}

# Seed ranges already used elsewhere (visible in train.py / evaluate.py).
KNOWN_SEED_RANGES = {
    "regression check (EVAL_SEED_BASE)": (1_000_000, 1_100_000),
    "evaluate.py grid (GRID_SEED_BASE)": (2_000_000, 2_100_000),
}

COLUMNS += [f"n_chosen_{a.name}" for a in Action] + [f"n_offered_{a.name}" for a in Action]
class CountingPolicy:
    """Wraps a policy and counts offered / chosen actions per episode."""
    def __init__(self, inner):
        self.inner = inner
        self.reset()

    def reset(self):
        self.chosen, self.offered = Counter(), Counter()

    def decide(self, vid, obs, obs_vec, mask, conflicts):
        a = self.inner.decide(vid, obs, obs_vec, mask, conflicts)
        for act in Action:
            if mask[int(act)]:
                self.offered[act.name] += 1
        self.chosen[a.name] += 1
        return a
# ---------------------------------------------------------------------------
# Environment info
# ---------------------------------------------------------------------------
def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _sumo_version() -> str:
    try:
        out = subprocess.run(["sumo", "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "unknown"


def hardware_info(device: str) -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "policy_device": device,
        "sumo": _sumo_version(),
        "traci": _pkg_version("traci"),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def check_seed_ranges(seed_base: int, stride: int, episodes: int) -> None:
    lo = seed_base
    hi = seed_base + (len(CONDITIONS) - 1) * stride + episodes - 1
    if episodes > stride:
        raise ValueError(f"--episodes ({episodes}) exceeds --seed-stride ({stride}): condition seed blocks would overlap")
    for name, (a, b) in KNOWN_SEED_RANGES.items():
        if lo <= b and a <= hi:
            raise ValueError(f"seed range [{lo}, {hi}] overlaps {name} [{a}, {b}]")
    print(f"[seeds] using [{lo}, {hi}]. Training uses train_seed*100_000 + episode "
          f"(disjoint as long as train seeds < {lo // 100_000}). Gate seeds not checked (frontier_gate.py not visible).")


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((int(r["condition_id"]), int(r["seed"]), r["policy"]))
    return done


def build_row(entry: dict, cid: int, tt: float, td: float, seed: int, pname: str,
              order_in_pair: int, runtime: float) -> dict:
    n_veh = int(entry["n_vehicles"])
    n_completed = sum(int(v[7]) for v in entry["vehicles"].values())   # v[7] = completed flag
    ctrl = float(entry["controllable_cost"])
    unctrl = float(entry["unavoidable_cost"])
    total_actual = float(entry["total_cost"])
    total_delay = float(entry["total_delay"])
    unavoid_delay = float(entry["unavoidable_delay"])
    n_conf = int(entry["n_unique_conflicts"])
    extras = {k: float(v) for k, v in entry.items()
              if k not in KNOWN_ENTRY_KEYS and isinstance(v, (int, float, np.integer, np.floating))}
    return {
        "condition_id": cid, "traffic_t": tt, "disturbance_t": td, "seed": seed,
        "policy": pname, "order_in_pair": order_in_pair,
        "runtime_s": runtime,
        "n_vehicles": n_veh, "n_completed": n_completed,
        "completion_rate": float(entry["completion_ratio"]), "n_conflicts": n_conf,
        "controllable_cost": ctrl, "uncontrollable_cost": unctrl,
        "total_cost_step": ctrl + unctrl,
        "total_cost_actual": total_actual, "excess_cost_actual": total_actual - unctrl,
        "total_delay_s": total_delay, "uncontrollable_delay_s": unavoid_delay,
        "controllable_delay_s": max(0.0, total_delay - unavoid_delay),
        "cost_per_vehicle": ctrl / n_veh if n_veh else float("nan"),
        "cost_per_conflict": ctrl / n_conf if n_conf else float("nan"),
        "n_vehicle_stop_disturbances": int(entry["n_vehicle_stop_disturbances"]),
        "n_infra_block_disturbances": int(entry["n_infra_block_disturbances"]),
        "extras_json": json.dumps(extras),
    }


def build_vehicle_rows(entry: dict, cid: int, tt: float, td: float, seed: int, pname: str) -> list[dict]:
    """One row per vehicle, from the episode_log entry (same data metrics.write_csv would write)."""
    unavoid = entry["unavoidable_per_vehicle"]     # only disturbed vehicles are present
    rows = []
    for vid, (delay, cost, route_id, vtype_id, cargo_type, load, cost_rate, completed) in entry["vehicles"].items():
        u_delay, u_cost = unavoid.get(vid, (0, 0.0))
        rows.append({
            "condition_id": cid, "traffic_t": tt, "disturbance_t": td, "seed": seed, "policy": pname,
            "vehicle_id": vid, "route_id": route_id, "vehicle_type": vtype_id,
            "cargo_type": cargo_type or "", "load": load, "cost_rate": cost_rate,
            "delay_s": delay, "societal_cost": cost,
            "unavoidable_delay_s": u_delay, "unavoidable_cost": u_cost,
            "completed": completed,
        })
    return rows


def prune_orphan_vehicle_rows(path: Path, done: set) -> None:
    """Drop vehicle rows whose episode never made it into episodes.csv (crash between the two writes)."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    keep = [r for r in rows if (int(r["condition_id"]), int(r["seed"]), r["policy"]) in done]
    if len(keep) != len(rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=VEHICLE_COLUMNS)
            w.writeheader()
            w.writerows(keep)
        print(f"[run] pruned {len(rows) - len(keep)} orphan vehicle rows")

def run_timed(ctx, cfg, policy, seed: int, scratch: RolloutBuffer, quiet: bool):
    """One full episode, timed. Returns (runtime_s, entry)."""
    gc.collect()   # outside the timed region
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    policy.reset()
    sink = open(os.devnull, "w") if quiet else None
    try:
        with (contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext()):
            t0 = time.perf_counter()
            run_episode(ctx, None, scratch, cfg, seed, mode="eval", policy=policy)
            runtime = time.perf_counter() - t0
    finally:
        if sink is not None:
            sink.close()
    entry = ctx.metrics.episode_log.pop()
    scratch.clear()
    return runtime, entry


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment A: 9-condition scalability + runtime (data generation).")
    ap.add_argument("--train-seed", type=int, default=1, help="Selects Training_data_<seed>/saved_parameters/final.pt.")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Explicit checkpoint; overrides --train-seed.")
    ap.add_argument("--config", type=Path, default=None, help="YAML ExperimentConfig. Omit for defaults.")
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "Experiment_A")
    ap.add_argument("--episodes", type=int, default=100, help="Seeds per condition.")
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--seed-stride", type=int, default=SEED_STRIDE)
    ap.add_argument("--jitter-vtype", action="store_true", help="Apply sample_difficulty vtype jitter (off = same as gate).")
    ap.add_argument("--keep-stdout", action="store_true", help="Do not silence run_episode prints while timing.")
    ap.add_argument("--stochastic", action="store_true", help="Sample RL actions from the masked policy instead of argmax.")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config is not None else ExperimentConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    check_seed_ranges(args.seed_base, args.seed_stride, args.episodes)

    ckpt = args.checkpoint or (OUTPUT_DIR / f"Training_data_{args.train_seed}" / "saved_parameters" / "final.pt")
    if not Path(ckpt).exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    # Own scratch route file so this never collides with a training job.
    cfg.paths.vehicles_episode_file = str(args.out_dir / "_vehicles_episode.rou.xml")
    save_config(args.out_dir / "config.yaml", cfg)

    # ---- everything below up to the loop is untimed -------------------------
    trainer, ckpt_episode = parameter_saver.load(str(ckpt), device=cfg.ppo.device)
    trainer.model.eval()
    policies = {
        "rl": CountingPolicy(MAPPOPolicy(trainer, deterministic=not args.stochastic)),     
        "rule_based": CountingPolicy(make_policy("rule_cost")),
    }
    ctx = build_episode_context(cfg)
    scratch = RolloutBuffer()
    base_diff, base_dist = DifficultyConfig(), DisturbanceConfig()

    with open(args.out_dir / "run_info.json", "w") as f:
        json.dump({
            "started": datetime.now().isoformat(timespec="seconds"),
            "hardware_software": hardware_info(cfg.ppo.device),
            "checkpoint": str(ckpt), "checkpoint_episode": ckpt_episode,
            "conditions_traffic_disturbance": CONDITIONS,
            "episodes_per_condition": args.episodes,
            "seed_base": args.seed_base, "seed_stride": args.seed_stride,
            "seed_rule": "seed = seed_base + condition_id * seed_stride + k",
            "permanent_closures": False,
            "vtype_jitter": args.jitter_vtype,
            "baseline": "rule_based_policy.make_policy('rule_cost')",
            "timing": "perf_counter around one full run_episode() call; no warm-up episode; "
                      "excludes checkpoint loading, build_episode_context and logging; "
                      "policy order alternates by seed parity (order_in_pair)",
            "cost_definitions": {
                "controllable_cost": "episode_log['controllable_cost'] = global cumulative step cost minus refunded dwell/forced-hold cost (the gate's metric)",
                "uncontrollable_cost": "episode_log['unavoidable_cost'] (refunded dwell/forced-hold cost)",
                "total_cost_actual": "episode_log['total_cost'] (final-timetable cost incl. full-horizon penalty)",
                "controllable_delay_s": "max(0, total_delay - unavoidable_delay); approximation, bases differ slightly",
            },
            "rl_stochastic": not args.stochastic,
        }, f, indent=2)

    csv_path = args.out_dir / "episodes.csv"
    veh_path = args.out_dir / "vehicles.csv"
    done = load_done(csv_path)
    prune_orphan_vehicle_rows(veh_path, done)

    total = len(CONDITIONS) * args.episodes * len(POLICIES)
    print(f"[run] {len(done)}/{total} rows already present; checkpoint={ckpt} (episode {ckpt_episode})")

    new_file = not csv_path.exists()
    new_veh_file = not veh_path.exists()
    with open(csv_path, "a", newline="") as f, open(veh_path, "a", newline="") as fv:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        vwriter = csv.DictWriter(fv, fieldnames=VEHICLE_COLUMNS)
        if new_file:
            writer.writeheader()
        if new_veh_file:
            vwriter.writeheader()
        for cid, (tt, td) in enumerate(CONDITIONS):
            seed0 = args.seed_base + cid * args.seed_stride
            diff_cfg = interpolate_difficulty(tt, base_diff)
            cfg.disturbance = replace(interpolate_disturbance(td, base_dist), permanent=False)
            for k in range(args.episodes):
                seed = seed0 + k
                cfg.difficulty = (sample_difficulty(diff_cfg, random.Random(seed))
                                  if args.jitter_vtype else diff_cfg)
                order = POLICIES if k % 2 == 0 else POLICIES[::-1]
                for pos, pname in enumerate(order, start=1):
                    if (cid, seed, pname) in done:
                        continue
                    runtime, entry = run_timed(ctx, cfg, policies[pname], seed, scratch, quiet=not args.keep_stdout)
                    row = build_row(entry, cid, tt, td, seed, pname, pos, runtime)
                    cnt = policies[pname]
                    for a in Action:
                        row[f"n_chosen_{a.name}"] = cnt.chosen[a.name]
                        row[f"n_offered_{a.name}"] = cnt.offered[a.name]
                    vwriter.writerows(build_vehicle_rows(entry, cid, tt, td, seed, pname))
                    fv.flush()
                    writer.writerow(row)
                    f.flush()
                    done.add((cid, seed, pname))
                    print(f"[{len(done)}/{total}] cond {cid} (T={tt:g}, D={td:g}) seed {seed} {pname:<10} "
                          f"{runtime:6.1f}s  veh={row['n_vehicles']}  ctrl_cost={row['controllable_cost']:.0f}  "
                          f"compl={row['completion_rate']:.2f}")
    print(f"[run] done -> {csv_path}")


if __name__ == "__main__":
    main()