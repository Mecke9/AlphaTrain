"""
evaluate.py

Scenario-grid evaluation: no training, only execution and logging, written to
its own tree so it never mixes with the training logs.

    python -m alphatrain.experiments.evaluate --policies rl --checkpoint outputs/Training_data_3/final.pt
    python -m alphatrain.experiments.evaluate --policies safety rule_based            # no checkpoint needed
    python -m alphatrain.experiments.evaluate --scenarios dwell_only all_mixed --levels trains_mid
    python -m alphatrain.experiments.evaluate --checkpoint ck.pt --disturbance-strength 1.0

Folder tree (default Evaluation_data/):

    <disturbance scenario>/<train-count level>/
        safety.csv       pure safety logic  (greedy: PROCEED if legal, else STOP)
        rl.csv           MAPPO checkpoint   (argmax over masked logits)
        rule_based.csv   rule_cost dispatcher

Each csv has one row per episode (default 100). All three policies, in a given
leaf, see the same seeds, so rows are paired. Seeds come from GRID_SEED_BASE,
which does not overlap the regression-check seeds used in train.py.

Design dimensions are the tables below (DISTURBANCE_SCENARIOS, TRAIN_LEVELS)
plus --disturbance-strength (t used for interpolate_disturbance; 0.5 = moderate).
Existing complete csvs are skipped on re-run unless --overwrite is given.


python -m alphatrain.experiments.evaluate --scenarios all_mixed --levels trains_mid --checkpoint saved_parameters/final.pt
python -m alphatrain.experiments.evaluate --checkpoint saved_parameters/final.pt
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

import torch

from alphatrain.paths import OUTPUT_DIR
from alphatrain.config.simulation_config import ExperimentConfig, load_config, save_config
from alphatrain.rl.transition_buffer import RolloutBuffer
from alphatrain.rl import parameter_saver
from alphatrain.actions.actions import Action, select_RL_action, sample_RL_action
from alphatrain.sim.traci_simulation import build_episode_context, run_episode
from alphatrain.config.difficulty import DifficultyConfig, DisturbanceConfig, interpolate_difficulty, interpolate_disturbance
from alphatrain.baselines.rule_based_policy import make_policy

import random
from collections import Counter
import numpy as np

GRID_SEED_BASE = 2_000_000  # train.EVAL_SEED_BASE is 1_000_000; keep the ranges apart

# ---- design dimension 1: disturbance type ---------------------------------
# Each entry overrides the interpolated DisturbanceConfig. Dwell-time
# disturbance is assumed to be always on (it is not a DisturbanceConfig field);
# forced stops = stop_fraction, infrastructure = max_infra_per_branch.
# ASSUMPTION: "all_mixed" = forced stops + infra + permanent closures.
DISTURBANCE_SCENARIOS = {
    "dwell_only":           dict(stop_fraction=None, infra=False, permanent=False),
    "dwell_infra":          dict(stop_fraction=None, infra=True,  permanent=False),
    "dwell_permanent_infra": dict(stop_fraction=None, infra=True,  permanent=True),
    "dwell_forced_stop":    dict(stop_fraction="on", infra=False, permanent=False),
    "all_mixed":            dict(stop_fraction="on", infra=True,  permanent=True),
}

# ---- design dimension 2: train-count level (t for interpolate_difficulty) --
TRAIN_LEVELS = {"trains_low": 0.0, "trains_mid": 0.5, "trains_high": 1.0}

# ---- policies: file name -> policy key ------------------------------------
POLICY_FILES = {"safety": "greedy", "rl": "mappo", "rule_based": "rule_cost"}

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


class MAPPOPolicy:
    """Loaded MAPPOTrainer behind the same decide() interface as the rule-based
    policies. Argmax over masked logits unless stochastic."""

    def __init__(self, trainer, deterministic: bool = True):
        self.trainer = trainer
        self.deterministic = deterministic

    def decide(self, vid, obs, obs_vec, mask, conflicts) -> Action:
        with torch.no_grad():
            logits = self.trainer.act_logits(obs_vec)
        if self.deterministic:
            return Action(select_RL_action(logits, obs["action_mask"]))
        idx, _ = sample_RL_action(logits, obs["action_mask"])
        return Action(idx)


def build_disturbance(scenario: dict, strength: float, base: DisturbanceConfig) -> DisturbanceConfig:
    d = interpolate_disturbance(strength, base)
    overrides = {"permanent": scenario["permanent"]}
    if scenario["stop_fraction"] is None:
        overrides["stop_fraction"] = 0.0
    if not scenario["infra"]:
        overrides["max_infra_per_branch"] = 0
    return replace(d, **overrides)


def _complete(path: Path, n: int) -> bool:
    if not path.exists():
        return False
    with open(path, newline="") as f:
        return sum(1 for _ in csv.DictReader(f)) >= n


def run_leaf_file(ctx, cfg, policy, path: Path, label: str, seeds, difficulty, disturbance, scratch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg.difficulty = difficulty
    cfg.disturbance = disturbance
    writer = None
    with open(path, "w", newline="") as f:
        for k, seed in enumerate(seeds):
            scenario, level = path.parent.parent.name, path.parent.name
            print(f"\n===== scenario={scenario} | level={level} | policy={label} =====")
            policy.reset()
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            run_episode(ctx, None, scratch, cfg, seed, mode="eval", policy=policy)
            scratch.clear()
            entry = ctx.metrics.episode_log.pop()
            counts = {f"n_chosen_{a.name}": policy.chosen[a.name] for a in Action}
            counts.update({f"n_offered_{a.name}": policy.offered[a.name] for a in Action})
            row = {"policy": label, "episode": k, "seed": seed, **entry}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction="ignore")
                writer.writeheader()
            writer.writerow(row)
            f.flush()  # a crash keeps everything finished so far
    print(f"  wrote {len(seeds)} rows -> {path}")


def evaluate(cfg: ExperimentConfig, out_root: Path, scenarios, levels, policies, checkpoint: Optional[Path],
             episodes: int, strength: float, stochastic: bool, overwrite: bool) -> None:
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- build the policies once ---------------------------------------
    built = {}
    last_completed = None
    for fname in policies:
        if fname == "rl":
            if checkpoint is None:
                print("[evaluate] no --checkpoint given; skipping rl.csv")
                continue
            trainer, last_completed = parameter_saver.load(str(checkpoint), device=cfg.ppo.device)
            built[fname] = CountingPolicy(MAPPOPolicy(trainer, deterministic=not stochastic))
        else:
            built[fname] = CountingPolicy(make_policy(POLICY_FILES[fname]))

    # Own scratch route file, so this never collides with a running training job.
    cfg.paths.vehicles_episode_file = str(out_root / "_vehicles_episode.rou.xml")
    save_config(out_root / "config.yaml", cfg)

    ctx = build_episode_context(cfg)
    scratch = RolloutBuffer()  # run_episode still emits transitions; they are discarded
    base_diff, base_dist = DifficultyConfig(), DisturbanceConfig()

    all_scn = list(DISTURBANCE_SCENARIOS)
    all_lvl = list(TRAIN_LEVELS)
    for si, sname in enumerate(all_scn):
        if sname not in scenarios:
            continue
        disturbance = build_disturbance(DISTURBANCE_SCENARIOS[sname], strength, base_dist)
        for li, lname in enumerate(all_lvl):
            if lname not in levels:
                continue
            difficulty = interpolate_difficulty(TRAIN_LEVELS[lname], base_diff)
            seed0 = GRID_SEED_BASE + si * 10_000 + li * 1_000
            seeds = [seed0 + k for k in range(episodes)]
            print(f"[evaluate] {sname}/{lname}")
            for fname, policy in built.items():
                path = out_root / sname / lname / f"{fname}.csv"
                if _complete(path, episodes) and not overwrite:
                    print(f"  {path.name} complete, skipping")
                    continue
                run_leaf_file(ctx, cfg, policy, path, fname, seeds, difficulty, disturbance, scratch)

    with open(out_root / "run_info.json", "w") as f:
        json.dump({
            "scenarios": {k: v for k, v in DISTURBANCE_SCENARIOS.items() if k in scenarios},
            "train_levels": {k: v for k, v in TRAIN_LEVELS.items() if k in levels},
            "policies": {k: POLICY_FILES[k] for k in built},
            "checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_episode": last_completed,
            "rl_deterministic": not stochastic,
            "disturbance_strength_t": strength,
            "episodes": episodes,
            "grid_seed_base": GRID_SEED_BASE,
        }, f, indent=2)
    print(f"results in {out_root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Scenario-grid evaluation (no training).")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint .pt for rl.csv.")
    ap.add_argument("--config", type=Path, default=None, help="YAML ExperimentConfig. Omit for defaults.")
    ap.add_argument("--out-root", type=Path, default=OUTPUT_DIR / "Evaluation_data")
    ap.add_argument("--policies", nargs="+", choices=list(POLICY_FILES), default=list(POLICY_FILES))
    ap.add_argument("--scenarios", nargs="+", choices=list(DISTURBANCE_SCENARIOS), default=list(DISTURBANCE_SCENARIOS))
    ap.add_argument("--levels", nargs="+", choices=list(TRAIN_LEVELS), default=list(TRAIN_LEVELS))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--disturbance-strength", type=float, default=0.5,
                    help="t for interpolate_disturbance (0.5 = moderate).")
    ap.add_argument("--stochastic", action="store_true", help="Sample RL actions instead of argmax.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config is not None else ExperimentConfig()
    evaluate(cfg, args.out_root, set(args.scenarios), set(args.levels), args.policies, args.checkpoint,
             args.episodes, args.disturbance_strength, args.stochastic, args.overwrite)