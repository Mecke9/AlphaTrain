"""
train.py

Owns everything episode-invariant (static data, route times, block/zone
maps, the MAPPOTrainer instance, the shared RolloutBuffer) and the outer
episode loop. Delegates one episode's TraCI rollout to
traci_simulation.run_episode(), which only fills the buffer -- it never
clears it or calls trainer.update() itself.

A PPO update fires once the buffer holds at least
cfg.ppo.min_transitions_per_update transitions, which may take more than
one episode -- NOT on every episode boundary. This is why
transition_buffer.py keys trajectories by (episode, vid) rather than bare
vid: schedule_generator only guarantees vid uniqueness within one episode,
and the buffer can now legitimately hold transitions from several
episodes at once.

Depends on traci_simulation.py exposing:

    build_episode_context(cfg: ExperimentConfig) -> EpisodeContext
        One-time setup: static_data, route_times, edge_to_block,
        block_to_zone, n_zones, etc. -- everything currently computed once
        before the episode loop in traci_simulation.main().

    run_episode(ctx: EpisodeContext, trainer: MAPPOTrainer,
                buffer: RolloutBuffer, cfg: ExperimentConfig,
                episode: int) -> None
        Runs one episode's TraCI simulation, appending closed Transitions
        into `buffer` via the existing option-open/close logic. Does not
        clear the buffer or call trainer.update().

That split hasn't been made yet -- traci_simulation.py's main() currently
does both in one function. This file is written against the interface it
needs once that refactor happens.

Run for training: python -m alphatrain.experiments.train --seed 1 
Run for plotting: watch -n 300 python -m alphatrain.analysis.plots.plot_training_log outputs/Training_data_1/training_log.csv --out outputs/plots/latest_seed1.png --no-show --rolling 20
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch

from alphatrain.paths import OUTPUT_DIR
from alphatrain.config.simulation_config import ExperimentConfig, load_config
from alphatrain.rl.mappo_trainer import MAPPOTrainer
from alphatrain.rl.transition_buffer import RolloutBuffer
from alphatrain.rl import parameter_saver
from alphatrain.rl.training_logger import (
    append_training_log_row, training_log_row, format_action_mix, format_ppo_stats,
)
from alphatrain.sim.traci_simulation import build_episode_context, run_episode
from alphatrain.sim.helper_functions import _trim_csv_rows
import random

from alphatrain.config.difficulty import (
    DifficultyConfig, DisturbanceConfig, sample_difficulty,
    interpolate_difficulty, interpolate_disturbance,
)
from alphatrain.config.curriculum_sampler import CurriculumConfig, sample_t


def train(cfg: ExperimentConfig) -> None:
    ctx = build_episode_context(cfg)
    curriculum_cfg = cfg.curriculum
    random.seed(cfg.run.seed); np.random.seed(cfg.run.seed); torch.manual_seed(cfg.run.seed)

    trainer = MAPPOTrainer(n_zones=ctx.n_zones, cfg=cfg.ppo)
    buffer = RolloutBuffer()

    base_difficulty  = DifficultyConfig()
    base_disturbance = DisturbanceConfig()

    start_episode = 0
    if cfg.paths.resume_from is not None:
        trainer, last_completed = parameter_saver.load(cfg.paths.resume_from, device=cfg.ppo.device)
        start_episode = last_completed + 1
        print(f"Resumed from {cfg.paths.resume_from} at episode {start_episode}")

    training_csv = Path(cfg.paths.training_log_csv)

    if cfg.paths.resume_from is None:
        # Fresh run -- any leftover file from a previous session is stale in full.
        training_csv.unlink(missing_ok=True)
    else:
        _trim_csv_rows(training_csv, "episode", start_episode)


    checkpoint_dir = Path(cfg.paths.checkpoint_dir)

    for episode in range(start_episode, cfg.run.n_episodes):
        # Per-episode rng derived from (seed, episode): resuming from a checkpoint
        # continues the schedule instead of replaying the start of the run.
        ep_rng = random.Random(cfg.run.seed * 1_000_003 + episode)

        t_traffic, t_disturbance = sample_t(curriculum_cfg, ep_rng)
        
        cfg.difficulty  = sample_difficulty(interpolate_difficulty(t_traffic, base_difficulty), ep_rng)
        cfg.disturbance = interpolate_disturbance(t_disturbance, base_disturbance)

        run_episode(ctx, trainer, buffer, cfg, episode)
        ctx.metrics.episode_log[-1].update(t_traffic=round(t_traffic, 4), t_disturbance=round(t_disturbance, 4))

        if len(buffer) >= cfg.ppo.min_transitions_per_update:
            action_summary = buffer.action_stats()
            print(f"\n[flush at episode {episode}]")
            print(format_action_mix(action_summary))

            stats = trainer.update(buffer)
            print(f"\n[episode {episode}]")
            print(f"PPO update on {len(buffer)} transitions --")
            print(format_ppo_stats(stats))

            # log_episode() ran at the end of run_episode() above, so the
            # last entry is this episode's true cost -- pairing it with
            # this same flush's PPO stats is what makes the two
            # comparable row-by-row over the run.
            last_episode = ctx.metrics.episode_log[-1]
            append_training_log_row(
                cfg.paths.training_log_csv,
                training_log_row(episode, len(buffer), last_episode, stats, action_summary, reward_variance=buffer.reward_variance_report()),
                overwrite=False,
            )
        

            buffer.clear()
    
        if episode % cfg.run.checkpoint_every == 0:
            parameter_saver.save(checkpoint_dir / f"episode_{episode}.pt", trainer, ctx.n_zones, episode)


    ctx.metrics.write_csv(cfg.paths.metrics_csv)
    if len(buffer):
        action_summary = buffer.action_stats()
        print(f"\n[final flush]")
        print(format_action_mix(action_summary))

        stats = trainer.update(buffer)
        print(f"PPO update on {len(buffer)} transitions --")
        print(format_ppo_stats(stats))

        last_episode = ctx.metrics.episode_log[-1]
        append_training_log_row(
            cfg.paths.training_log_csv,
            training_log_row(last_episode["episode"], len(buffer), last_episode, stats, action_summary, reward_variance=buffer.reward_variance_report()),
            overwrite=False,
        )
        

        buffer.clear()

    parameter_saver.save(checkpoint_dir / "final.pt", trainer, ctx.n_zones, cfg.run.n_episodes - 1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None,
                         help="Path to a YAML ExperimentConfig. Omit to use defaults from config.py.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config is not None else ExperimentConfig()
    if args.seed is not None:
        cfg.run.seed = args.seed
        cfg.run.scenario_seed_base = args.seed * 100_000

    run_dir = OUTPUT_DIR / f"Training_data_{cfg.run.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg.paths.training_log_csv      = str(run_dir / "training_log.csv")
    cfg.paths.metrics_csv           = str(run_dir / "metrics.csv")
    cfg.paths.checkpoint_dir        = str(run_dir / "saved_parameters")
    cfg.paths.vehicles_episode_file = str(run_dir / "vehicles_episode.rou.xml")
    Path(cfg.paths.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    train(cfg)