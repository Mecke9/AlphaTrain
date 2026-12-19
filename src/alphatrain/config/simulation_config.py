"""
simulation_config.py

ExperimentConfig composes everything needed to reproduce one run:

  - DifficultyConfig / DisturbanceConfig (difficulty.py)    -- traffic/env generation
  - PPOConfig (mappo_trainer.py)                            -- RL hyperparameters
  - PathsConfig (below)                                     -- filesystem paths, previously
                                                                 hardcoded inline in traci_simulation.py
  - RunConfig (below)                                       -- episode count, seed, checkpoint cadence
  - CurriculumConfig (curriculum_sampler.py)                -- difficulty sampling region                                                              

Kept as separate, composed dataclasses rather than one flat one --
traffic generation, PPO optimization, and filesystem paths are different
axes that get tuned independently (sweeping learning rate shouldn't
require touching difficulty presets, and vice versa). load_config()/
save_config() read and write the whole tree as one YAML file, so a run
is fully reproducible from a single path -- pair this with checkpoint.py,
which already saves cfg alongside the model weights.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import yaml

from alphatrain.config.difficulty import DifficultyConfig, DisturbanceConfig
from alphatrain.rl.mappo_trainer import PPOConfig
from alphatrain.config.curriculum_sampler import CurriculumConfig

# Anchors live in alphatrain/paths.py (repo root / network/ / outputs/), found from
# the code's own location rather than os.getcwd(), so they never depend on where
# the process was launched from.
from alphatrain.paths import PROJECT_ROOT, NETWORK_DIR, OUTPUT_DIR

# Static SUMO inputs resolve against NETWORK_DIR; everything a run writes (or
# resumes from) resolves against OUTPUT_DIR. Add a new path field's name to the
# matching tuple.
_NETWORK_PATH_FIELDS = (
    "routes_file", "net_file", "vehicles_file", "additional_file",
    "edges_file", "block_sections_file", "connections_file",
)
_OUTPUT_PATH_FIELDS = (
    "vehicles_episode_file", "metrics_csv", "training_log_csv", "checkpoint_dir",
)

@dataclass
class PathsConfig:
    routes_file:           str = "routes.rou.xml"
    vehicles_episode_file: str = "vehicles_episode.rou.xml"
    net_file:              str = "railway.net.xml"
    vehicles_file:         str = "vehicles.rou.xml"
    additional_file:       str = "additional.add.xml"
    edges_file:            str = "edges.edg.xml"
    block_sections_file:   str = "block_sections.json"
    connections_file:      str = "connections.con.xml"
    metrics_csv:           str = "Training_data/metrics.csv"
    training_log_csv:      str = "Training_data/training_log.csv"
    checkpoint_dir:        str = "saved_parameters"
    resume_from:           Optional[str] = None #"saved_parameters/episode_600.pt"  # set to a checkpoint path to resume training instead of starting fresh


    def __post_init__(self):
        # Relative paths are anchored (network files -> network/, run outputs ->
        # outputs/). An absolute path (e.g. from load_config()'s YAML, pointing at
        # another drive or cluster mount) passes through untouched.
        for names, base in ((_NETWORK_PATH_FIELDS, NETWORK_DIR),
                            (_OUTPUT_PATH_FIELDS, OUTPUT_DIR)):
            for name in names:
                value = getattr(self, name)
                if value is not None and not Path(value).is_absolute():
                    setattr(self, name, str(base / value))
        if self.resume_from is not None and not Path(self.resume_from).is_absolute():
            self.resume_from = str(OUTPUT_DIR / self.resume_from)

@dataclass
class RunConfig:
    n_episodes:          int = 1500
    seed:                int = 0
    scenario_seed_base:  int = 0 # Call it with train.py to change
    checkpoint_every:    int = 100


@dataclass
class ExperimentConfig:
    difficulty:  DifficultyConfig  = field(default_factory=DifficultyConfig)
    disturbance: DisturbanceConfig = field(default_factory=DisturbanceConfig)
    curriculum:  CurriculumConfig  = field(default_factory=CurriculumConfig)
    ppo:         PPOConfig         = field(default_factory=PPOConfig)
    paths:       PathsConfig       = field(default_factory=PathsConfig)
    run:         RunConfig         = field(default_factory=RunConfig)



def load_config(path: Path) -> ExperimentConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    return ExperimentConfig(
        difficulty=DifficultyConfig(**raw.get("difficulty", {})),
        disturbance=DisturbanceConfig(**raw.get("disturbance", {})),
        curriculum=CurriculumConfig(**raw.get("curriculum", {})),
        ppo=PPOConfig(**raw.get("ppo", {})),
        paths=PathsConfig(**raw.get("paths", {})),
        run=RunConfig(**raw.get("run", {})),
    )

def save_config(path: Path, cfg: ExperimentConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        yaml.safe_dump({
            "difficulty": asdict(cfg.difficulty),
            "disturbance": asdict(cfg.disturbance),
            "curriculum": asdict(cfg.curriculum),
            "ppo": asdict(cfg.ppo),
            "paths": asdict(cfg.paths),
            "run": asdict(cfg.run),
        }, f, sort_keys=False)