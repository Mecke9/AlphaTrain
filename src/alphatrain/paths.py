"""
paths.py -- the three filesystem anchors for the whole project.

Dependency-free on purpose: analysis/plotting scripts import this without
pulling in torch or traci.

    PROJECT_ROOT   repository root (found from this file's location, so it does
                   not depend on the directory a script is launched from)
    NETWORK_DIR    <root>/network   static SUMO inputs (net, routes, vtypes, block_sections.json)
    OUTPUT_DIR     <root>/outputs   everything a run writes: Training_data_<seed>/,
                   Experiment_A/, Evaluation_data/, per-episode vehicles_episode.rou.xml ...

Layout assumption: src/alphatrain/paths.py, i.e. parents[2] is the repo root.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NETWORK_DIR = PROJECT_ROOT / "network"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
