# AlphaTrain

Real-time train dispatching with multi-agent reinforcement learning, where **societal cost** is part of both the reward function and the evaluation of the agents.

This is a master's thesis project hosted by **VTI** (the Swedish National Road and Transport Research Institute), carried out as the concluding work of studies at **KTH Royal Institute of Technology**.

## About

The dispatching problem is modelled in a custom-built simulation environment on top of **SUMO** (Simulation of Urban MObility), which is controlled from Python through **TraCI** (Traffic Control Interface). SUMO provides the vehicle dynamics and the network; several layers added on top of it extract information from the simulation and make the environment behave more like real train dispatching:

- **Timetable layer.** Holds a nominal timetable and a working timetable for every train. It is used to measure delays and to detect conflicts between trains.
- **Safety layer.** Keeps safe distances between trains. The track is divided into block sections, and a block section only allows one train at a time. It also decides which actions are permitted for a train at any moment (the action mask).
- **Metrics layer.** Implements the societal cost (delay weighted by cargo type, passenger load and cost rates). The same cost is used for the reward during training and for evaluating the agents afterwards.

Each episode is set up by a **scenario loader/generator** that specifies departure times, dwell times at stations, cargo types, passenger and cargo loads and disturbances (stopped trains and blocked infrastructure). **Configuration files** specify the difficulty of the scenarios and the run-specific settings (hyperparameters, paths, number of episodes, seeds).

### The modelled network

The network covers the area around **Nässjö Central**. The stations come from the **Trafikverket geopackage**; QGIS was used to select which stations to include, and their geographic positions give real distances between stations, which are then represented as SUMO edges. Speed limits are taken from **OpenRailwayMap**.

### The learning method in brief

- MAPPO (multi-agent PPO) with centralised training and decentralised execution: a shared actor works on a local observation, and a centralised critic works on a zone-structured global state.
- The reinforcement learning is **event-triggered** and formulated as a **semi-Markov decision process (SMDP)**: actions are only triggered by active conflicts, not at every simulation step. A chosen action stays active as an option until the conflict is resolved (or a time limit is reached), so the time between decisions varies, and the discounting and advantage estimation account for the duration of each option.
- Five actions: `STOP`, `PROCEED`, `OVERTAKE`, `LET_PASS` and `PLATFORM_SWAP`.
- The training difficulty is sampled continuously per episode (traffic density and disturbance level), not in fixed phases.

## Getting started

```bash
conda env create -f environment.yml
conda activate alphatrain
pip install -e .
```

The environment file installs SUMO 1.26.0 (the `eclipse-sumo` package) together with the matching `traci` and `sumolib`, so no separate SUMO installation is needed. Check that it works with:

```bash
sumo --version
```

The code starts SUMO by calling the `sumo` executable, so that command must be found on the path of the active environment. If you prefer an existing system installation of SUMO, remove `eclipse-sumo` from `environment.yml` and keep `traci` and `sumolib` at the same version as your SUMO (see <https://sumo.dlr.de/docs/Installing/index.html>).

Run everything from the repository root:

```bash
# Train (results go to outputs/Training_data_<seed>/)
python -m alphatrain.experiments.train --seed 1

# Evaluate policies on the scenario grid
python -m alphatrain.experiments.evaluate --policies safety rule_based rl --checkpoint outputs/Training_data_1/saved_parameters/final.pt

# RL vs rule-based on identical seeds (Experiment A), then analyse it
python -m alphatrain.experiments.experiment_a_run --train-seed 1
python -m alphatrain.analysis.experiment_a_analyze

# Plot a training run
python -m alphatrain.analysis.plots.plot_training_log outputs/Training_data_1/training_log.csv --rolling 20
```

Paths are anchored to the repository itself (`src/alphatrain/paths.py`), so the commands work regardless of where the repository is placed. Static SUMO inputs are read from `network/`, and everything a run writes goes to `outputs/`.

## Repository structure

```
network/    static SUMO input files
outputs/    everything a run writes (not tracked by git)
scripts/    small standalone helper scripts
src/        the alphatrain Python package
tools/      one-off tools for building the network
```

Dependency direction inside the package: `config` -> `scenario` -> `sim` <- `rl` / `actions` / `baselines` <- `experiments` -> `analysis`.

Files in the repository root:

- `.gitignore` - keeps run outputs, checkpoints, caches and local files out of git.
- `environment.yml` - the conda environment with all dependencies.
- `pyproject.toml` - package definition so the code can be installed with `pip install -e .`.

---

## `network/`
Static input files for SUMO. Generated with the scripts in `tools/network/` and read once at startup.

- `railway.net.xml` - the compiled SUMO network (built from the node, edge and connection files with `netconvert`).
- `nodes.nod.xml` - node definitions of the network.
- `edges.edg.xml` - edge definitions: block sections, platforms and connectors with their lengths and speeds.
- `connections.con.xml` - how edges connect, including the crossovers between parallel tracks.
- `additional.add.xml` - stop positions at the station platforms.
- `routes.rou.xml` - all train routes (line, through and round-trip routes in both directions).
- `vehicles.rou.xml` - the vehicle types (train types and their dynamics).
- `block_sections.json` - the block topology: which edges make up each block section and how connectors pair up. This is what the safety layer uses.

## `outputs/`
Everything a run writes: `Training_data_<seed>/` (logs, metrics, checkpoints), `Experiment_A/`, `Evaluation_data/`, plots and the per-episode generated vehicle file. Only the placeholder `.gitkeep` is tracked by git.

## `scripts/`
Small helpers that are not part of the package.

- `check_experiment_a_output.py` - sanity-checks the output of an Experiment A smoke run (expected row counts and that episode and vehicle records match).

## `src/alphatrain/`
The Python package.

- `paths.py` - defines the project root, `network/` and `outputs/` locations without heavy dependencies, so analysis scripts can use it too.

### `config/`
Configuration: what an experiment is and how hard each episode is.

- `simulation_config.py` - `ExperimentConfig` composes the difficulty, disturbance, curriculum, PPO, path and run settings and can load and save them as a YAML file.
- `difficulty.py` - `DifficultyConfig` and `DisturbanceConfig` (traffic and disturbance generation settings), plus interpolation from a continuous difficulty value to concrete settings.
- `curriculum_sampler.py` - samples the traffic and disturbance difficulty for each training episode.

### `scenario/`
What an episode is made of: the schedule, the trains and the disturbances.

- `schedule_loader.py` - reads the routes, vehicle types, stops and edge lengths once at startup into plain dictionaries.
- `schedule_generator.py` - generates the vehicles for one episode: departure times, dwell times, cargo types and passenger and cargo loads.
- `route_times.py` - precomputes when a train enters each edge of its route, per route and vehicle type, from static data only.
- `vehicle_types.py` - constants for the vehicle types (maximum speeds, cargo and passenger type groups).
- `disturbance_generator.py` - generates stopped trains and blocked infrastructure for an episode and keeps track of them while it runs (`DisturbanceManager`).

### `sim/`
The simulation itself: the TraCI episode loop and the layers on top of SUMO.

- `traci_simulation.py` - builds the one-time episode context and runs one episode in SUMO, connecting all layers, the agents and the logging.
- `block_manager.py` - the safety layer: block reservations and occupancy, vehicle ordering and the action masks.
- `timetable.py` - the timetable layer: nominal and working timetables, delay tracking and conflict detection between trains.
- `metrics.py` - the metrics layer: per-vehicle and episode societal cost, rewards for the agents, and delay accounting.
- `feasibility.py` - computes how many vehicles could possibly finish an episode given the disturbances, which separates infeasible scenarios from poor dispatching.
- `helper_functions.py` - topology utilities (edge-to-block maps, zone maps, connector maps) and the functions that apply overtakes, reroutes and platform swaps.
- `block_trace.py` - debug-only tracer of block reservations that reports trains held without a valid reason.

### `actions/`
What the agents can do and how it is carried out.

- `actions.py` - the five dispatching actions and helpers that turn an action mask into an array and select or sample an action from the policy.
- `action_executor.py` - applies the chosen action in the simulation through the safety layer (`decide_and_execute`, `ActionExecutor`).

### `rl/`
The reinforcement learning code.

- `agent_networks.py` - the shared actor and the centralised critic (small MLPs) wrapped in one model, including action masking.
- `mappo_trainer.py` - the MAPPO trainer: advantage estimation, the PPO update, value normalisation and the PPO hyperparameters.
- `observation_builder.py` - builds the local actor observation and the zone-structured global state for the critic, including normalisation.
- `transition_buffer.py` - stores the transitions and the open decision options, and defines when an option closes.
- `training_logger.py` - formats and writes the per-update training statistics to CSV.
- `parameter_saver.py` - saves and loads the full trainer state (weights, optimiser, configuration) so a run can be resumed or a model reused.

### `baselines/`
- `rule_based_policy.py` - rule-based dispatchers that see the same observation as the agent and are used as the baseline for comparison.

### `experiments/`
Entry points, run with `python -m alphatrain.experiments.<name>`.

- `train.py` - the training loop: samples scenarios, runs episodes, updates the policy and saves checkpoints.
- `evaluate.py` - runs the safety-only, rule-based and learned policies on a grid of disturbance scenarios and traffic levels, without training.
- `experiment_a_run.py` - generates the Experiment A data: the learned policy against the rule-based dispatcher on identical seeds, with runtimes.
- `eval_final_policies.py` - evaluates the final policies of several training seeds on a fixed validation set and summarises and plots the results.

### `analysis/`
Statistics, tables and figures from the output of the experiments. These scripts never run SUMO.

- `experiment_a_analyze.py` - statistics and tables for Experiment A (cost, delay and completion differences with confidence intervals).
- `experiment_A_action.py` - compares which actions the learned policy and the rule-based dispatcher choose and relates that to cost.
- `evaluate_analyze.py` - statistics, tables and figures for the scenario-grid evaluation.
- `cargo_delay_analysis.py` - distribution of controllable delay across cargo types.

#### `analysis/plots/`
- `plot_training_log.py` - training convergence curves from a run's `training_log.csv`.
- `plot_training.py` - learning curves (controllable cost and completion rate) across several training seeds.
- `plot_eval_log.py` - how the fixed-seed regression checks evolve during training.
- `plot_evaluation.py` - plots the three policies against each other for one scenario folder from `evaluate.py`.
- `plot_feasibility.py` - plots whether a drop in completion rate is due to infeasible scenarios or to the policy.
- `plot_cost_vs_conflicts.py` - plots episode cost against the number of conflicts (run as a plain script, not with `-m`).

## `tools/network/`
One-off tools for building the network. They are not part of the package; the generated files are copied into `network/`.

- `block_network_builder.py` - builds the SUMO nodes, edges, connections, stop positions and `block_sections.json` (block sections, crossovers and signalling) from the station data and a network configuration.
- `route_generator.py` - generates all train routes from the network configuration and the edge file.
- `network_checker.py` - checks the network for common problems before routes are used for training.
- `railway_graph_extractor.py` - an early tool for extracting the logical topology (junctions, parallel tracks, stations) from the geographic data.
- `network_config.json` - the network definition: how stations connect and which platforms the central station has.
- `Stations_small.geojson` - the stations included in the model, selected in QGIS from the Trafikverket geopackage.
- `Stations_small.qmd` - QGIS layer metadata for the station layer.
- `network_report.txt` - output of the network checker.
- `BLOCK_NETWORK_GUIDE.md` - guide to how the block network is built.
- `README.md` - notes on how to run the tools.

---

## Future work

- **Robustness.** Improve performance in outlier scenarios, so the policy does not perform poorly on rare or extreme situations.
- **Observation design.** Review the observation vectors, both how the information is represented and which characteristics could be added or removed.
- **Larger environments, in time and space.** Longer episodes and larger networks, with the long-term goal of modelling the infrastructure of a whole traffic control area (Sweden has eight).
- **Real operational data.** Load data directly from Trafikverket so the performance of the agents can be compared with real operations.
- **Real cost data.** Import the cost data directly from a CSV file containing all current cost items for train traffic, instead of defining the cost rates in the code.
- **Sensitivity analysis of the cost framework.** Test frameworks for varying the individual cost items (for example the cost rates for passenger delay, cargo types and loads) to see how the behaviour of the agents changes with different cost posts, and how sensitive the dispatching decisions are to the cost assumptions.