import traci
import traci.constants as tc # allows for the use of a subscriber that reduces the computational cost 
import time
from copy import copy
import json 
import numpy as np
from pathlib import Path
import re
from collections import defaultdict, Counter
#Imports preset information about randomization and difficulty configuration
from alphatrain.config.simulation_config import ExperimentConfig
from alphatrain.config.difficulty import MAX_TRAINS_PER_STATION
from typing import Dict, Set, List, Tuple, Optional
from dataclasses import dataclass, field

from alphatrain.scenario.schedule_loader import load_static_data, StaticData
from alphatrain.scenario.route_times import RouteTimes, build_route_times
from alphatrain.scenario.schedule_generator import ScheduleGenerator, StopSpec

from alphatrain.sim.timetable import Timetable
from alphatrain.sim.metrics import EpisodeMetrics, cost_rate_for, MAX_PASSENGER_RATE, MAX_CARGO_RATE
from alphatrain.sim.block_manager import BlockManager, order_vehicles, OrderingMode, VehicleSafetyState
from alphatrain.sim.metrics import EpisodeMetrics, cost_rate_for
from alphatrain.actions.actions import Action, sample_RL_action, select_RL_action, mask_to_array, ActionMask
from alphatrain.actions.action_executor import ActionExecutor
from alphatrain.scenario.disturbance_generator import DisturbanceManager, generate_disturbances, EpisodeDisturbances, VehicleStoppage, InfrastructureBlock
from alphatrain.sim.helper_functions import build_platform_swap_map, _handle_reentry, build_connector_maps, build_edge_to_block_map, traversal_time, build_branch_block_map, pop_matching_stop, build_block_to_zone, _JUNCTION_ZONE, build_unbypassable_blocks
from alphatrain.scenario.vehicle_types import VTYPE_MAX_SPEED_MPS
from alphatrain.rl.observation_builder import ObservationBuilder, obs_to_vector, global_state_to_vector, build_global_state,update_global_state, encode_agent_features, build_observation_norms, build_critic_input, DELAY_NORM_S

from alphatrain.rl.transition_buffer import Transition, RolloutBuffer, ActiveOption, option_close_reason, close_option, REROUTE_INTERRUPT_MIN_AGE_S
from alphatrain.rl.mappo_trainer import MAPPOTrainer
from alphatrain.sim.feasibility import feasibility_report

@dataclass
class EpisodeContext:
    static_data: StaticData
    route_times: RouteTimes
    max_traversal_times: dict
    edge_to_block: dict
    branch_to_block: Dict[str, List[str]]
    edge_to_stop: Dict[str,str]
    route_to_crossover: dict
    crossover_to_landing: dict
    platform_swap_map: Dict[str, list[list[str]]]
    block_to_zone: Dict[str, str]
    sorted_zones: list 
    zone_to_index: Dict[str, int]
    n_zones: int 
    network_max_speed: float
    metrics: EpisodeMetrics
    edge_lengths: Dict[str, float]
    unbypassable: Set[str]

DEBUG_DEADLOCK = False   # flip off after diagnosing

def _deadlock_report(current_time, active_vehicles, safety_states, block_manager,
                     open_transition, currently_stopped, routes, vehicle_edge_ID, pending_vids, conflicts, disturbance_manager):
    cycles = block_manager.find_wait_cycles(safety_states)
    graph = block_manager.build_wait_for_graph(safety_states)
    print(f"\n=== DEADLOCK REPORT t={current_time:.0f}s | active={len(active_vehicles)} "
          f"| not yet inserted={len(pending_vids)} ===")
    print(f"wait cycles: {cycles if cycles else 'none'}")
    cats = Counter()
    for vid in sorted(active_vehicles):
        s = safety_states.get(vid)
        if s is None:
            continue
        try:
            spd = traci.vehicle.getSpeed(vid)
        except traci.TraCIException:
            spd = float("nan")
        opt = open_transition.get(vid)
        nb = block_manager._blocking_block(vid,s)
        closed = nb in disturbance_manager.closed_blocks(current_time=current_time) if nb else None
        print(f"   closed_next={closed} can_reserve={block_manager.can_reserve(nb, vid) if nb else None} "
            f"conflict={conflicts.get(vid)} state={s}")
        occ = block_manager.block_occupancy.get(nb) if nb else None
        res = block_manager.block_reservations.get(nb) if nb else None
        blocker = occ if (occ is not None and occ != vid) else (res if res != vid else None)
        proceed_ok = bool(s.action_mask & ActionMask.PROCEED)
        if spd > 0.1:
            cat = "moving"
        elif vid in currently_stopped:
            cat = "dwelling"
        elif s.forced_held:
            cat = "forced_hold"
        elif blocker is not None and blocker not in active_vehicles:
            cat = "GHOST_BLOCKER"
        elif opt is not None and opt.action == Action.STOP and proceed_ok:
            cat = "STALE_STOP_OPTION"
        elif proceed_ok and opt is None:
            cat = "ZERO_SPEED_NO_REASON"
        elif s.speed_override == 0.0:
            cat = "safety_hold"
        else:
            cat = "stopped_other"
        cats[cat] += 1
        if cat != "moving":
            print(f"{vid:<40} {cat:<20} v={spd:4.1f} edge={vehicle_edge_ID.get(vid,'?'):<28} "
                  f"next={nb} proceed_ok={proceed_ok} "
                  f"override={s.speed_override} opt={opt.action.name if opt else None} "
                  f"blocker={blocker} waits_for={graph.get(vid)} held={vid in block_manager._held}"
                  + " | " + _sumo_view(vid))
    print("summary:", dict(cats), "\n")

def _sumo_view(vid):
    try:
        leader = traci.vehicle.getLeader(vid, 300)
        wait   = traci.vehicle.getWaitingTime(vid)
        lane   = traci.vehicle.getLaneID(vid)
        pos    = traci.vehicle.getLanePosition(vid)
        info = (f"lane={lane}@{pos:.1f} leader={leader} waiting={wait:.0f}s "
                f"speed={traci.vehicle.getSpeed(vid):.4f} accel={traci.vehicle.getAcceleration(vid):.3f} "
                f"allowed={traci.vehicle.getAllowedSpeed(vid):.2f}")
        info += (f" no_traci_speed={traci.vehicle.getSpeedWithoutTraCI(vid):.3f}"
                 f" speed_mode={traci.vehicle.getSpeedMode(vid)}"
                 f" max_speed={traci.vehicle.getMaxSpeed(vid):.2f}"
                 f" speed_factor={traci.vehicle.getSpeedFactor(vid):.2f}"
                 f" next_stops={traci.vehicle.getStops(vid)[:1]}"
                 f" stop_state={traci.vehicle.getStopState(vid)}")
        if lane.startswith(":"):
            info += f" links={traci.lane.getLinks(lane)}"
            junction = lane.rsplit("_", 2)[0]                      # e.g. ':Nassjo_central_in'
            occupied = {l: traci.lane.getLastStepVehicleIDs(l)
                        for l in traci.lane.getIDList()
                        if l.startswith(junction + "_") and traci.lane.getLastStepVehicleIDs(l)}
            info += f" vehicles_in_junction={occupied}"
        return info
    except traci.TraCIException as e:
        return f"sumo_view_error={e}"

def build_episode_context(cfg: ExperimentConfig) -> EpisodeContext:
    """Creates the static parts of the simulation environment given the """
    paths = cfg.paths

    static_data = load_static_data(
            routes_file     = paths.routes_file,
            vehicles_file   = paths.vehicles_file,
            additional_file = paths.additional_file,
            net_file        = paths.net_file,
        )
    # Create the route times base, which contains the route vectors and traversal times for each route and vehicle type.

    route_times = build_route_times(
        edge_file      = paths.edges_file,
        vehicles_file = paths.vehicles_file,
        static        = static_data,    
        stop_time_per_station = cfg.difficulty.stop_time_per_station,  
        verbose       = True, #print summary or not
    )
    # Maximum traversal time per route type, used to calculate the last departure time for each route type.
    max_traversal_times = traversal_time(static_data, route_times)

    # Block section dictionary, used to map edges to block sections for the state representation.
    edge_to_block = build_edge_to_block_map(Path(paths.block_sections_file), Path(paths.edges_file),static_data)

    branch_to_block = build_branch_block_map(static_data, edge_to_block)
    

    # Edge to stop dictionary map
    edge_to_stop = {info["edge"]: stop_id for stop_id, info in static_data["bus_stops"].items()}
    route_to_crossover, crossover_to_landing = build_connector_maps(Path(paths.connections_file))
    unbypassable = build_unbypassable_blocks(static_data, edge_to_block, route_to_crossover, crossover_to_landing)
    # Build the available swaps for platform swap map
    platform_swap_map = build_platform_swap_map(static_data)

    #Create the mapping from blocks to zones so the global critic can get zone based aggregates in its input
    block_to_zone = build_block_to_zone(branch_to_block, set(edge_to_block.values()))

    sorted_zones = sorted(set(block_to_zone.values()))
    zone_to_index = {z: i for i, z in enumerate(sorted_zones)}
    n_zones = len(sorted_zones)
    
    network_max_speed = max(VTYPE_MAX_SPEED_MPS.values())
    metrics = EpisodeMetrics()

    edge_lengths = static_data.get("edge_lengths", {})

    return EpisodeContext(
        static_data = static_data,
        route_times = route_times,
        max_traversal_times = max_traversal_times,
        edge_to_block = edge_to_block, 
        branch_to_block = branch_to_block,
        edge_to_stop = edge_to_stop,
        route_to_crossover = route_to_crossover,
        crossover_to_landing = crossover_to_landing,
        platform_swap_map = platform_swap_map, 
        block_to_zone = block_to_zone,
        sorted_zones = sorted_zones,
        zone_to_index = zone_to_index,
        n_zones = n_zones,
        network_max_speed = network_max_speed,
        edge_lengths = edge_lengths,
        unbypassable=unbypassable,
        metrics = metrics
    )
    
def run_episode(ctx: EpisodeContext, trainer: Optional[MAPPOTrainer], buffer: RolloutBuffer, cfg: ExperimentConfig, episode: int, mode: str = "training", policy=None) -> None:
    """Runs one episode of the SUMO simulation environment, which is used for training
       the MAPPO agent (both actor and critic networks). Meaning the dispatching actions
       that directly affect the simulation are decided by the NN.
    """
    # Unpack ctx with 
    static_data = ctx.static_data
    route_times = ctx.route_times
    max_traversal_times = ctx.max_traversal_times
    edge_to_block = ctx.edge_to_block
    branch_to_block = ctx.branch_to_block
    edge_to_stop = ctx.edge_to_stop
    route_to_crossover = ctx.route_to_crossover
    crossover_to_landing = ctx.crossover_to_landing
    platform_swap_map = ctx.platform_swap_map
    block_to_zone = ctx.block_to_zone
    sorted_zones = ctx.sorted_zones
    zone_to_index = ctx.zone_to_index
    n_zones = ctx.n_zones
    network_max_speed = ctx.network_max_speed
    metrics = ctx.metrics
    edge_lengths = ctx.edge_lengths
    unbypassable = ctx.unbypassable

    start = time.perf_counter() # time the episode generation and simulation
    
    time_horizon_s = cfg.difficulty.sim_duration_s + cfg.difficulty.warmup_s
    scen_seed = episode + (cfg.run.scenario_seed_base if mode == "training" else 0)
    gen = ScheduleGenerator(static_data, cfg.difficulty, traversal_times=max_traversal_times,seed=scen_seed) # episode is the episode number, used as seed for reproducibility
    # Creates the scheduled vehicles for this episde and "gen.write" writes the corresponding vehicle definitions to an xml file 
    vehicles = gen.generate()
    # Setup metrics for the episode
    metrics.setup(vehicles)
    # Generate the vehicle to vehicle type mapping which is needed for the observations 
    vid_to_vtype = {v.vehicle_id: v.vtype_id for v in vehicles}
    
    # Create the vehicle route file for this episode.
    gen.write(vehicles, cfg.paths.vehicles_episode_file)
    # Dictionary linking each vehicle to a list containing their stop times for each stop in its route
    vehicle_stop_queue: Dict[str, List[StopSpec]] = {
        v.vehicle_id: list(v.stops) for v in vehicles
    }
    n_stops_total = {v.vehicle_id: len(v.stops) for v in vehicles}

    disturbances = generate_disturbances(
        vehicles         = vehicles,
        branch_block_map = branch_to_block,
        max_traversal_time = max_traversal_times,
        episode_duration = time_horizon_s,
        seed             = scen_seed,
        warmup_s         = cfg.difficulty.warmup_s,   
        disturbance_config = cfg.disturbance,
        unbypassable = unbypassable,
    )
    assert not ({d.block_id for d in disturbances.infrastructure_blocks} & unbypassable)
    closed_block_ids = {d.block_id for d in disturbances.infrastructure_blocks}
    infra_blocks_per_branch = max(
        (sum(1 for b in blocks if b in closed_block_ids) for blocks in branch_to_block.values()),
        default=0,
    )
    disturbance_manager = DisturbanceManager(disturbances)


    #====
    # Setup for block safety constraints
    #====
    route_edges = {v.vehicle_id: static_data["routes"][v.route_id]["edges"] for v in vehicles}
    block_manager = BlockManager(edge_to_block, route_edges, route_to_crossover, crossover_to_landing,
                                platform_swap_map, disturbance_manager = disturbance_manager, edge_lengths=edge_lengths, 
                                vehicle_vtype=vid_to_vtype,vehicle_types=static_data["vehicle_types"], )
   

    #================
    # Episode static data needed for the action executor
    #================
    context_static = {
        "route_edges":           route_edges,         # built per episode from static_data, but never mutates mid-episode
        "route_to_crossover":    route_to_crossover,
        "crossover_to_landing":  crossover_to_landing,
        "edge_to_block":         edge_to_block,
        "edge_to_stop":          edge_to_stop,
        "platform_swap_map":     platform_swap_map,
        "vehicle_stop_queue": vehicle_stop_queue,
        "vehicle_vtype":         vid_to_vtype,
        "time_horizon_s":         time_horizon_s,
        }
    context_static["vehicle_speed_norm"] = {
        v.vehicle_id: static_data["vehicle_types"][v.vtype_id]["max_speed"] / network_max_speed
        for v in vehicles
    }#Perhaps move the normalization step to inside the observation builder
    # Initialize cost metrics
    context_static["vehicle_cost_rate"] = {v.vehicle_id: cost_rate_for(v.vtype_id, work_ratio= v.work_ratio, cargo_type=v.cargo_type) for v in vehicles}

    context_static["block_to_zone"] = block_to_zone
    context_static["zones"] = sorted_zones
    context_static["zone_to_idx"] = zone_to_index
    context_static["n_scheduled_vehicles"] = len(vehicles)
    context_static["obs_norms"] = build_observation_norms(
        n_vehicles=MAX_TRAINS_PER_STATION*n_zones,  # upper bound on active vehicles at any time
        zones=sorted_zones,
        infra_blocks_per_branch=infra_blocks_per_branch,
        max_rates=(MAX_PASSENGER_RATE, MAX_CARGO_RATE),
        max_loads=(
            cfg.difficulty.demand_bookings["passengers"]["max"],
            cfg.difficulty.demand_bookings["cargo"]["max"],
        ),
    )
    context_static["max_fleet"] = MAX_TRAINS_PER_STATION*n_zones
    context_static["n_blocks"] = len(block_to_zone) # Since each block has a mapping

    #================
    #Timetable handling 
    #================
    timetable = Timetable(route_times, vehicles,edge_to_block, static_data, disturbance_manager)

    active_reroutes:Dict[str,Dict] = {} # Reroute dict containing a rerouting information
    
    last_platform: Dict[str, int] = {v.vehicle_id: -1 for v in vehicles}

    n_collisions = 0
    #======================
    # Code for storing transitions 
    #====================== 
    open_transition: Dict[str, ActiveOption] = {}
    reroute_appearances = defaultdict(list)                  # Action -> option age (s) at first appearance
    _appearance_seen: Set[Tuple[str, float, int]] = set()
    mask_offered = Counter()
    mask_chosen  = Counter()
    close_reasons = Counter()

    action_at_close = {} # vid -> action
    
    traci.start([
        "sumo",# or "sumo-gui" for gui including visualization of the simulation
        "-n", cfg.paths.net_file,
        "--route-files",
        f"{cfg.paths.routes_file},{cfg.paths.vehicles_file},{cfg.paths.vehicles_episode_file}",
        "-a", cfg.paths.additional_file,
        "--begin", "0",
        "--end", f"{time_horizon_s}",
        "--step-length", "1.0",
        "--time-to-teleport", "-1",
    ])
    
    # -------------------------
    # Subscription setup
    # -------------------------
    SUB_VARS = [
        traci.constants.VAR_ROAD_ID,
        traci.constants.VAR_STOPSTATE,
        tc.VAR_SPEED, 
        tc.VAR_LANEPOSITION,
    ]

    
    active_vehicles = set()
    # before the while loop, alongside active_vehicles
    departed_ever: Set[str] = set()
    arrived_ever: Set[str] = set()
    stop_departures: Dict[str,float] = {} #Dictionary that maps a vehicle ID to the time it should depart the stop it is currently on
    currently_stopped: Set[str] = set() # Keeps track of the vehicles at a stop
    # -------------------------
    # Local cache
    # -------------------------
    routes = timetable.routes

    route_stops_map = static_data["route_stops"]
    bus_stops = static_data["bus_stops"]
    prev_edge_index = timetable.prev_edge_index
    prev_vehicle_zone: Dict[str, str] = {}  # fallback cache: last known zone per vid,

    vid_held: Dict[str,bool] = {}
    #======================
    # Context passed to the acition executer
    #======================
    context_dynamic = {
        # Live object references — mutations are visible through these refs
        "timetable":          timetable,
        "block_manager":      block_manager,
        "active_reroutes":    active_reroutes,
        # Per-step values — reassigned each step before ActionExecutor is called
        "vehicle_edge_index": None,
        "conflicts":          None,
        "metrics":            metrics,
    }

    #action_bridge() used for actions
    action_executor = ActionExecutor(context_static, context_dynamic)
    #Create the ObservationBuilder object
    observation_builder = ObservationBuilder(context_static, context_dynamic)
    selected_actions = {} # vid -> Action, for logging and analysis
    current_time = 0.0
    prev_time = 0.0
    while current_time < time_horizon_s:
        #======================
        # ENVIRONMENT STEP
        #======================
        traci.simulationStep()
        # Get simulation time
        current_time = traci.simulation.getTime()

        step_dt = current_time - prev_time
        prev_time = current_time
        # Check if this is the last step
        last_step: bool = current_time >= time_horizon_s
        #======================
        # Activate and subscribe to new vehicles
        #======================
        newly_departed = set() # Handles inherent shortcoming of subscriptions in SUMO

        for veh_id in traci.simulation.getDepartedIDList():
            departed_ever.add(veh_id)
            route_id = routes.get(veh_id)
            if not route_id:
                continue
            traci.vehicle.subscribe(veh_id, SUB_VARS)
            active_vehicles.add(veh_id)
            newly_departed.add(veh_id)
            traci.vehicle.setSpeedMode(veh_id, 39) # Alternative: 7 # Remove the priority logic for vehicles, but keep safe acceleration, safe decelaration and safe distance logic, while still having the speed limit
            vid_held[veh_id] = False # Optimistic initial value

        for veh_id in traci.simulation.getArrivedIDList():
            
            arrived_ever.add(veh_id)
            active_vehicles.discard(veh_id)
            vid_held.pop(veh_id, None) # Remove the vehicle from the lookup
            block_manager.forget(veh_id)

            if open_transition.get(veh_id, None) is not None:
                needed_closing = open_transition.pop(veh_id)
                close_reasons["arrived"] += 1
                buffer.add(close_option(needed_closing, metrics, current_time, done=True))


        #Collision counter
        n_collisions += traci.simulation.getCollidingVehiclesNumber()
        
        #======================
        # Batch subscription read 
        #======================
        subs = traci.vehicle.getAllSubscriptionResults()

        vehicle_edge_index: Dict[str,int]= {} # Returns a mapping of vehicle_id to the int index of the current edge in the vehicle's route
        vehicle_edge_ID: Dict[str,str] = {}
        vehicle_zone: Dict[str,str] = {} # For zone aggregates in critic

        #Speed and position lookups for safety logic
        vehicle_speed, vehicle_pos = {}, {}          


        # Seed departure-step state directly from the known static route, since subscription results lag one step behind
        for veh_id in newly_departed:
            first_edge = route_edges[veh_id][0]
            vehicle_edge_index[veh_id] = 0
            vehicle_edge_ID[veh_id]    = first_edge
            zone = block_to_zone.get(edge_to_block.get(first_edge))
            if zone is not None:
                vehicle_zone[veh_id]      = zone
                prev_vehicle_zone[veh_id] = zone
        #======================
        # Update positions (edge/block/stop/zone)
        #======================

        for veh_id in list(active_vehicles):
            data = subs.get(veh_id)

            if not data:
                continue

            current_edgeID = data.get(traci.constants.VAR_ROAD_ID,"")
            vehicle_edge_ID[veh_id] = current_edgeID
            vehicle_speed[veh_id] = data.get(tc.VAR_SPEED, 0.0)
            vehicle_pos[veh_id]   = data.get(tc.VAR_LANEPOSITION, 0.0)
            
            stopstate = data.get(traci.constants.VAR_STOPSTATE, 0)
            stopped_at_stop = (stopstate & 1) and (stopstate & 16)

            if stopped_at_stop:
                stop_id = edge_to_stop.get(current_edgeID)
                departure_time = stop_departures.get(veh_id, None)
                if departure_time is None:#No departure time but stopped there means its the first time
                    stop_spec = pop_matching_stop(vehicle_stop_queue.get(veh_id), stop_id)#Get stop info if it matches current id (no logic gap of rearming an elapsed dwell time)
                    if stop_spec is not None:
                        stop_departures[veh_id] = current_time + stop_spec.duration_s
                        currently_stopped.add(veh_id)
                elif departure_time <= current_time:#Time of accepted dwell pass: currently_stopeed logic no longer needed
                    currently_stopped.discard(veh_id)
                    del stop_departures[veh_id]
            elif stop_departures.pop(veh_id, None) is not None:
                currently_stopped.discard(veh_id)
            #======================
            # Edge index logic
            #======================
            if current_edgeID.startswith(":") or current_edgeID == "":
                # Internal junction edge — retain last known named edge index
                # ""-case: must be handled for the SUMO teleporation case 
                vehicle_edge_index[veh_id] = prev_edge_index.get(veh_id)
            elif veh_id in active_reroutes:
                r = active_reroutes[veh_id]
                if current_edgeID == r["reentry_edge"]:
                    _handle_reentry(veh_id, active_reroutes, timetable, current_time)
                    del active_reroutes[veh_id]
                    vehicle_edge_index[veh_id] = timetable.get_edge_index(veh_id, current_edgeID)
                elif current_edgeID in r.get("approach_edges", []):
                    # overtake, still on nominal edges up to and including j
                    vehicle_edge_index[veh_id] = timetable.get_edge_index(veh_id, current_edgeID)
                else:
                    vehicle_edge_index[veh_id] = r["reentry_idx"] - 1 
            else:
                vehicle_edge_index[veh_id] = timetable.get_edge_index(veh_id, current_edgeID)

            if vehicle_edge_index[veh_id] is None:
                # Rare — only fires on the exact condition we're trying to catch, so
                # this costs nothing the other ~20,000 episodes it doesn't happen.
                # Appends rather than overwrites so it survives across an unattended
                # multi-day run and multiple occurrences, if there are more.
                with open(Path(cfg.paths.training_log_csv).parent / "edge_index_none_events.log", "a", encoding="utf-8") as f:
                    f.write(
                        f"episode={episode} time={current_time} vid={veh_id} "
                        f"current_edgeID={current_edgeID!r} "
                        f"in_active_reroutes={veh_id in active_reroutes} "
                        f"max_edge_idx_seen={timetable.max_edge_idx_seen.get(veh_id)} "
                        f"prev_edge_index={prev_edge_index.get(veh_id)} "
                        f"route_len={len(timetable.route_edges.get(veh_id, []) if hasattr(timetable, 'route_edges') else [])} "
                        f"is_teleporting={veh_id in traci.simulation.getStartingTeleportIDList()}\n"
                    )
            #======================
            # Zone assignment logic
            #======================
            zone = block_to_zone.get(edge_to_block.get(current_edgeID)) or prev_vehicle_zone.get(veh_id)
            if zone is not None:
                vehicle_zone[veh_id] = zone
                prev_vehicle_zone[veh_id] = zone    
            
        #======================
        # Update timetable (current time and position)
        #======================


        for veh_id in active_vehicles:
            # Get the current edge of the vehicle
            timetable.update(veh_id, vehicle_edge_index.get(veh_id), current_time)
            last_platform[veh_id] = n_stops_total[veh_id] - len(vehicle_stop_queue[veh_id]) - 1

        #======================
        # Handle vehicles that are blocked from entering the simulation
        #======================
        pending_vids = {v.vehicle_id for v in vehicles
            if v.depart_s <= current_time and v.vehicle_id not in departed_ever}

        n_active_at_open = len(active_vehicles) + len(pending_vids)
        
        for vid in pending_vids:
            vehicle_edge_index[vid] = 0
            timetable.update(vid, 0, current_time)


        #======================
        # Reward update (considering if the agent can affect it)
        #======================
        disturbance_manager.update(current_time, block_manager)#Disturbance needed for reward calculation
        context_dynamic["forced_held"] = {vid: vid in disturbance_manager.held_vehicles for vid in active_vehicles}
        per_agent_rewards = metrics.step_rewards(timetable.absolute_delays, last_platform)
        metrics.accumulate_global_cost(per_agent_rewards)#For now use global cost as the reward signal
        metrics.accumulate_controllable_cost(per_agent_rewards)#Per-vehicle mirror, for the "own cost" half of the blended reward

        for vid, r in per_agent_rewards.items():
            state = block_manager.safety_states.get(vid)
            excluded = vid in currently_stopped or (state is not None and state.forced_held)
            if excluded:
                metrics.refund_excluded(vid, r)
                metrics.refund_excluded_controllable(vid, r)
                active_option = open_transition.get(vid)
                if active_option is not None:
                    active_option.excluded_time += step_dt
        
        #======================
        # Block safety mangement step
        #======================
        ordered_vehicles = order_vehicles(active_vehicles, mode   = OrderingMode.RULE_BASED, delays = timetable.absolute_delays)
        #Need to be able to defend the ordering decision
        #======================
        # Conflict detection (timetable based)
        #======================
        
        intervals = timetable.build_all_intervals(ordered_vehicles + list(pending_vids)) 
        conflicts, all_conflicts = timetable.detect_conflicts(current_time, ordered_vehicles + list(pending_vids), active_reroutes, intervals) 
        #======================
        # Remove vehicles that have not entered before physical occupancy is checked
        #======================
        for vid in pending_vids:
            del vehicle_edge_index[vid]

        #======================
        # Conflict detection (timetable based)
        #======================
        block_manager.begin_step(ordered_vehicles, vehicle_edge_index, active_reroutes, vehicle_edge_ID)

        context_dynamic["vehicle_edge_index"] = vehicle_edge_index
        context_dynamic["conflicts"] = conflicts
        context_dynamic["all_conflicts"] = all_conflicts
        context_dynamic["current_time"] = current_time
        context_dynamic["vehicle_zone"] = vehicle_zone
        context_dynamic["n_active"] = n_active_at_open
        
        closed_blocks = disturbance_manager.closed_blocks(current_time=current_time)
        zone_closed_blocks = {zone: 0 for zone in sorted_zones}

        for b in closed_blocks:
            zone_counterpart = block_to_zone.get(b, None)
            if zone_counterpart is not None:
                zone_closed_blocks[zone_counterpart] += 1

        context_dynamic["zone_closed_blocks"] = zone_closed_blocks
         
        #local obs needed for the global state
        pre_round_obs = {vid: observation_builder.build_stats(vid) for vid in ordered_vehicles}

        # Global (critic) state
        current_global_state = build_global_state(context_static, context_dynamic, pre_round_obs, ordered_vehicles, vid_held)
        current_global_vec = global_state_to_vector(current_global_state, time_horizon_s, context_static["obs_norms"])

        safety_states: Dict[str,  VehicleSafetyState] = {}
        obs_raw: Dict[str,dict] = {} # Dictionary observation before vector conversion
        obs_vecs: Dict[str,np.ndarray] = {}

        stop_block = {}
        for vid in ordered_vehicles:
            q = vehicle_stop_queue.get(vid)
            if q:
                e = bus_stops[q[0].bus_stop_id]["edge"]
                stop_block[vid] = edge_to_block.get(e, e)

        # The loop that updates safety logic, computes action masks, sets up the 
        for vid in ordered_vehicles:
            safety_state = block_manager._evaluate(vid, vehicle_edge_index.get(vid), vid in active_reroutes,
                                                    conflicts, active_reroutes, current_time, intervals, vehicle_edge_ID,
                                                    stop_block = stop_block.get(vid), dwelling = vid in currently_stopped, 
                                                    speed = vehicle_speed.get(vid, 0.0), lane_pos=vehicle_pos.get(vid, 0.0)
                                                    )
            
            safety_states[vid] = safety_state
            


            # Make sure this vid's current reservations are included in what it knows about the environment
            # Is basically allowing the agent to see what actions the other agents are making
            was_held = vid_held.get(vid, False)
            is_held = safety_state.atp_held
            if is_held != was_held:
                update_global_state(current_global_state, vehicle_zone.get(vid), was_held, is_held)
                current_global_vec = global_state_to_vector(current_global_state, time_horizon_s, context_static["obs_norms"])
            vid_held[vid] = is_held
            #======================
            # Create the observation vector for each vehicle (used for the action selection in the next step)
            #======================
            obs = observation_builder.build(vid, safety_state, pre_round_obs.get(vid))
            obs_raw[vid] = obs
            obs_vec = obs_to_vector(obs, time_horizon_s, n_zones, context_static["obs_norms"])
            obs_vecs[vid] = obs_vec
            

            #======================
            # Action logic
            #======================
            #======================
            # Option-level decision logic (semi-MDP): only close/open a
            # decision when the vehicle's current committed action has
            # actually terminated, not every step it's merely still active.
            #======================
            mask_arr = mask_to_array(safety_state.action_mask)
            active_option = open_transition.get(vid)

            #======================
            # Diagnostic only: how often each reroute appears mid-option, and at what option age
            if active_option is not None and active_option.action in (Action.STOP, Action.PROCEED):
                age = current_time - active_option.decision_time
                for a in REROUTE_INTERRUPT_MIN_AGE_S:
                    key = (vid, active_option.decision_time, int(a))
                    if (mask_arr[int(a)] and not active_option.action_mask[int(a)]
                            and key not in _appearance_seen):
                        _appearance_seen.add(key)
                        reroute_appearances[a].append(age)
            #======================

            reason = (option_close_reason(active_option, vid, conflicts, active_reroutes,current_time, safety_state, mask_arr, allow_reroute_offer=vid not in currently_stopped,last_step=last_step,currently_dwelling=vid in currently_stopped)
                if active_option is not None else None)

            if active_option is not None and reason is None:
                continue  # still committed — no query, no execution this step

            if active_option is not None:
                next_global_state = build_critic_input(current_global_vec, obs, time_horizon_s, n_zones, context_static["obs_norms"])
                option = open_transition.pop(vid)
                close_reasons[reason] += 1
                # Simply for debugging
                if reason == "episode_end":
                    action_at_close[vid] = option.action
                #================================
                buffer.add(close_option(option, metrics, current_time, done=False, 
                                        next_obs_vec=obs_vec, next_global_state=next_global_state,reason=reason))


            if safety_state.forced_held or vid in currently_stopped or conflicts.get(vid) is None or last_step:
                continue  # option just closed (or none existed) but nothing new to decide

            for a in Action:
                            if mask_arr[int(a)]:
                                mask_offered[a] += 1
            # This is where the policy decides on the action 
            if policy is not None and mode == "eval":
                # Rule-based baseline: same obs/mask/conflict inputs as the actor, no network involved
                action = policy.decide(vid, obs, obs_vec, mask_arr, conflicts)
                logprob = 0.0
            else:
                logits = trainer.act_logits(obs_vec)
                if mode == "eval":
                    action_idx = select_RL_action(logits, safety_state.action_mask)
                    logprob = 0.0
                else:
                    action_idx, logprob = sample_RL_action(logits, safety_state.action_mask)
                action = Action(action_idx)
                selected_actions[vid] = action
                
            mask_chosen[action] += 1

            action_executor.execute(vid, action, safety_state)   # Actuates the action in the SUMO environment


            conflict_entry = conflicts.get(vid)
            conflict_key = (conflict_entry[0], conflict_entry[2]) if conflict_entry is not None else None

            critic_input = build_critic_input(current_global_vec, obs, time_horizon_s, n_zones, context_static["obs_norms"])
            value = trainer.value(critic_input) if policy is None else 0.0 # Raw network output

            partner = conflict_entry[2] if conflict_entry is not None and conflict_entry[2] != "__infrastructure__" else None

            open_transition[vid] = ActiveOption(
                                    vid=vid, episode=episode, action=action, obs_vec=obs_vec, global_state=critic_input,
                                    action_mask=mask_arr.copy(), value=value, logprob=logprob, decision_time=current_time,
                                    global_cost_at_open=metrics.global_cost_snapshot(),
                                    own_cost_at_open=metrics.controllable_cost_snapshot(vid),
                                    conflict_key=conflict_key,
                                    n_active_at_open=n_active_at_open,
                                    partner_vid=partner,
                                    partner_cost_at_open=metrics.controllable_cost_snapshot(partner) if partner else 0.0,
                                    n_rest_at_open=max(n_active_at_open - 1 - (1 if partner else 0), 1),
                                )
        
        block_manager.finish_step(safety_states,{v for v, o in open_transition.items() if o.action == Action.STOP}, active_reroutes)

        if DEBUG_DEADLOCK and any(abs(current_time - (time_horizon_s - k)) < 0.5 for k in (6000, 4500, 3000, 1500, 600, 1)):
            _deadlock_report(current_time, active_vehicles, safety_states, block_manager,
                             open_transition, currently_stopped, routes, vehicle_edge_ID, pending_vids, conflicts, disturbance_manager)

    assert not open_transition, (
        f"{len(open_transition)} option(s) still open after last_step -- "
        "expected every vid to be force-closed inside the per-vehicle loop."
    )
    for a, ages in reroute_appearances.items():
        if ages:
            arr = np.array(ages)
            print(f"[reroute appearance] {a.name}: n={len(arr)}, mean age={arr.mean():.1f}s, "
                f"median={np.median(arr):.1f}s, share >=30s={np.mean(arr >= 30.0):.2f}")
    for a in Action:
        offered = mask_offered[a]
        chosen  = mask_chosen[a]
        rate = chosen / offered if offered else float("nan")
        print(f"[mask] {a.name}: offered={offered}, chosen_when_offered={rate:.3f}")

    total_closed = sum(close_reasons.values())
    print(f"[close reasons] total={total_closed}")
    for r, n in close_reasons.most_common():
        print(f"  {str(r):<22} {n:>6}  ({n / max(1, total_closed):.1%})")
    
    print(f"COLLISIONS: {n_collisions/2} (cumulative over episode)")
    print(f"DOUBLE-OCCUPANCIES: {block_manager.n_double_occ_steps} (cumulative over episode)")
    traci.close()
    # Actual cost from final working timetable — for CSV logging   
    metrics.compute_actual(vehicles,timetable, static_data, arrived_ever)
    metrics.apply_full_horizon_penalty(vehicles,time_horizon_s,departed_ever)# Needs to be called before compute() but after compute_actual() to ensure that the penalty is applied to the final delay and cost values
    metrics.log_episode(
        episode=episode, mode=mode,
        n_vehicle_stop_disturbances=len(disturbances.vehicle_stoppages),
        n_infra_block_disturbances=len(disturbances.infrastructure_blocks),
        n_unique_conflicts = timetable.unique_conflict_count
    )
    metrics.episode_log[-1]["controllable_cost"] = round(metrics.global_cost_snapshot(), 2)
    metrics.episode_log[-1]["n_vehicles"] = len(vehicles)
    free_flow_s   = {v.vehicle_id: route_times.total_time(v.route_id, v.vtype_id) for v in vehicles}  # vid -> nominal traversal incl. dwell (same quantity the generator uses)
    unavoidable_s = {v.vehicle_id: float(metrics._excluded_delay.get(v.vehicle_id, 0.0)) for v in vehicles}
    metrics.episode_log[-1].update(feasibility_report(
        vehicles, departed_ever, arrived_ever, time_horizon_s,
        free_flow_s, unavoidable_s, delay_norm_s=DELAY_NORM_S))
    
    step_total   = sum(metrics._cumulative_cost[v] for v in departed_ever)
    actual_total = sum(m.societal_cost for vid, m in metrics.vehicle_metrics.items() if vid in departed_ever)
    unav = sum(metrics._excluded_cost.values())
    print(f"[cost check] step={step_total:.0f} actual={actual_total:.0f} "
        f"ratio={step_total / max(actual_total, 1e-9):.3f} controllable={metrics.global_cost_snapshot():.0f} unavoidable={unav:.0f}")


# Information for the last print after a run
#TOT - counts vehicles that have been successfully inserted into the network at some point
#ACT — vehicles currently running in the network (inserted, not yet arrived).
#BUF — vehicles whose depart time has passed but haven't been successfully inserted yet. SUMO retries these every step; they sit in the buffer until an insertion succeeds or the simulation ends.