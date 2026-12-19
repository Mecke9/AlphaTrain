"""
metrics.py
==========
Tracks per-vehicle and episode-level delay and societal cost metrics
for the RL training loop.

Supports:
- Step-level per-vehicle rewards (for decentralised execution)
- Global step reward (for centralised critic in CTDE)
- Episode-level metric accumulation
- CSV logging across all training and evaluation episodes

Typical usage in traci_simulation.py:

    from alphatrain.sim.metrics import EpisodeMetrics

    # Once before training loop
    metrics = EpisodeMetrics()

    # Each episode — after vehicles are generated
    metrics.setup(vehicles)

    # Each simulation step
    per_agent_rewards = metrics.step_rewards(timetable.delays)
    # OR for global critic:
    # global_reward = sum(per_agent_rewards.values())

    # Each episode end
    metrics.compute(vehicles)
    metrics.log_episode(episode=episode, mode="training")

    # Once after all training
    metrics.write_csv("metrics.csv")

CSV structure:
    Episode | Type               | Delay (s) | Societal Cost (SEK)
    --------|--------------------|-----------|--------------------
    0       | route_id/vehicleID | 120.0     | 4.72
    0       | Total              | 890.0     | 31.44
    1       | ...
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict

from alphatrain.scenario.schedule_generator import ScheduledVehicle 
from alphatrain.scenario.vehicle_types import CARGO_TYPES, PASSENGER_VTYPES
from alphatrain.config.difficulty import WORK_RATIO_RANGE

# ============================================================================
# Cost constants
# ============================================================================

PRIVATE_PASSENGER_COST_PER_HOUR: float = 330 # SEK/passengerhour Based on ASEK table 9.13 "Privat långväga resor"
WORK_PASSENGER_COST_PER_HOUR: float = 1157 # SEK/passengerhour Based on ASEK table 9.13 "Tjänst långväga resor"


# Cargo now has multiple sub-types with distinct rates instead of one flat rate.
CARGO_RATE_BY_TYPE: Dict[str, float] = {
    "bulk_low":    0.33, #rundvirke
    "industrial": 2.54, # träprodukter
    "process":     8.35, # kemikalier
    "high_value":       78.19, # Maskiner
} # All values in SEK/ton and hour. Based on ASEK table 10.3 

if set(CARGO_RATE_BY_TYPE) != set(CARGO_TYPES):
    raise ValueError("CARGO_RATE_BY_TYPE and vehicle_types.CARGO_TYPES have drifted apart")
_DEFAULT_CARGO_RATE: float = CARGO_RATE_BY_TYPE["bulk_low"]

# Default work/leisure split used only if a vehicle doesn't carry its own work_ratio.
_DEFAULT_WORK_RATIO: float = 0.5

MAX_COST_RATE: float = max(WORK_PASSENGER_COST_PER_HOUR, *CARGO_RATE_BY_TYPE.values())


HIGH_COST_THRESHOLD: float = 0.5 * MAX_COST_RATE  # tune this multiplier

# Helper functions

def passenger_blended_rate(work_ratio: Optional[float]) -> float:
    """SEK/hour for a passenger train given its work/leisure passenger split."""
    wr = _DEFAULT_WORK_RATIO if work_ratio is None else min(1.0, max(0.0, work_ratio))
    return wr * WORK_PASSENGER_COST_PER_HOUR + (1.0 - wr) * PRIVATE_PASSENGER_COST_PER_HOUR


MAX_PASSENGER_RATE: float = passenger_blended_rate(WORK_RATIO_RANGE[1])
MAX_CARGO_RATE: float = max(CARGO_RATE_BY_TYPE.values())

def cargo_rate_for(cargo_type: Optional[str]) -> float:
    return CARGO_RATE_BY_TYPE.get(cargo_type, _DEFAULT_CARGO_RATE)

def cost_rate_for(
    vtype_id: str,
    *,
    work_ratio: Optional[float] = None,
    cargo_type: Optional[str] = None,
) -> float:
    """
    SEK/hour rate for a vehicle. Passenger vtypes blend work/leisure cost via
    work_ratio; cargo_train looks up cargo_type in CARGO_RATE_BY_TYPE.
    """
    if vtype_id == "cargo_train":
        return cargo_rate_for(cargo_type)
    if vtype_id not in PASSENGER_VTYPES:
        raise ValueError(f"cost_rate_for: unrecognized vtype_id '{vtype_id}'")
    return passenger_blended_rate(work_ratio)


# ============================================================================
# Data classes
# ============================================================================

@dataclass
class VehicleMetrics:
    vehicle_id:     str
    route_id:       str
    vtype_id:       str
    route_type:     str
    total_delay_s:  float
    total_load:     int     # total passengers (#) or cargo (kg) summed across stops
    societal_cost:  float   # SEK
    unavoidable_delay: int = 0
    unavoidable_cost: float = 0.0
    cargo_type:     Optional[str] = None  # None for passenger vtypes
    cost_rate:      float = 0.0           # SEK per (load-unit * hour) -- self._rates[vid],
                                           # i.e. cargo rate by sub-type or blended
                                           # passenger work/leisure rate. Load-unit is
                                           # tons for cargo, passengers for passenger vtypes.
    completed:      bool = False          # True iff this vehicle appeared in SUMO's
                                           # getArrivedIDList() at some point this episode --
                                           # i.e. actually reached its final stop, as opposed
                                           # to timing out, getting stuck, or never departing.
    


@dataclass
class EpisodeMetrics:
    """
    Tracks metrics across an entire training/evaluation run.
    Call setup() at the start of each episode, step_rewards() each step,
    compute() + log_episode() at episode end, and write_csv() after all episodes.
    """

    vehicle_metrics: Dict[str, VehicleMetrics]  = field(default_factory=dict)
    episode_log:     List[Dict]                  = field(default_factory=list)

    # Internal per-episode state — populated by setup()
    _vtypes:            Dict[str, str]   = field(default_factory=dict, repr=False)
    _route_ids:         Dict[str, str]   = field(default_factory=dict, repr=False)
    _route_types:       Dict[str, str]   = field(default_factory=dict, repr=False)
    _prev_delays:       Dict[str, float] = field(default_factory=dict, repr=False)
    _cumulative_cost:   Dict[str, float] = field(default_factory=dict, repr=False)
    _cumulative_delay:  Dict[str, float] = field(default_factory=dict, repr=False)
    _pending_cost:      Dict[str, float] = field(default_factory=dict, repr=False)#Delay costs based on step_rewards that have been acccumulated and not applied since the last action

    # -------------------------------------------------------------------------
    # Episode setup
    # -------------------------------------------------------------------------

    def setup(self, vehicles: List[ScheduledVehicle]) -> None:
        """ """
        self.vehicle_metrics = {}
        

        self._total_bookings: Dict[str, int] = {
            v.vehicle_id: v.total_bookings for v in vehicles
        }
        self._stop_alightings: Dict[str, List[int]] = {
            v.vehicle_id: [
                (s.alighting or 0) for s in v.stops]
            for v in vehicles
        }
        self._last_platform:   Dict[str, int]   = {v.vehicle_id: -1 for v in vehicles}
        self._vtypes:          Dict[str, str]   = {v.vehicle_id: v.vtype_id   for v in vehicles}
        self._route_ids:       Dict[str, str]   = {v.vehicle_id: v.route_id   for v in vehicles}
        self._route_types:     Dict[str, str]   = {v.vehicle_id: v.route_type for v in vehicles}
        self._prev_delays:     Dict[str, float] = {v.vehicle_id: 0.0 for v in vehicles}
        self._cumulative_cost: Dict[str, float] = {v.vehicle_id: 0.0 for v in vehicles}
        self._cumulative_delay:Dict[str, float] = {v.vehicle_id: 0.0 for v in vehicles}
        self._pending_cost: Dict[str, float] = {v.vehicle_id: 0.0 for v in vehicles}
        # Per-vehicle mirror of _global_cumulative_cost -- see
        # accumulate_controllable_cost()/refund_excluded_controllable()/
        # controllable_cost_snapshot() below. Used to build the "own cost"
        # half of the blended reward in MAPPOTrainer.compute_gae().
        self._controllable_cost: Dict[str, float] = {v.vehicle_id: 0.0 for v in vehicles}
        # NEW — resolved once per vehicle; rate now depends on work_ratio/cargo_type, not just vtype_id
        self._rates: Dict[str, float] = {
            v.vehicle_id: cost_rate_for(v.vtype_id, work_ratio=v.work_ratio, cargo_type=v.cargo_type)
            for v in vehicles
        }

        self._global_cumulative_cost: float = 0.0   
        self._zero_load_delay = {v.vehicle_id: 0.0 for v in vehicles}
        self._excluded_cost  = {v.vehicle_id: 0.0 for v in vehicles}
        self._excluded_delay = {v.vehicle_id: 0.0 for v in vehicles}
        self._last_delta_s   = {v.vehicle_id: 0.0 for v in vehicles}
    # -------------------------------------------------------------------------
    # Current active load getter
    # -------------------------------------------------------------------------


    def active_load(self, vid: str) -> int:
        """
        Active load at the current segment — total bookings minus all
        passengers/cargo that have already alighted at visited stops.
        """
        last_platform = self._last_platform[vid]

        alighted = sum(self._stop_alightings[vid][:last_platform + 1])
        return max(0, self._total_bookings[vid] - alighted)

    # -------------------------------------------------------------------------
    # Step-level rewards
    # -------------------------------------------------------------------------
    def accumulate_global_cost(self, per_agent_rewards: Dict[str, float]) -> None:
        """
        Running, never-reset-within-episode total of system-wide cost, built
        from the same per-agent reward dict step_rewards() produces — summed
        rather than routed into individual _pending_cost buckets. Doesn't
        touch step_rewards()/_pending_cost/accumulate_pending_cost() at all,
        so a future run can still use pure per-agent reward by having
        close_option() read empty_pending_cost(vid) instead of this.
        """
        self._global_cumulative_cost += -sum(per_agent_rewards.values())

    def global_cost_snapshot(self) -> float:
        """Getter of the global cumulated cost at this time step"""
        return self._global_cumulative_cost

    def accumulate_controllable_cost(self, per_agent_rewards: Dict[str, float]) -> None:
        """
        Per-vehicle mirror of accumulate_global_cost() -- same source dict,
        same -r accumulation, just kept per-vid instead of summed into one
        global total. Paired with refund_excluded_controllable() the same
        way accumulate_global_cost() is paired with refund_excluded(), so
        "what counts as this vehicle's own controllable cost" uses exactly
        the same exclusion definition as the existing global term, rather
        than a separately-invented one.
        """
        for vid, r in per_agent_rewards.items():
            self._controllable_cost[vid] += -r

    def controllable_cost_snapshot(self, vid: str) -> float:
        """Per-vehicle mirror of global_cost_snapshot() -- this vehicle's
        own running controllable-cost total at this point in the episode."""
        return self._controllable_cost.get(vid, 0.0)

    def step_reward_vehicle(self, vid: str, delay_now: float) -> float:
        """
        Computes reward for a single vehicle for the current step.
        Updates cumulative accumulators.
        """
        delay_prev = self._prev_delays[vid]
        delta_s    = max(0.0, delay_now - delay_prev)
        self._last_delta_s[vid] = delta_s
        delta_h    = delta_s / 3600.0

        rate = self._rates[vid]   # step_reward_vehicle
        load = self.active_load(vid)
        if load == 0:
            self._zero_load_delay[vid] += delta_s
        cost = delta_h * load * rate

        self._cumulative_cost[vid]  += cost
        self._cumulative_delay[vid] += delta_s
        self._prev_delays[vid]       = delay_now

        return -cost


    def step_rewards(self, delays: Dict[str, float], last_platform: Dict[str, int]) -> Dict[str, float]:
        """
        Computes per-vehicle step rewards for all active vehicles.
        last_platform: current stop segment index per vehicle, computed in traci_simulaton.py.
        """
        self._last_platform.update(last_platform)
        return {
            vid: self.step_reward_vehicle(vid, delays.get(vid, 0.0))
            for vid in self._total_bookings
        }

    def global_step_reward(self, delays: Dict[str, float], last_platform: Dict[str, int]) -> float:
        """
        Global step reward — sum of all per-vehicle step rewards.
        Convenience wrapper for the centralised critic target in CTDE.

        NOTE: calls step_rewards internally — do not call both in the same step.
        """
        return sum(self.step_rewards(delays, last_platform).values())

    # -------------------------------------------------------------------------
    # Step-level reward feedback for the actors' policy networks considering the irregular nature of rewards
    # -------------------------------------------------------------------------
    def accumulate_pending_cost(self, per_agent_rewards: Dict[str, float]) -> Dict[str, float]:
        """
        Adds this step's per-vehicle cost to each vehicle's running total since
        its last action. Returns the current snapshot — does not reset. 
        This is where the negative reward is calculated, and not simply the positive cost
        """
        for vid, r in per_agent_rewards.items():
            self._pending_cost[vid] += -r  # step_reward_vehicle returns -cost
        return dict(self._pending_cost)

    def empty_pending_cost(self, vid: str) -> float:
        """Consumes and resets vid's pending cost, returning it as a reward (-cost)."""
        cost = self._pending_cost.get(vid, 0.0)
        self._pending_cost[vid] = 0.0
        return -cost
    # -------------------------------------------------------------------------
    # Episode-level metrics
    # -------------------------------------------------------------------------

    def compute(self, vehicles: List[ScheduledVehicle]) -> None:
        """
        Finalises episode metrics from cumulative accumulators.
        Call once after the simulation loop ends.
        """
        for v in vehicles:
            vid = v.vehicle_id
            self.vehicle_metrics[vid] = VehicleMetrics(
                vehicle_id    = vid,
                route_id      = self._route_ids.get(vid, ""),
                vtype_id      = self._vtypes.get(vid, ""),
                route_type    = self._route_types.get(vid, ""),
                total_delay_s = self._cumulative_delay.get(vid, 0.0),
                total_load = self._total_bookings.get(vid, 0),
                societal_cost = self._cumulative_cost.get(vid, 0.0),
                unavoidable_delay = int(self._excluded_delay.get(vid, 0.0)),
                unavoidable_cost = self._excluded_cost.get(vid, 0.0),
            )

    def refund_excluded(self, vid: str, step_reward: float) -> None:
        """
        Called once per step for any vehicle whose delay this step shouldn't
        count toward the reward-facing global cost pool — either because it's
        dwelling at a scheduled stop (currently_stopped) or under a
        disturbance-driven forced hold. Same reasoning covers both: the agent
        has no action that shortens a scheduled dwell or ends a malfunction
        hold, so charging either against the policy teaches nothing useful.
        step_reward is this vid's entry from step_rewards() this step (already
        -cost); adding it back exactly cancels accumulate_global_cost()'s
        earlier += -step_reward for this vid. _cumulative_cost/_cumulative_delay
        stay untouched — true cost is still reported either way.
        """
        self._global_cumulative_cost += step_reward
        self._excluded_cost[vid]  += -step_reward               # step_reward is -cost
        self._excluded_delay[vid] += self._last_delta_s.get(vid, 0.0)

    def refund_excluded_controllable(self, vid: str, step_reward: float) -> None:
        """Per-vehicle mirror of refund_excluded() -- cancels this vid's own
        contribution from accumulate_controllable_cost() for a step where
        vid was dwelling at a scheduled stop or under a forced hold. Call
        alongside refund_excluded() for the same (vid, step_reward) pair,
        from the same exclusion check -- not a second, independently
        re-derived one."""
        self._controllable_cost[vid] += step_reward
    # -------------------------------------------------------------------------
    # Episode-level aggregates
    # -------------------------------------------------------------------------

    @property
    def total_delay(self) -> float:
        """Total delay across all vehicles for the episode in seconds."""
        return sum(m.total_delay_s for m in self.vehicle_metrics.values())

    @property
    def total_societal_cost(self) -> float:
        """Total societal cost across all vehicles for the episode in SEK."""
        return sum(m.societal_cost for m in self.vehicle_metrics.values())

    def per_vehicle_delay(self) -> Dict[str, float]:
        """Per-vehicle total delay in seconds — for evaluation plots."""
        return {vid: m.total_delay_s for vid, m in self.vehicle_metrics.items()}

    def per_vehicle_cost(self) -> Dict[str, float]:
        """Per-vehicle total societal cost in SEK — for evaluation plots."""
        return {vid: m.societal_cost for vid, m in self.vehicle_metrics.items()}

    # -------------------------------------------------------------------------
    # Compute actual realised delays and not just stepwise 
    # -------------------------------------------------------------------------

    def compute_actual(self, vehicles: List[ScheduledVehicle], timetable, static_data: Dict,
                        arrived_vehicle_ids: Set[str]) -> None:
        """
        Computes episode metrics using actual realised delays from the final
        working timetable compared to nominal at the last stop of each vehicle.
        Total delay = delay at final stop (retirement delay).
        Societal cost = sum of delay costs weighted by active load at each stop.

        arrived_vehicle_ids: every vid SUMO's getArrivedIDList() has reported
        at any point this episode (accumulated in run_episode, mirroring
        departed_ever) -- vid in this set means the vehicle actually reached
        its final stop, as opposed to timing out at the horizon, getting
        stuck, or never departing at all. Sets VehicleMetrics.completed.
        """
        for v in vehicles:
            vid       = v.vehicle_id
            route_id  = v.route_id
            edges     = static_data["routes"][route_id]["edges"]   # use route_id directly, no dict needed
            route_stops = static_data["route_stops"].get(route_id, [])
            rate = self._rates.get(vid) or cost_rate_for(v.vtype_id, work_ratio=v.work_ratio, cargo_type=v.cargo_type)

            total_cost = 0.0
            remaining  = v.total_bookings
            floor      = 0  # local, resets per vehicle — route_stops is already in traversal order

            previous_delay = 0.0

            for i, stop in enumerate(route_stops):
                platform_edge = static_data["bus_stops"][stop["stop_id"]]["edge"]
                edge_idx = next((j for j in range(floor, len(edges)) if edges[j] == platform_edge), None)
                if edge_idx is None:
                    continue
                floor = edge_idx  # advance floor so the next stop can't match this same occurrence again

                delay_s  = max(0.0, timetable.working[vid][edge_idx] - timetable.nominal[vid][edge_idx]) 
                new_delay = max(0.0, delay_s - previous_delay)  
                delay_h  = new_delay / 3600.0
                total_cost += delay_h * remaining * rate
                remaining  -= (v.stops[i].alighting or 0)

                previous_delay = delay_s
                
            final_stop = route_stops[-1]
            final_edge = static_data["bus_stops"][final_stop["stop_id"]]["edge"]
            final_idx  = next((j for j in range(floor, len(edges)) if edges[j] == final_edge), None)
            
            if final_idx is not None:
                total_delay_s = max(0.0, timetable.working[vid][final_idx] - timetable.nominal[vid][final_idx])
            else:
                print("CANT FIND ANYTHING")
                total_delay_s = 0.0

            self.vehicle_metrics[vid] = VehicleMetrics(
                vehicle_id    = vid,
                route_id      = route_id,
                vtype_id      = v.vtype_id,
                route_type    = v.route_type,
                total_delay_s = total_delay_s,
                total_load    = v.total_bookings,
                societal_cost = total_cost,
                unavoidable_delay = int(self._excluded_delay.get(vid, 0.0)),
                unavoidable_cost = self._excluded_cost.get(vid, 0.0),
                cargo_type    = getattr(v, "cargo_type", None),
                cost_rate     = rate,
                completed     = vid in arrived_vehicle_ids,
            )
        
    def apply_full_horizon_penalty(
        self,
        vehicles: List[ScheduledVehicle],
        time_horizon_s: float,
        departed_vehicle_ids: Set[str],
    ) -> None:
        """
        For any scheduled vehicle never inserted into the simulation this
        episode, overwrite its VehicleMetrics entry (already built by
        compute_actual — near-zero, since it never moved) with the full
        delay from its scheduled departure time to the end of the horizon, at
        full load. Must run AFTER compute_actual(), since compute_actual()
        unconditionally rebuilds self.vehicle_metrics[vid] for every vehicle.
        """
        for v in vehicles:
            vid = v.vehicle_id
            if vid in departed_vehicle_ids:
                continue

            existing = self.vehicle_metrics.get(vid)
            if existing is None:
                continue   # compute_actual should always run first

            missed_s = max(0.0,time_horizon_s - v.depart_s)
            rate     = self._rates.get(vid) or cost_rate_for(
                v.vtype_id, work_ratio=v.work_ratio, cargo_type=v.cargo_type
            )
            load = v.total_bookings

            existing.total_delay_s = missed_s
            self._cumulative_delay[vid] = missed_s
            existing.societal_cost = (missed_s / 3600.0) * load * rate 
            self._cumulative_cost[vid] = existing.societal_cost

    def add_shared_cost(self, vid: str, cost: float) -> None:
        """
        Adds an externally-attributed cost directly into vid's pending
        cost, picked up at the next empty_pending_cost() call — same
        accumulator accumulate_pending_cost() writes into, just from a
        source other than this vehicle's own step-level delay.
        """
        self._pending_cost[vid] += cost


    # -------------------------------------------------------------------------
    # Episode logging
    # -------------------------------------------------------------------------

    def log_episode(self, episode: int, mode: str = "training",
                     n_vehicle_stop_disturbances: int = 0, n_infra_block_disturbances: int = 0, n_unique_conflicts: int = 0) -> None:
        """
        Appends episode results to the in-memory log.
        Call once per episode after compute().

        n_vehicle_stop_disturbances / n_infra_block_disturbances: the
        DisturbanceConfig counts (n_vehicle_stops / n_infra_blocks) this
        episode was sampled with (see difficulty.sample_disturbance()) --
        configured, not independently verified against what
        DisturbanceManager actually triggered.
        mode: "training" or "evaluation"
        """
        label = (f"Training episode {episode}"
                 if mode == "training"
                 else f"Evaluation episode {episode}")

        n_vehicles = len(self.vehicle_metrics)
        total_cost = round(self.total_societal_cost, 2)
        unavoidable_cost = round(sum(m.unavoidable_cost for m in self.vehicle_metrics.values()), 2)
        excess_cost = total_cost - unavoidable_cost   # cost attributable to the policy, not the disturbance itself

        self.episode_log.append({
            "label":   label,
            "episode": episode,
            "vehicles": {
                vid: (
                    round(m.total_delay_s, 1), round(m.societal_cost, 2), m.route_id,
                    m.vtype_id, m.cargo_type, m.total_load, round(m.cost_rate, 2),
                    int(m.completed),
                )
                for vid, m in self.vehicle_metrics.items()
            },
            "unavoidable_per_vehicle": {
                vid: (m.unavoidable_delay, round(m.unavoidable_cost, 2))
                for vid, m in self.vehicle_metrics.items()
                if m.unavoidable_delay > 0     # only log disturbed vehicles
            },
            "total_delay":        round(self.total_delay, 1),
            "total_cost":         total_cost,
            "unavoidable_delay":  sum(m.unavoidable_delay for m in self.vehicle_metrics.values()),
            "unavoidable_cost":   unavoidable_cost,
            "completion_ratio":   (
                sum(1 for m in self.vehicle_metrics.values() if m.completed) / n_vehicles
                if n_vehicles else 0.0
            ),
            "n_vehicles": n_vehicles,
            # Vehicle-invariant cost -- excess cost per vehicle, SEK. Removes
            # the "more vehicles this episode = more total cost" confound,
            # but NOT confounded-by-fleet-composition -- a run with pricier
            # cargo mixes or heavier passenger load will still read higher
            # here even at identical delay outcomes. Keep alongside
            # total_cost (not a replacement) for exactly that reason.
            "vehicle_invariant_cost": (excess_cost / n_vehicles) if n_vehicles else 0.0,
            # Episode-invariant cost fraction -- bounded [0, 1] regardless of
            # vehicle count, load, cost rate, or type mix, since numerator
            # and denominator scale together with all of those. 0 = all cost
            # was unavoidable (policy performed perfectly given the
            # disturbances); approaches 1 as more of the cost becomes
            # policy-attributable. Defined as 0.0 (not NaN) when total_cost
            # is itself 0 -- no cost at all is the best possible outcome.
            "cost_fraction": (excess_cost / total_cost) if total_cost else 0.0,
            "n_vehicle_stop_disturbances": n_vehicle_stop_disturbances,
            "n_infra_block_disturbances": n_infra_block_disturbances,
            "n_unique_conflicts": n_unique_conflicts,
        })

    # -------------------------------------------------------------------------
    # CSV writer
    # -------------------------------------------------------------------------

    def write_csv(self, path: str) -> None:
        """
        Writes all logged episodes to a CSV file.
        Call once after all training/evaluation is complete.

        CSV structure:
            Episode | Type               | Delay (s) | Societal Cost (SEK) | Unavoidable Delay (s) | Unavoidable Cost (SEK) | Vehicle Type | Cargo Type | Load | Cost Rate (SEK per load-hour)
            --------|--------------------|-----------|----------------------|-----------------------|-------------------------|--------------|------------|------|-------------------------------
            0       | route_id/vehicleID | 120.0     | 4.72                 | 0                     | 0.0                     | cargo_train  | process    | 340  | 8.35
                    |        .           |           |                      |                       |                         |              |            |      |
                    |        .           |           |                      |                       |                         |              |            |      |
            0       | Total              | 890.0     | 31.44                |                        |                         |              |            |      |

        Vehicle Type / Cargo Type / Load / Cost Rate let you tell, per row,
        whether a given vehicle's cost came from a high-value cargo run at
        low delay or a cheap bulk run at high delay -- same total SEK figure
        can come from very different combinations of the two. Cargo Type is
        blank for passenger vtypes. Cost Rate is SEK per (load-unit * hour) --
        tons for cargo, passengers for passenger vtypes -- i.e. the same
        `rate` used internally to compute Societal Cost, so
        Societal Cost = Cost Rate * Load * Delay(hours), and Cost Rate alone
        already answers "was this an expensive or cheap train" independent
        of how much it got delayed.

        Completed is 1 if the vehicle reached its final stop (appeared in
        SUMO's getArrivedIDList()) at any point this episode, 0 otherwise --
        0 covers both "got stuck/timed out after departing" and "never
        departed at all". On the Total row, this column instead holds the
        episode's completion ratio (completed vehicles / total vehicles).

        Vehicles / Vehicle-Invariant Cost / Cost Fraction / Vehicle Stop
        Disturbances / Infra Block Disturbances are episode-level only --
        blank on per-vehicle rows, populated on the Total row.
        Vehicle-Invariant Cost = (Societal Cost - Unavoidable Cost) / Vehicles,
        SEK per vehicle -- removes the "more vehicles = more total cost"
        confound when comparing episodes of different fleet sizes, but still
        moves with fleet composition (load, cost rate, type mix). Cost
        Fraction = (Societal Cost - Unavoidable Cost) / Societal Cost,
        bounded [0, 1] regardless of vehicle count, load, cost rate, or type
        mix -- 0 means all cost was unavoidable given the disturbances (best
        possible outcome), approaching 1 as more of the cost becomes
        policy-attributable. Vehicle Stop / Infra Block Disturbances are the
        DisturbanceConfig counts this episode was sampled with -- configured,
        not independently verified against what actually triggered.
        """
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            # Header row — written once at top of file
            writer.writerow([
                "Episode", "Type", "Delay (s)", "Societal Cost (SEK)",
                "Unavoidable Delay (s)", "Unavoidable Cost (SEK)",
                "Vehicle Type", "Cargo Type", "Load", "Cost Rate (SEK per load-hour)",
                "Completed", "Vehicles", "Vehicle-Invariant Cost (SEK)", "Cost Fraction",
                "Vehicle Stop Disturbances", "Infra Block Disturbances",
            ])

            for entry in self.episode_log:
                # Per-vehicle rows
                for vid, (delay, cost, route_id, vtype_id, cargo_type, load, cost_rate, completed) in entry["vehicles"].items():
                    writer.writerow([
                        entry["label"],
                        f"{vid}",
                        delay,
                        cost,
                        entry["unavoidable_per_vehicle"].get(vid, (0, 0.0))[0],
                        entry["unavoidable_per_vehicle"].get(vid, (0, 0.0))[1],
                        vtype_id,
                        cargo_type or "",
                        load,
                        cost_rate,
                        completed,
                        "", "", "", "", "",
                    ])
                # Total row for episode -- vehicle-level columns left blank,
                # not meaningful summed/averaged across a mixed fleet.
                # Completed holds the episode's completion ratio here instead.
                writer.writerow([
                    entry["label"],
                    "Total",
                    entry["total_delay"],
                    entry["total_cost"],
                    entry["unavoidable_delay"],
                    entry["unavoidable_cost"],
                    "", "", "", "",
                    round(entry["completion_ratio"], 4),
                    entry["n_vehicles"],
                    round(entry["vehicle_invariant_cost"], 2),
                    round(entry["cost_fraction"], 4),
                    entry["n_vehicle_stop_disturbances"],
                    entry["n_infra_block_disturbances"],
                ])