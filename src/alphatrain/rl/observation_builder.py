import numpy as np

from alphatrain.actions.actions import mask_to_array 
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING
from dataclasses import dataclass

from alphatrain.config.difficulty import MAX_INFRA_PER_BRANCH
 


# ============================================================================
# Global variables that can be tuned
# ============================================================================
# Adjust to whatever your demand_bookings config actually samples up to
# (cfg.demand_bookings["passengers"]["max"] / ["cargo"]["max"]). Used only to
_NO_OPPONENT = -1.0
_NO_OPPONENT_SPEED_DIFF = -2.0

_TTC_NORM_S = 1200.0  # 20 min compromise scale for ttc_to_conflict / min_ttc

DELAY_NORM_S = 3600  # more delay than this and the last vehicle won't complete its route

_CENTRAL_ZONE_NAME = "Nassjo_central"
_CENTRAL_ZONE_CONGESTION_MULT = 1.5  # Nassjo_central sees more than an even 1/n_zones share of traffic


_CMD_SUMO  = 0.0
_CMD_HELD  = 1.0
_CMD_NONE = -1.0
_INFRA_ID  = "__infrastructure__"


def _cmd_state(block_manager, vid: str) -> float:
    """HELD if the last speed command was 0.0, otherwise SUMO control (released or never commanded)."""
    return _CMD_HELD if block_manager._cmd.get(vid) == 0.0 else _CMD_SUMO

@dataclass(frozen=True)
class ObservationNorms:
    cost_flow_norm:            float
    own_conflict_count_norm:   float
    zone_vehicle_count_norm:   Dict[str, float]
    zone_conflict_count_norm:  Dict[str, float]
    zone_cost_sum_norm:        Dict[str, float]
    ttc_norm_s:                 float = _TTC_NORM_S


def build_observation_norms(
    n_vehicles:               int,                  # this episode's total scheduled vehicles
    zones:                    List[str],
    infra_blocks_per_branch:  int,                  # this episode's realized closures on the most-closed branch
    max_rates:                Tuple[float, float],  # (max_passenger_rate, max_cargo_rate) SEK/unit/hour
    max_loads:                Tuple[float, float],  # (max_passenger_load, max_cargo_load) units
) -> ObservationNorms:
    max_passenger_rate, max_cargo_rate = max_rates
    max_passenger_load, max_cargo_load = max_loads
    cost_flow_norm = max(
        max_passenger_rate * max_passenger_load,
        max_cargo_rate * max_cargo_load,
    )

    # own_conflict_count sums 0.5 per vehicle-vehicle conflict and 1.0 per
    # vehicle-infra conflict -- ceiling is every other vehicle in the sim
    # at 0.5 each, plus this episode's closures on one branch at 1.0 each.
    own_conflict_count_norm = max(1.0, n_vehicles / 2.0 + infra_blocks_per_branch)

    n_zones = max(1, len(zones))
    base_zone_vehicle_norm = n_vehicles / n_zones
    zone_vehicle_count_norm = {
        z: max(1.0, base_zone_vehicle_norm * (_CENTRAL_ZONE_CONGESTION_MULT if z == _CENTRAL_ZONE_NAME else 1.0))
        for z in zones
    }
    zone_conflict_count_norm = {
        z: max(1.0, v * own_conflict_count_norm) for z, v in zone_vehicle_count_norm.items()
    }
    zone_cost_sum_norm = {
        z: cost_flow_norm * v for z, v in zone_vehicle_count_norm.items()
    }

    return ObservationNorms(
        cost_flow_norm=cost_flow_norm,
        own_conflict_count_norm=own_conflict_count_norm,
        zone_vehicle_count_norm=zone_vehicle_count_norm,
        zone_conflict_count_norm=zone_conflict_count_norm,
        zone_cost_sum_norm=zone_cost_sum_norm,
    )

# ============================================================================
# ObservationBuilder
# ============================================================================
#
# Instantiated once per step in traci_simulation.py, mirroring ActionExecutor's
# (context_static, context_dynamic) pattern. Reads from block_manager's
# safety_states, timetable, and metrics — owns no state of its own.
#
# context_static must additionally contain (built once per episode, from
# `vehicles` and `static_data["vehicle_types"]`):
#
#   "vehicle_cost_rate"  : Dict[str, float]  -- vid -> cost rate (SEK/unit/hour),
#                                                pulled from metrics.py's rate
#                                                constants per vtype
#   "vehicle_speed_norm" : Dict[str, float]  -- vid -> vtype max_speed, normalized
#                                                against the network-wide max
#   "time_horizon_s"     : float             -- episode length, pads ttc_to_conflict
#                                                and swap_margin_s
#
# context_dynamic must additionally contain:
#   "metrics"      : EpisodeMetrics
#   "current_time" : float
#   "veicle_zone"  : dict
#   "all_conflicts": dict


class ObservationBuilder:
    def __init__(self, context_static: dict, context_dynamic: dict):
        self.static  = context_static
        self.dynamic = context_dynamic

    def build_stats(self, vid: str) -> dict:
        """
        Order-invariant per-vehicle fields used for global state.

        Excludes action_mask and next_block_free entirely -- both are
        produced by block_manager._evaluate() and are only known for a
        vehicle once its turn comes up in this round's sequential loop.
        """
        timetable = self.dynamic["timetable"]
        metrics   = self.dynamic["metrics"]
        conflicts = self.dynamic["conflicts"]
        block_manager = self.dynamic["block_manager"]
        horizon   = self.static["time_horizon_s"]

        route_edges = self.static["route_edges"][vid]
        edge_idx    = self.dynamic["vehicle_edge_index"].get(vid, 0)
        own_speed_norm = self.static["vehicle_speed_norm"][vid]

        own_cmd_hold = _cmd_state(block_manager,vid)
        opp_cmd_hold = _CMD_NONE

        conflict_entry  = conflicts.get(vid)
        ttc_to_conflict = horizon

        if conflict_entry is None:
            opponent_effective_cost_rate = -1.0
            opponent_delay               = -1.0
            speed_diff                   = _NO_OPPONENT_SPEED_DIFF
        else:
            _, entry_s, conflict_vid = conflict_entry
            ttc_to_conflict = entry_s
            if conflict_vid != _INFRA_ID:
                opp_cmd_hold = _cmd_state(block_manager, conflict_vid)
                opponent_effective_cost_rate = (self.static["vehicle_cost_rate"][conflict_vid]
                                                * metrics.active_load(conflict_vid))
                opponent_delay = timetable.absolute_delays.get(conflict_vid, 0.0)
                speed_diff = own_speed_norm - self.static["vehicle_speed_norm"][conflict_vid]
            else:
                opponent_effective_cost_rate = 0.0
                opponent_delay               = 0.0
                speed_diff                   = own_speed_norm

        zone = self.dynamic["vehicle_zone"].get(vid)
        zone_idx = self.static["zone_to_idx"].get(zone, -1)

        return {
            "delay":                        timetable.absolute_delays.get(vid, 0.0), 
            "time_left":                    min(max(0.0, timetable.expected_finish_s(vid) - self.dynamic["current_time"]) / horizon, 1.0),
            "forced_held":                  self.dynamic["forced_held"].get(vid, False),
            "effective_cost_rate":          self.static["vehicle_cost_rate"][vid] * metrics.active_load(vid),
            "speed_diff":                   speed_diff,
            "ttc_to_conflict":              ttc_to_conflict,
            "opponent_effective_cost_rate": opponent_effective_cost_rate,
            "opponent_delay":               opponent_delay,
            "zone_idx":                     zone_idx,
            "current_time":                 self.dynamic["current_time"],
            "own_conflict_count":           self.dynamic["all_conflicts"].get(vid, 0.0),
            "own_cmd_hold":                 own_cmd_hold,
            "opponent_cmd_hold":            opp_cmd_hold,
        }
    
    def build(self, vid: str, safety_state, stats: Optional[dict] = None) -> dict:
        """
        Full per-agent actor observation, taken at vid's own decision point
        this round. action_mask/forced_held/next_block_free reflect
        reservations already written by earlier vehicles in this round's
        ordering -- only valid for the vehicle whose turn it currently is.
        """
        obs = dict(stats) if stats is not None else self.build_stats(vid)
        obs["action_mask"] = safety_state.action_mask
        return obs


# ============================================================================
# Shared per-agent feature block
# ============================================================================
# Used both by the actor (obs_to_vector, full local observation) and by the
# critic (appended alongside the pooled global state so the critic can tell
# which agent is acting/closing).


def encode_agent_features(obs: dict, horizon: float, n_zones: int, norms: ObservationNorms) -> np.ndarray:
    opp_delay = (_NO_OPPONENT if obs["opponent_delay"] == _NO_OPPONENT
                 else np.tanh(obs["opponent_delay"] / DELAY_NORM_S))
    opp_cost_flow = (_NO_OPPONENT if obs["opponent_effective_cost_rate"] == _NO_OPPONENT
                      else np.tanh(obs["opponent_effective_cost_rate"] / norms.cost_flow_norm))

    zone_onehot = np.zeros(n_zones, dtype=np.float32)
    if obs["zone_idx"] != -1:
        zone_onehot[obs["zone_idx"]] = 1.0
    # CHANGE normalization of the cost rate?
    head = np.array([
        np.tanh(obs["delay"] / DELAY_NORM_S),
        np.tanh(obs["effective_cost_rate"] / norms.cost_flow_norm),
        float(obs["forced_held"]),
        _log_norm(obs["own_conflict_count"], norms.own_conflict_count_norm),
    ], dtype=np.float32)

    tail = np.array([
        obs["time_left"],
        obs["speed_diff"],
        opp_cost_flow,
        np.tanh(obs["ttc_to_conflict"] / norms.ttc_norm_s),
        opp_delay,
        obs["own_cmd_hold"],
        obs["opponent_cmd_hold"],
    ], dtype=np.float32)

    return np.concatenate([head, zone_onehot, tail])


def agent_feature_dim(n_zones: int) -> int:
    """n_head+n_zones+n_tail"""
    return 4 + n_zones + 7


# ============================================================================
# obs_to_vector (actor)
# ============================================================================
def encode_mask(obs: dict) -> np.array:
    return mask_to_array(obs["action_mask"]).astype(np.float32)

def obs_to_vector(obs: dict, horizon: float, n_zones: int, norms: ObservationNorms) -> np.ndarray:

    remaining_time = _remaining_time(obs["current_time"], horizon)

    return np.concatenate([
        encode_mask(obs),
        np.array([remaining_time], dtype=np.float32),
        encode_agent_features(obs, horizon, n_zones, norms),
    ])


def obs_vector_dim(n_zones: int) -> int:
    return 5 + 1 + agent_feature_dim(n_zones)  # 5 = mask dims (len(Action)); +1 remaining_time


def _remaining_time(current_time: float, horizon: float) -> float:
    """
    Single source of truth for remaining_time -- used both by
    build_global_state() (the critic's global-part scalar) and
    obs_to_vector() (the actor's copy).
    """
    return (horizon - current_time) / max(horizon, 1.0)


def _log_norm(x: float, expected_max: float) -> float:
    """
    Shared encoding for unbounded, right-skewed counts. log1p compresses the
    tail without flattening its gradient to zero the way a hard
    min(x/max, 1.0) clip would. Deliberately uncapped -- tune expected_max
    against your curriculum config rather than treating it as a hard
    ceiling.
    """
    return float(np.log1p(max(0.0, x)) / np.log1p(expected_max))


# ============================================================================
# Global (critic) state -- per-zone pooling + remaining_time
# ============================================================================


def _empty_zone_stats(horizon: float) -> dict:
    """Defaults for a zone with zero vehicles in it this step."""
    return {
        "vehicle_count": 0, "held_count": 0, "conflict_count": 0.0,
        "forced_hold_count": 0, "max_delay": 0.0, "max_cost_rate": 0.0,
        "sum_effective_cost_rate": 0.0, "min_ttc": horizon, "closed_blocks": 0,
    }


def _pool_zone(
    obs_by_vid:       Dict[str, dict],
    held_by_vid: Dict[str, bool],
    vids:             List[str],
    horizon:          float,
    closed_blocks:    int,
) -> dict:
    """
    Raw (un-normalized) aggregate over the vehicles currently in one zone --
    normalization/encoding happens later, in global_state_to_vector().

    next_free_by_vid carries each vehicle's most recently known
    safety_state.next_block_free. For a vehicle not yet evaluated this round
    that's last round's value; see update_global_state() for how a fresher
    value gets patched in as vehicles are evaluated during the round.
    """
    if not vids:
        return _empty_zone_stats(horizon)

    delays = [obs_by_vid[v]["delay"] for v in vids]
    costs  = [obs_by_vid[v]["effective_cost_rate"] for v in vids]
    ttcs   = [obs_by_vid[v]["ttc_to_conflict"] for v in vids]

    return {
        "vehicle_count":            len(vids),
        "held_count":               sum(1 for v in vids if held_by_vid.get(v, False)),
        "conflict_count":           sum(obs_by_vid[v]["own_conflict_count"] for v in vids),
        "forced_hold_count":        sum(1 for v in vids if obs_by_vid[v]["forced_held"]),
        "max_delay":                float(np.max(delays)),
        "max_cost_rate":            float(np.max(costs)),
        "sum_effective_cost_rate":  float(np.sum(costs)),
        "min_ttc":                  float(np.min(ttcs)),
        "closed_blocks":            int(closed_blocks),
    }


def build_global_state(
    context_static:   dict,
    context_dynamic:  dict,
    obs_by_vid:        Dict[str, dict],
    active_vehicles:   List[str],
    held_by_vid:  Dict[str, bool],
) -> dict:
    """
    Raw global state: per-zone pooling of the network plus remaining_time.
    Built once at the top of a round from data that's already fully known
    for every vehicle (build_stats() + next_free_by_vid's carried-forward
    values) -- update_global_state() patches next_block_blocked_count in
    place as fresher per-vehicle data arrives during the round.
    """
    zones   = context_static["zones"]
    horizon = context_static["time_horizon_s"]
    vehicle_zone = context_dynamic["vehicle_zone"]
    current_time = context_dynamic["current_time"]
    zone_closed_blocks = context_dynamic["zone_closed_blocks"]

    n_active = context_dynamic.get("n_active", len(active_vehicles))
    max_fleet = context_static.get("max_fleet")

    zone_groups: Dict[str, List[str]] = {z: [] for z in zones}
    for vid in active_vehicles:
        z = vehicle_zone.get(vid)
        if z in zone_groups:
            zone_groups[z].append(vid)

    per_zone = {z: _pool_zone(obs_by_vid, held_by_vid, zone_groups[z], horizon, zone_closed_blocks[z]) for z in zones}

    return {
        "zones":          zones,
        "per_zone":       per_zone,
        "remaining_time": _remaining_time(current_time, horizon),
        "active_fraction": n_active / max_fleet,
    }


def update_global_state(global_state: dict, zone: Optional[str], was_held: bool, is_held: bool) -> None:
    """
    Cheap in-place patch for the one zone field that's order-dependent
    within a round: next_block_blocked_count. Everything else in
    global_state (per-zone delay/cost/conflict/held aggregates,
    remaining_time) is already fully known before the round starts from
    build_stats()/all_conflicts and doesn't need patching mid-round.

    Call this right after block_manager._evaluate() produces a vehicle's
    fresh safety_state, comparing its carried-forward next_block_free
    (from vid_held) against the fresh one. No-op if the status didn't
    actually change, or if the vehicle's zone isn't tracked. Mutates
    global_state in place -- callers must re-derive the vector with
    global_state_to_vector() after calling this.
    """
    if zone is None or was_held == is_held:
        return
    zone_stats = global_state["per_zone"].get(zone)
    if zone_stats is None:
        return
    zone_stats["held_count"] += 1 if is_held else -1


def _encode_zone_stats(zone: str, stats: dict, horizon: float, norms: ObservationNorms) -> np.ndarray:
    vehicle_count = stats["vehicle_count"]
    return np.array([
        _log_norm(vehicle_count, norms.zone_vehicle_count_norm[zone]),
        (stats["held_count"] / vehicle_count) if vehicle_count else 0.0,
        _log_norm(stats["conflict_count"], norms.zone_conflict_count_norm[zone]),
        (stats["forced_hold_count"] / vehicle_count) if vehicle_count else 0.0,
        np.tanh(stats["max_delay"] / DELAY_NORM_S),
        np.tanh(stats["max_cost_rate"] / norms.cost_flow_norm),
        np.tanh(stats["sum_effective_cost_rate"] / norms.zone_cost_sum_norm[zone]),
        np.tanh(stats["min_ttc"] / norms.ttc_norm_s),
        float(stats["closed_blocks"] / MAX_INFRA_PER_BRANCH),
    ], dtype=np.float32)

def global_state_to_vector(global_state: dict, horizon: float, norms: ObservationNorms) -> np.ndarray:
    parts = [_encode_zone_stats(z, global_state["per_zone"][z], horizon, norms) for z in global_state["zones"]]
    parts.append(np.array([global_state["remaining_time"], global_state["active_fraction"]], dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)

def build_critic_input(global_vec: np.ndarray, obs: dict, horizon: float, n_zones: int, norms: ObservationNorms) -> np.ndarray:
    vec = np.concatenate([
        global_vec,
        encode_mask(obs),
        encode_agent_features(obs, horizon, n_zones, norms),
    ]).astype(np.float32)
    assert vec.shape[0] == critic_input_dim(n_zones), (vec.shape[0], critic_input_dim(n_zones))
    return vec


def global_state_dim(n_zones: int) -> int:
    """9 raw fields/zone + 1 network-wide (remaining_time)."""
    return 9 * n_zones + 2  # +1 remaining_time, +1 active_fraction


def critic_input_dim(n_zones: int) -> int:
    """global_state_to_vector() output concatenated with encode_agent_features()."""
    return global_state_dim(n_zones) + 5 + agent_feature_dim(n_zones)