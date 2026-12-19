from __future__ import annotations

import re
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING
if TYPE_CHECKING:
    from alphatrain.sim.block_manager import BlockManager
from alphatrain.sim.helper_functions import _parse_line_block
from alphatrain.scenario.schedule_generator import ScheduledVehicle
from alphatrain.config.difficulty import DisturbanceConfig, stochastic_round


# ============================================================================
# Dataclasses
# ============================================================================

@dataclass
class VehicleStoppage:
    """
    A vehicle is forced to stop for a fixed duration during its journey.

    Attributes:
        vehicle_id: ID of the vehicle to hold.
        start_time: Simulation second when the stoppage begins.
        duration:   How long (s) the vehicle is held.
    """
    vehicle_id: str
    start_time: int
    duration:   int


@dataclass
class InfrastructureBlock:
    """
    A block is closed to traffic for a window of simulation time.

    Attributes:
        block_id:   ID of the closed block.
        start_time: Simulation second when the closure begins.
        end_time:   Simulation second when the closure ends.
    """
    block_id:   str
    start_time: int
    end_time:   int


@dataclass
class EpisodeDisturbances:
    vehicle_stoppages:     List[VehicleStoppage]     = field(default_factory=list)
    infrastructure_blocks: List[InfrastructureBlock] = field(default_factory=list)


# ============================================================================
# Block ID helpers
# ============================================================================



def _forbidden_neighbors(block_id: str, all_block_ids: Set[str]) -> Set[str]:
    """
    Return blocks that cannot be chosen alongside block_id:
      1. Same segment, same direction, adjacent index (±1).
      2. Same segment, opposite direction, same index.
    """
    parsed = _parse_line_block(block_id)
    if parsed is None:
        return set()

    station_part, direction, dir_int, idx = parsed
    forbidden: Set[str] = set()

    # Rule 1 — consecutive same-direction blocks
    opposite_dir = "_t1_" if dir_int == 0 else "_t0_"
    same_prefix  = f"block_{station_part}{direction}"
    for delta in (-1, 1):
        candidate = f"{same_prefix}{idx + delta}"
        if candidate in all_block_ids:
            forbidden.add(candidate)

    # Rule 2 — opposite direction, same index
    opposite = f"block_{station_part}{opposite_dir}{idx}"
    if opposite in all_block_ids:
        forbidden.add(opposite)

    # Rule 3 — opposite direction, adjacent index: the stuck train sits on the other
    # direction's landing block
    for delta in (-1, 1):
        diag = f"block_{station_part}{opposite_dir}{idx + delta}"
        if diag in all_block_ids:
            forbidden.add(diag)

    return forbidden


# ============================================================================
# generate_disturbances
# ============================================================================

def generate_disturbances(
    vehicles:             List[ScheduledVehicle],
    branch_block_map:     Dict[str, List[str]],
    max_traversal_time: Dict[str, int],
    episode_duration:     int,
    seed:                 int,
    warmup_s:             int = 20,
    disturbance_config:   DisturbanceConfig = None,
    unbypassable:         Set[str] = frozenset(),
) -> EpisodeDisturbances:
    """
    Generate a reproducible set of disturbances for one episode.

    Parameters
    ----------
    vehicles          : Scheduled vehicles from schedule_generator.
    branch_block_map  : Output of build_branch_block_map(); maps branch station
                        name to its eligible block IDs.
    episode_duration  : Episode length in seconds.
    seed              : RNG seed for reproducibility.
    warmup_s          : No disturbance starts before this simulation second.
    disturbance_config: Configuration for the types and quantities of disturbances.

                        Permanent blocks are placed first and feed into the
                        adjacency constraint for all subsequent timed draws.
    """
    rng = random.Random(seed)
    if disturbance_config is None:
        disturbance_config = DisturbanceConfig()

    stop_fraction      = disturbance_config.stop_fraction
    min_stop_duration  = disturbance_config.min_stop_duration
    max_stop_duration  = disturbance_config.max_stop_duration
    max_infra_per_branch = disturbance_config.max_infra_per_branch
    min_block_duration = disturbance_config.min_block_duration
    max_block_duration = disturbance_config.max_block_duration
    permanent          = disturbance_config.permanent
    # --- Validate timing --------------------------------------------------
    stop_end  = episode_duration - max_stop_duration
    block_end = episode_duration - max_block_duration
    if stop_end <= warmup_s:
        raise ValueError(
            f"Episode too short: warmup_s={warmup_s} leaves no room for "
            f"max_stop_duration={max_stop_duration}"
        )
    if block_end <= warmup_s and not permanent:
        raise ValueError(
            f"Episode too short: warmup_s={warmup_s} leaves no room for "
            f"max_block_duration={max_block_duration}"
        )

    all_block_ids: Set[str] = {
        bid for blocks in branch_block_map.values() for bid in blocks
    }

    # --- Vehicle stoppages ------------------------------------------------
    # stop_fraction is a share of this episode's scheduled vehicles; each
    # selected vehicle gets exactly one hold (sampled without replacement).
    n_to_stop = min(stochastic_round(stop_fraction * len(vehicles), rng), len(vehicles))
    stoppages: List[VehicleStoppage] = []
    for vehicle in rng.sample(vehicles, k=n_to_stop):
        route_max     = max_traversal_time[vehicle.route_type]
        start_lo      = int(vehicle.depart_s)
        effective_end = int(vehicle.depart_s + route_max - max_stop_duration)
        if effective_end < start_lo:
            continue
        start    = rng.randint(start_lo, effective_end)
        duration = rng.randint(min_stop_duration, max_stop_duration)
        stoppages.append(VehicleStoppage(vehicle.vehicle_id, start, duration))

    # --- Infrastructure closures ------------------------------------------
    infra: List[InfrastructureBlock]  = []
    chosen_block_ids: List[str]       = []   # all placed blocks (permanent + timed)

    def _forbidden_set() -> Set[str]:
        """Union of all neighbors of already-chosen blocks, plus chosen blocks themselves."""
        forbidden: Set[str] = set(chosen_block_ids) | set(unbypassable)
        for bid in chosen_block_ids:
            forbidden |= _forbidden_neighbors(bid, all_block_ids)
        return forbidden

    def _draw(pool: List[str], start: int, end_time: int) -> Optional[InfrastructureBlock]:
        forbidden = _forbidden_set()
        available = [b for b in pool if b not in forbidden]
        if not available:
            return None
        block_id = rng.choice(available)
        chosen_block_ids.append(block_id)
        return InfrastructureBlock(block_id, start, end_time)

    # Permanent closures — one per direction per branch, placed first so
    # they constrain all subsequent timed draws.
    if permanent:
        for branch, blocks in branch_block_map.items():
            # Separate pool by direction
            t0_blocks = [b for b in blocks if "_t0_" in b]
            t1_blocks = [b for b in blocks if "_t1_" in b]
            for pool in (t0_blocks, t1_blocks):
                result = _draw(pool, warmup_s, episode_duration)
                if result is not None:
                    infra.append(result)
    # Timed closures — each branch draws its own count in [0, cap], where the
    # cap (a float from interpolate_disturbance) is stochastically rounded.
    for branch, blocks in branch_block_map.items():
        cap      = stochastic_round(max_infra_per_branch, rng)
        n_target = rng.randint(0, cap)
        placed   = 0
        for _ in range(max(1, len(blocks) * 2)):
            if placed >= n_target:
                break
            vehicle  = rng.choice(vehicles)
            start    = rng.randint(min(int(vehicle.depart_s), block_end), block_end)
            duration = rng.randint(min_block_duration, max_block_duration)
            result   = _draw(blocks, start, start + duration)
            if result is not None:
                infra.append(result)
                placed += 1

    return EpisodeDisturbances(stoppages, infra)


# ============================================================================
# DisturbanceManager
# ============================================================================

class DisturbanceManager:
    def __init__(self, disturbances: EpisodeDisturbances) -> None:
        """
        Initialise from a pre-generated EpisodeDisturbances object.

        Internal state
        --------------
        _infra_disturbances  : {block_id: (start_time, end_time)}
        _stoppages           : list of VehicleStoppage
        held_vehicles        : set of currently-held vehicle IDs
        """
        self._infra_disturbances: Dict[str, Tuple[int, int]] = {
            d.block_id: (d.start_time, d.end_time)
            for d in disturbances.infrastructure_blocks
        }
        self._stoppages = disturbances.vehicle_stoppages
        self.held_vehicles:         set[str] = set()

    def block_is_closed(self, block_id: str, current_time: int) -> bool:
        """Return True if block_id is under an active infra closure right now."""
        entry = self._infra_disturbances.get(block_id)
        return entry is not None and entry[0] <= current_time < entry[1]

    def closed_blocks(self, current_time: int) -> List[str]:
        """Returns a list of the currently closed blocks with respect to infrastructure disturbances"""
        return [b for b, (s, e) in self._infra_disturbances.items() if s <= current_time < e]

    def block_overlaps_closure(
        self, block_id: str, entry_s: float, exit_s: float, current_time: int
    ) -> bool:
        """
        Return True if a vehicle's planned [entry_s, exit_s] interval on
        block_id overlaps the closure window and the closure is currently active.
        """
        entry = self._infra_disturbances.get(block_id)
        if entry is None:
            return False
        blk_start, blk_end = entry
        if current_time < blk_start or current_time > blk_end:
            return False
        return entry_s < blk_end and blk_start < exit_s

    def update(self, current_time: int, block_manager: BlockManager) -> None:
        """
        Call once per step, before block_manager.step().

        - Adds/removes vehicles from held_vehicles and writes forced_held.
        - On the first step a closure becomes active, clears any standing
          reservation on that block so approaching vehicles are not deadlocked.
        """
        # Vehicle stoppages
        for d in self._stoppages:
            active = d.start_time <= current_time < d.start_time + d.duration
            if active and d.vehicle_id not in self.held_vehicles:
                self.held_vehicles.add(d.vehicle_id)
                block_manager.safety_states[d.vehicle_id].forced_held = True
            elif not active and d.vehicle_id in self.held_vehicles:
                self.held_vehicles.discard(d.vehicle_id)
                block_manager.safety_states[d.vehicle_id].forced_held = False

