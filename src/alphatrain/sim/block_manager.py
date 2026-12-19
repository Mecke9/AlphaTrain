from __future__ import annotations
from typing import Dict, Iterable, List, Optional, Set, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
from enum import IntFlag, auto, Enum
if TYPE_CHECKING:
    from alphatrain.sim.timetable import BlockInterval
from alphatrain.scenario.disturbance_generator import DisturbanceManager
import traci
import sys

# ---------------------------------------------------------------------------
# Module level information
# ---------------------------------------------------------------------------

MARGIN_M, BRAKE_FACTOR = 20.0, 1.1     # margin covers the ~13 m junction lanes




# ---------------------------------------------------------------------------
# Action mask flags
# ---------------------------------------------------------------------------

class ActionMask(IntFlag):
    """
    Bitfield of permitted actions for a single vehicle at a given step.
    The RL agent receives this mask and may only select actions whose
    corresponding bit is set.

    Bits
    ----
    STOP         : vehicle may hold position (always permitted)
    PROCEED      : vehicle may continue on its current route at commanded speed
    OVERTAKE     : vehicle may take the next available connector to overtake
    LET_PASS     : vehicle yields to let train pass by taking the reroute
    PLATFORM_SWAP: vehicle switches platform to deal with conflict
    """
    STOP     = auto()   # bit 0 — always set
    PROCEED  = auto()   # bit 1 — set when next block is free
    OVERTAKE = auto()   # bit 2 — set when vid arrives second to contested block and reroute path is free
    LET_PASS = auto()   # bit 3 — set when vid arrives first to contested block and reroute path is free
    PLATFORM_SWAP = auto() # bit 4 —
    #Perhaps add SLOW = auto()


# Convenience constants
ALWAYS_PERMITTED  = ActionMask.STOP #| ActionMask.SLOW
ALL_ACTIONS       = ActionMask.STOP | ActionMask.PROCEED | ActionMask.OVERTAKE | ActionMask.LET_PASS#| ActionMask.SLOW 
END_OF_ROUTE      = ActionMask.PROCEED


# ---------------------------------------------------------------------------
# Per-vehicle safety state
# ---------------------------------------------------------------------------

@dataclass
class VehicleSafetyState:
    """
    Snapshot of a vehicle's block-safety situation at a single timestep.

    Attributes
    ----------
    vehicle_id        : vehicle this state belongs to
    current_block     : block section the vehicle currently occupies
    next_block        : block section the vehicle will enter next on its route
                        (None if at end of route or next edge unknown)
    next_block_free   : True if next_block is unoccupied
    reroute_block     : block section reachable via the next connector
                        (None if no connector available at current position)
    reroute_block_free: True if reroute_block is unoccupied
    action_mask       : permitted actions as ActionMask bitfield
    speed_override    : speed (m/s) to enforce via setSpeed, or None if no
                        override needed (agent speed command is permitted)
    end_of_route      : tells if the next_block is none which can be used 
    reroute_type      : overtaking or letpass
    platform_swap_candidate: The platform reroute tuple containg 
    forced_held:      : True if the vehicle is being held due to a disturbance, else False
    dwell_pending     : The vehicle is at the bus stop edge but hasnt reached dwelling yet (True,else False)
    """
    vehicle_id:         str
    current_block:      Optional[str]
    next_block:         Optional[str]
    next_block_free:    bool
    reroute_block:      Optional[str]
    reroute_block_free: bool
    action_mask:        ActionMask
    speed_override:     Optional[float]
    end_of_route:       bool = False
    reroute_type:       Optional[str] = None  # "overtake" | "let_pass" | "" | None
    platform_swap_candidate: Optional[tuple[str, list[str], int]] = None
    forced_held:        bool = False
    dwell_pending:      bool = False
    overtake_offer:     Optional[Dict[str,str]] = None

    @property
    def atp_held(self) -> bool:
        """Safety layer is holding this vehicle (latched ATP lookahead, or the
        one-block check while rerouting). Used for the critic's held count."""
        return self.speed_override == 0.0
    

class OrderingMode(Enum):
    RULE_BASED = "rule_based"  # priority by least delay
    RL         = "rl"          # priority determined by agent (placeholder)


def order_vehicles(
    active_vehicles: List[str],
    mode:            OrderingMode,
    delays:          Dict[str, float] = None,   # from timetable.delays
) -> List[str]:
    """
    Return active_vehicles sorted by evaluation priority for block reservation.

    Parameters
    ----------
    active_vehicles : vehicle IDs currently in the simulation
    mode            : ordering strategy to apply
    delays          : timetable.delays dict (required for RULE_BASED)

    Returns
    -------
    Ordered list of vehicle IDs — first vehicle gets reservation priority.
    """
    if mode == OrderingMode.RULE_BASED:
        if delays is None:
            raise ValueError("delays required for RULE_BASED ordering")
        return sorted(active_vehicles, key=lambda vid: delays.get(vid, 0))

    elif mode == OrderingMode.RL:
        # Placeholder — RL-derived ordering to be implemented
        # Will be based on agent priority signals once action space is defined
        return active_vehicles

    return active_vehicles


# ---------------------------------------------------------------------------
# BlockManager
# ---------------------------------------------------------------------------

class BlockManager:
    """
    Live block occupancy tracker and safety constraint enforcer.

    Responsibilities
    ----------------
    1. Maintain a real-time map of which vehicle occupies which block section,
       updated each step from TraCI ground-truth positions.
    2. For each active vehicle, perform a one-block lookahead to determine
       whether the next block on its route is free.
    3. Check connector edges at the vehicle's current position to determine
       whether a free reroute path exists for overtaking.
    4. Produce an ActionMask and optional speed override for each vehicle,
       consumed by the RL environment to constrain agent actions.

    Parameters
    ----------
    edge_to_block        : edge_id -> block_section_id mapping (from
                           build_edge_to_block_map, covering all route edges)
    route_edges          : vehicle_id -> ordered list of edge_ids on its route
                           (from static["routes"][route_id]["edges"])
    route_to_crossover   : route_edge_id -> list of crossover edge_ids directly
                           reachable from it (from build_connector_maps)
    crossover_to_landing : crossover_edge_id -> landing route edge_id
                           (from build_connector_maps)
    max_speed            : default maximum speed (m/s) to restore when releasing
                           a hold; should match the vehicle type's max speed
    """

    def __init__(
        self,
        edge_to_block:        Dict[str, str],
        route_edges:          Dict[str, List[str]],
        route_to_crossover:   Dict[str, List[str]],
        crossover_to_landing: Dict[str, str],
        platform_swap_map:    Dict[str, list[list[str]]],
        max_speed:            float = 27.8,
        disturbance_manager:  Optional["DisturbanceManager"] = None,
        edge_lengths:         Optional[Dict[str, float]] = None,
        vehicle_vtype:        Optional[Dict[str, str]] = None,
        vehicle_types:        Optional[Dict[str, Dict[str, float]]] = None

    ):
        self.edge_to_block        = edge_to_block
        self.route_edges          = route_edges
        self.route_to_crossover   = route_to_crossover
        self.crossover_to_landing = crossover_to_landing
        self.max_speed            = max_speed

        # Live state — rebuilt each step
        self.safety_states: Dict[str, VehicleSafetyState] = {}
        self.initialize_safety_states(self.route_edges.keys())

        self.block_occupancy: Dict[str, str] = {}   # block_id -> vehicle_id
        self.vehicle_block:   Dict[str, str] = {}   # vehicle_id -> block_id
        self.block_reservations: Dict[str, str] = {}  # block_id -> vehicle_id (Done to avoid two vehicles entering the same block at once)
        self.infrastructure_blocks: Dict[str, Tuple[int, int]] = {} # Infrastructure block time: block_id -> (start_time, end_time)
        # Platform swap map for station platform rerouting
        self.platform_swap_map = platform_swap_map
        self.disturbance_manager = disturbance_manager 
        # Track which vehicles are currently being held so releases can be
        # issued exactly once rather than every step
        self._cmd: Dict[str, float] = {}        # last value sent; -1 = released
        self._overtake_hold: Dict[str, str] = {}   # held vid -> overtaker that caused it
        self._la: Dict[str, str] = {}           # latched lookahead hold: vid -> blocking block
        self._last_edge: Dict[str, str] = {}    # last non-internal edge
        self.needed_safety_blocks: Dict[str, set] = {} # Lookup between vehicle ID and the current edges it needs to be free for it to be able to brake in time

        self.edge_lengths = edge_lengths if edge_lengths is not None else {}
        self.vehicle_types = vehicle_types if vehicle_types is not None else {}

        self.vehicle_vtype = vehicle_vtype if vehicle_vtype is not None else {}
        self.vtype_decel   = {k: v["decel"] for k, v in (vehicle_types or {}).items()}

        self.n_la_holds = 0

        self.n_double_occ_steps = 0 


    @property
    def _held(self):                        # read-only view for reports
        return {v for v, c in self._cmd.items() if c == 0.0}

    def command_speed(self, vid, speed):
        if self._cmd.get(vid, -1.0) != speed:
            traci.vehicle.setSpeed(vid, speed)
            self._cmd[vid] = speed

    def forget(self, vid):                  # call on arrival
        self.needed_safety_blocks.pop(vid, None)
        for d in (self._cmd, self._overtake_hold, self._la, self._last_edge):
            d.pop(vid, None)
        for b in [b for b, v in self.block_reservations.items() if v == vid]:
            del self.block_reservations[b]

    def finish_step(self, states, agent_stopped=frozenset(), active_reroutes=None):
        self._apply_overrides(states, agent_stopped, active_reroutes or {})

    def _apply_overrides(self, states, agent_stopped, active_reroutes):
        for v, holder in list(self._overtake_hold.items()):
            if holder not in active_reroutes:
                del self._overtake_hold[v]
        for vid, s in states.items():
            agent_hold = vid in agent_stopped and not s.dwell_pending
            hold = (s.forced_held or s.speed_override is not None
                    or agent_hold or vid in self._overtake_hold)
            self.command_speed(vid, 0.0 if hold else -1.0)
        

    def _decel_of(self, vid):
        return self.vtype_decel[self.vehicle_vtype[vid]]

    def _blocked_ahead(self, vid, edge_idx, rem, t, horizon, stop_block, needed_blocks):
        edges, seen, d = self.route_edges[vid], self.vehicle_block.get(vid), rem
        for i in range(edge_idx + 1, len(edges)):
            if d > horizon:
                return None
            e = edges[i]
            b = self.edge_to_block.get(e, e)
            needed_blocks.add(b)
            if b != seen:
                if not self.is_free(b, vid, t):
                    return b
                seen = b
                if b == stop_block:          # it will dwell there first
                    return None
            d += self.edge_lengths[e]
        return None
    # ------------------------------------------------------------------
    # Initialize safet states for all vehicles
    # ------------------------------------------------------------------
    def initialize_safety_states(self, vehicle_ids: Iterable[str]) -> None:
        for vid in vehicle_ids:
            self.safety_states[vid] = VehicleSafetyState(
                vehicle_id      = vid,
                current_block   = None,
                next_block      = None,
                next_block_free = False,
                reroute_block   = None,
                reroute_block_free = False,
                action_mask     = ALWAYS_PERMITTED,
                speed_override  = None,
                forced_held     = False,
                dwell_pending   = None,
                overtake_offer  = None,
            )
    # ------------------------------------------------------------------
    # Step entry point
    # ------------------------------------------------------------------

    def _drop_stale_reservations(self, active_vehicles, vehicle_edge_index, active_reroutes):
        """If for some reason a vehicle teleports its reservation on a block it has already passed is released"""
        active = set(active_vehicles)
        for blk, owner in list(self.block_reservations.items()):
            if owner not in active:
                del self.block_reservations[blk]
                continue
            if owner in active_reroutes:
                continue                                  # detour blocks are not on the nominal route
            idx = vehicle_edge_index.get(owner)
            if idx is None:
                continue
            edges = self.route_edges[owner]
            ahead = any(self.edge_to_block.get(e, e) == blk for e in edges[idx + 1:])
            if not ahead and self.vehicle_block.get(owner) != blk:
                del self.block_reservations[blk]

    def begin_step(
            self, active_vehicles: List[str], vehicle_edge_index: Dict[str, int],
            active_reroutes: Dict[str, Dict], vehicle_edgeID: Dict[str, str],
        ) -> None:
            """Refresh physical occupancy from current TraCI positions. Call once,
            before evaluating any vehicle — occupancy is where vehicles actually
            are this step, unaffected by what any agent decides this step."""
            self._update_occupancy(active_vehicles, vehicle_edge_index, active_reroutes, vehicle_edgeID)
            self._drop_stale_reservations(active_vehicles, vehicle_edge_index, active_reroutes)

    # ------------------------------------------------------------------
    # Occupancy update
    # ------------------------------------------------------------------

    def _update_occupancy(
        self,
        active_vehicles:    List[str],
        vehicle_edge_index: Dict[str, int],
        active_reroutes: Dict[str, Dict],
        vehicle_edgeID: Dict[str,str],
    ) -> None:
        """
        Rebuild block_occupancy and vehicle_block from current TraCI positions.
        Called at the start of each step before any lookahead.
        """
        self.block_occupancy = {}
        self.vehicle_block   = {}

        for vid in active_vehicles:

            real_edge = vehicle_edgeID.get(vid,"")

            if real_edge and not real_edge.startswith(":"):
                self._last_edge[vid] = real_edge
            if vid in active_reroutes:
                e = self._last_edge.get(vid)
                if e is None:
                    continue
                current_block = self.edge_to_block.get(e, e)
            else: 
                edge_idx = vehicle_edge_index.get(vid)

                if edge_idx is None:
                    continue

                edges = self.route_edges.get(vid)
                if edges is None or edge_idx >= len(edges):
                    continue

                current_edge  = edges[edge_idx]
                current_block = self.edge_to_block.get(current_edge, current_edge)

            self.vehicle_block[vid]           = current_block


            existing = self.block_occupancy.get(current_block)


            if existing is not None and existing != vid:
                self.n_double_occ_steps += 1
                
            # Last writer wins — if two vehicles are somehow in the same block,
            # both are registered; the conflict is surfaced via the mask.
            self.block_occupancy[current_block] = vid
            # Release reservation once vehicle has physically entered the block
            if self.block_reservations.get(current_block) == vid:
                del self.block_reservations[current_block]

    # ------------------------------------------------------------------
    # Per-vehicle safety evaluation
    # ------------------------------------------------------------------

    def _next_block(self, vid: str, edge_idx: int) -> Optional[str]:
        """
        Return the block_id of the first edge after edge_idx whose block
        differs from the current block.  Returns None at end of route.
        """
        edges         = self.route_edges.get(vid, [])
        current_block = self.edge_to_block.get(edges[edge_idx], edges[edge_idx]) \
                        if edge_idx < len(edges) else None

        for i in range(edge_idx + 1, len(edges)):
            b = self.edge_to_block.get(edges[i], edges[i])
            if b != current_block:
                return b
        return None

    def _next_detour_block(
        self, vid: str, active_reroutes: Dict[str, Dict], vehicle_edgeID: Dict[str, str]
    ) -> Optional[str]:
        """
        Mid-detour lookahead. get_edge_index() can't
        resolve detour edges against the nominal route, so edge_idx is stale
        while rerouting — this walks active_reroutes[vid]["detour_edges"]
        instead, keyed off the vehicle's real physical edge.
        Returns None once the vehicle has passed the last detour edge, at
        which point the nominal _next_block() takes back over.
        """
        entry = active_reroutes.get(vid)
        if entry is None:
            return None
        seq = entry.get("approach_edges", [entry["origin_edge"]]) + entry["detour_edges"] 
        real_edge    = self._last_edge.get(vid)
        if real_edge not in seq:
            return None
        current_block = self.edge_to_block.get(real_edge, real_edge)
        start = len(seq) - 1 - seq[::-1].index(real_edge)
        for e in seq[start + 1:]:
            b = self.edge_to_block.get(e, e)
            if b != current_block:
                return b
        reentry_block = self.edge_to_block.get(entry["reentry_edge"], entry["reentry_edge"])
        return reentry_block if reentry_block != current_block else None
    
    def is_reserved_by_other(self, block_id: str, vid: str) -> bool:
        """Returns True if the current occupant of a block if one exists and that vehicle is not vid"""
        reserved_by = self.block_reservations.get(block_id)
        return reserved_by is not None and reserved_by != vid

    def can_reserve(self, block_id: Optional[str], vid: str) -> bool:
        """
        Whether vid may claim/hold this block's reservation right now.
        Independent of current occupancy — a vehicle can queue for a block
        that's currently occupied by someone else; it just can't enter it
        until is_free() also returns True.
        """
        if block_id is None:
            return False
        return not self.is_reserved_by_other(block_id, vid)

    def can_transfer_reservation(self, block_id: str, from_vid: str, to_vid: str, current_time: int = 0) -> bool:
        """
        Whether to_vid may take over block_id's reservation, moving it off from_vid.
        Unlike can_reserve(), this permits the case where from_vid is the current
        holder — that's the expected precondition for a transfer. It still refuses
        if a THIRD vehicle holds the reservation, or is disturbance-closed.
        """
        if block_id is None:
            return False
        holder = self.block_reservations.get(block_id)
        if holder is not None and holder not in (from_vid, to_vid):
            return False
        if self.disturbance_manager is not None and self.disturbance_manager.block_is_closed(block_id, current_time):
            return False
        return True

    def is_free(self, block_id: Optional[str], vid: str, current_time: int = 0) -> bool:
        """Physical entry permission: unoccupied (or self-occupied), not reserved
        by someone else, and not disturbance-closed."""
        if block_id is None: # No block to check
            return False
        occupant = self.block_occupancy.get(block_id)
        if occupant is not None and occupant != vid:
            return False
        if self.is_reserved_by_other(block_id, vid):
            return False
        if self.disturbance_manager is not None and self.disturbance_manager.block_is_closed(block_id, current_time):
            return False
        return True

    def _overtake_obstacle(self, vid:str, skipped_block:str, current_time: int):
        """What makes the skipped block unusable for an overtake: 'infra', 'forced_hold' or None."""
        dm = self.disturbance_manager
        if dm is not None and dm.block_is_closed(skipped_block, current_time):
            return "infra", None
        occ = self.block_occupancy.get(skipped_block)
        if occ is not None and occ != vid:
            s = self.safety_states.get(occ)
            if s is not None and s.forced_held:
                return "forced_hold", occ
        return None, None


    # ------------------------------------------------------------------
    # Reroute for crossover
    # ------------------------------------------------------------------
    def _reroute_block(self, vid: str, edge_idx: int, current_time: int = 0) -> Optional[Tuple[str,str,str]]:
        """
        Returns the landing_block, crossover_out_block, crossover_in_block
        if a reroute path exists from the current edge:
            current_edge -> crossover_out -> landing_edge -> crossover_in -> reentry_edge
        where reentry_edge = edges[edge_idx + 2] (the edge after the skipped one).
        Returns None if no such path exists or any block along it is occupied.
        """
        edges = self.route_edges.get(vid, [])
        if edge_idx + 2 > len(edges) - 1:
            return None  # not enough route remaining to reroute

        current_edge = edges[edge_idx]
        reentry_edge = edges[edge_idx + 2]

        crossovers = self.route_to_crossover.get(current_edge, [])
        if not crossovers:
            return None

        crossover_out_edge = crossovers[0]
        landing_edge = self.crossover_to_landing.get(crossover_out_edge)
        if landing_edge is None:
            return None

        crossover_in_edges = self.route_to_crossover.get(landing_edge, [])
        if not crossover_in_edges:
            return None

        crossover_in_edge = crossover_in_edges[0]
        actual_reentry = self.crossover_to_landing.get(crossover_in_edge)
        if actual_reentry != reentry_edge:
            return None  # crossover doesn't land where the route expects

        landing_block      = self.edge_to_block.get(landing_edge, landing_edge)
        crossover_out_block = self.edge_to_block.get(crossover_out_edge, crossover_out_edge)
        crossover_in_block  = self.edge_to_block.get(crossover_in_edge, crossover_in_edge)

        if all(self.is_free(blk, vid, current_time) for blk in
            [crossover_out_block, landing_block, crossover_in_block]):
            return landing_block, crossover_out_block, crossover_in_block

        return None
    # ------------------------------------------------------------------
    # Reroute for platforms
    # ------------------------------------------------------------------
    def _platform_swap_candidate(
        self,
        vid: str,
        edge_idx: int,
        current_time: int,
        intervals: Dict[str, List[BlockInterval]]
    ) -> Optional[tuple[str, list[str], int]]:
        """
        Returns (landing_block, alt_triplet, next_booking_s) for the alternative
        platform with the most scheduling margin, or None if none are available.
        Only checks [alt_in, alt_mid, alt_out] for current occupancy.
        """
        edges = self.route_edges.get(vid, [])
        if edge_idx + 4 > len(edges) - 1:
            return None

        alternatives = self.platform_swap_map.get(edges[edge_idx + 1])
        if not alternatives:
            return None

        intervals = intervals or {}
        best = None

        for alt_triplet in alternatives:
            blocks = [self.edge_to_block.get(e, e) for e in alt_triplet]

            if not all(self.is_free(b, vid, current_time) for b in blocks):
                continue

            if self._landing_needed_by_other(vid, blocks[0]):
                continue

            alt_mid_block = blocks[1]
            next_booking = sys.maxsize
            for other_vid, other_intervals in intervals.items():
                if other_vid == vid:
                    continue
                for iv in other_intervals:
                    if iv.block_id == alt_mid_block and iv.entry_s > current_time:
                        next_booking = min(next_booking, iv.entry_s)

            if best is None or next_booking > best[2]:
                best = (alt_mid_block, alt_triplet, next_booking)

        return best


    def overtake_offer(self, vid, edge_idx, t, active_reroutes):
        """
        Checks if an overtake can be offered in the action mask
        """
        la = self._la.get(vid)
        if la is None or edge_idx is None:
            return None
        kind, occupier = self._overtake_obstacle(vid, la, t) # type, occupier
        if kind is None:
            return None

        edges = self.route_edges[vid]
        blk = lambda k: self.edge_to_block.get(edges[k], edges[k])

        skipped_block_idx = next((k for k in range(edge_idx + 1, len(edges)) if blk(k) == la), None)

        if skipped_block_idx is None or skipped_block_idx + 1 >= len(edges):
            return None
        
        depart_block_index = skipped_block_idx - 1

        cur = blk(edge_idx)
        for k in range(edge_idx, depart_block_index + 1):               # path up to and including j
            if blk(k) != cur and not self.can_reserve(blk(k), vid):
                return None

        rr = self._reroute_block(vid, depart_block_index, t)
        if rr is None:
            return None
        
        landing_blk, out_blk, in_blk = rr
        reentry_blk = blk(skipped_block_idx + 1)
        if reentry_blk == la:                          # skip lands back in the obstacle block
            return None
        
        skipped = edges[skipped_block_idx]
        if any(skipped in r["skipped_edges"] or r["reentry_edge"] == skipped
            for r in active_reroutes.values()):
            return None
        if not (self.can_reserve(out_blk, vid) and self.can_reserve(in_blk, vid)
                and self.can_transfer_reservation(reentry_blk, occupier or vid, vid, t)):
            return None
        
        return dict(j=depart_block_index, i=skipped_block_idx, obstacle_block=la, obstacle_vid=occupier,
                    out=out_blk, landing=landing_blk,in_=in_blk, reentry=reentry_blk)

    def _detour_dist_to_join(self, vid, active_reroutes, vehicle_edgeID, lane_pos):
        """Ensures block safety for rerouting vehicles too (replaces the previous next free checks)"""
        r = active_reroutes[vid]
        seq = r.get("approach_edges", [r["origin_edge"]]) + r["detour_edges"]
        real = self._last_edge.get(vid)
        if real not in seq:
            return None
        k = len(seq) - 1 - seq[::-1].index(real)
        in_junction = vehicle_edgeID.get(vid, "").startswith(":")
        rem = 0.0 if in_junction else max(0.0, self.edge_lengths.get(real, 0.0) - lane_pos)
        return rem + sum(self.edge_lengths.get(e, 0.0) for e in seq[k + 1:])

    def _landing_needed_by_other(self, vid, landing_blk):
        """Return True if another vehicle needs a block that the reroute would require for stopping safety."""
        return landing_blk is not None and any(
            o != vid and landing_blk in nb for o, nb in self.needed_safety_blocks.items())

    def _collect_until(self, vid, edge_idx, target, needed):
        """Latched hold: keep the path up to and including the blocking block in the set."""
        edges = self.route_edges[vid]
        for e in edges[edge_idx + 1:]:
            b = self.edge_to_block.get(e, e)
            needed.add(b)
            if b == target:
                break


    def _evaluate(
        self, vid: str, edge_idx: Optional[int], already_rerouting: bool = False,
        conflicts: Dict[str, Tuple] = None, active_reroutes: Dict[str,tuple] = {},
        current_time: int = None, intervals: list[BlockInterval] = None, vehicle_edgeID: Dict[str, str] = None, 
        stop_block: Optional[str] = None, dwelling=False, speed=0.0, lane_pos=0.0,
    ) -> VehicleSafetyState:
        """
        Compute the safety state and action mask for one vehicle.
 
        Conflict-aware masking
        ----------------------
        If a conflict exists for vid (from timetable.detect_conflicts), the
        time-to-conflict is compared against the conflicting train's:
          - vid arrives SECOND (larger ttc) → it is the faster/closer train;
            offer OVERTAKE if the reroute path is free.
          - vid arrives FIRST  (smaller ttc) → it is the slower/leading train
            being caught; offer LET_PASS if the reroute path is free.
        In both cases the reroute path itself is the same detour; only the
        reservation transfers differ (handled in apply_reroute).
        """
        reroute_type = None
        conflicts = conflicts or {}
        swap_result = None
        active_reroutes = active_reroutes or {} # To handle mutation
        vehicle_edgeID = vehicle_edgeID or {}

        needed_blocks = set()

        state = self.safety_states.setdefault(vid, VehicleSafetyState(
            vehicle_id=vid, current_block=None, next_block=None,
            next_block_free=False, reroute_block=None, reroute_block_free=False,
            action_mask=ALWAYS_PERMITTED, speed_override=None, overtake_offer=None,
        ))


        if edge_idx is None and not already_rerouting:
            state.current_block      = None
            state.next_block         = None
            state.next_block_free    = False
            state.reroute_block      = None
            state.reroute_block_free = False
            state.action_mask        = ALWAYS_PERMITTED
            state.speed_override     = None
            state.end_of_route       = False
            state.dwell_pending      = False
            state.overtake_offer     = None
            self._la.pop(vid, None)
            # forced_held intentionally not touched
            return state

        current_block = self.vehicle_block.get(vid)

        dwell_pending = dwelling or (stop_block is not None and current_block == stop_block)

        if already_rerouting:
            detour_next = self._next_detour_block(vid, active_reroutes, vehicle_edgeID)
            next_blk = detour_next if detour_next is not None else (
                self._next_block(vid, edge_idx) if edge_idx is not None else None
            )
        else:
            next_blk = self._next_block(vid, edge_idx)

        if next_blk is not None:
            needed_blocks.add(next_blk)        

        reroute_result = self._reroute_block(vid, edge_idx, current_time) if edge_idx is not None else None
        if reroute_result is not None:
            reroute_blk, crossover_out_block, crossover_in_block = reroute_result
        else:
            reroute_blk = crossover_out_block = crossover_in_block = None

        if next_blk is None:
            state.current_block      = current_block
            state.next_block         = None
            state.next_block_free    = True
            state.reroute_block      = None
            state.reroute_block_free = False
            state.action_mask        = END_OF_ROUTE
            state.speed_override     = None
            state.end_of_route       = True
            state.dwell_pending      = False
            state.overtake_offer     = None
            self._la.pop(vid, None)
            self.needed_safety_blocks.pop(vid, None)
            # forced_held intentionally not touched
            return state
        

        next_free    = self.is_free(next_blk, vid, current_time)
        reroute_free = self.is_free(reroute_blk, vid, current_time)
        at_junction  = vehicle_edgeID.get(vid, "").startswith(":") # Needed to handle junction edges (SUMO feature)

        # ======================================================
        # ---- ATP override (moved up unchanged from below) ----
        # ======================================================
        if dwell_pending:
            self._la.pop(vid, None)
            speed_override = None
        elif already_rerouting:
            self._la.pop(vid, None)
            reentry = active_reroutes[vid]["reentry_edge"]
            reentry_blk = self.edge_to_block.get(reentry, reentry)
            d = self._detour_dist_to_join(vid, active_reroutes, vehicle_edgeID, lane_pos)
            trigger = BRAKE_FACTOR * speed**2 / (2 * self._decel_of(vid)) + MARGIN_M
            hold = (not self.is_free(reentry_blk, vid, current_time)) and (d is None or d <= trigger)
            speed_override = 0.0 if (not next_free or hold) else None
        else:
            la = self._la.get(vid)
            if la is not None and self.is_free(la, vid, current_time):
                del self._la[vid]; la = None
            if la is None and edge_idx is not None:
                real = vehicle_edgeID.get(vid, "")
                rem = 0.0 if (not real or real.startswith(":")) else max(0.0, self.edge_lengths[real] - lane_pos)
                trigger = BRAKE_FACTOR * speed**2 / (2 * self._decel_of(vid)) + speed + MARGIN_M
                la = self._blocked_ahead(vid, edge_idx, rem, current_time, trigger, stop_block, needed_blocks)
                if la is not None:
                    self._la[vid] = la
                    self.n_la_holds += 1
            elif la is not None and edge_idx is not None:
                self._collect_until(vid, edge_idx, la, needed_blocks) 
            speed_override = 0.0 if la is not None else None

        self.needed_safety_blocks[vid] = needed_blocks
        if self.can_reserve(next_blk, vid):
            self.block_reservations[next_blk] = vid  # Reserves the next block if it is not reserved, even if it is currently occuppied
        
        # Build action mask
        mask = ALWAYS_PERMITTED
        if speed_override != 0.0 or dwell_pending:
            mask |= ActionMask.PROCEED
        # Conflict-aware reroute masking
        overtake_dictionary = None
        if not already_rerouting and not at_junction:
            overtake_dictionary = self.overtake_offer(vid, edge_idx, current_time, active_reroutes)
            if overtake_dictionary is not None:
                if self._landing_needed_by_other(vid, overtake_dictionary["landing"]):
                    overtake_dictionary = None
                else:
                    mask |= ActionMask.OVERTAKE
                
        if reroute_blk is not None and reroute_free and not already_rerouting and not at_junction:
            conflict_entry = conflicts.get(vid)

            if conflict_entry is not None:
                _, ttc_vid, conflict_vid = conflict_entry
        
                conflict_entry_other = conflicts.get(conflict_vid)
                if conflict_entry_other is not None:
                    _, ttc_other, _ = conflict_entry_other # How should one handle asymetric conflicts?                            

                    if ttc_vid < ttc_other:
                        reentry_edge = self.route_edges.get(vid,[])[edge_idx + 2]
                        reentry_block = self.edge_to_block.get(reentry_edge, reentry_edge)
                        # vid arrives first — it is the slower leading train, offer let_pass
                        if (self.can_reserve(crossover_out_block, vid)
                                and self.can_reserve(crossover_in_block, vid)
                                and self.can_transfer_reservation(reentry_block, vid, conflict_vid, current_time)):

                            if reroute_blk is not None and not self._landing_needed_by_other(vid, reroute_blk):
                                mask |= ActionMask.LET_PASS
                                reroute_type = "let_pass"
                            

        if current_time is not None and not already_rerouting and conflicts.get(vid) is not None and not at_junction:
                swap_result = self._platform_swap_candidate(vid, edge_idx, current_time, intervals)
                if swap_result is not None:# Occurs when on an edge before intended platform and that platform is also blocked
                    mask |= ActionMask.PLATFORM_SWAP
        
        state.current_block           = current_block
        state.next_block              = next_blk
        state.next_block_free         = next_free
        state.reroute_block           = reroute_blk
        state.reroute_block_free      = reroute_free
        state.action_mask             = mask
        state.speed_override          = speed_override
        state.end_of_route            = False
        state.reroute_type            = reroute_type
        state.platform_swap_candidate = swap_result
        state.dwell_pending           = dwell_pending 
        state.overtake_offer          = overtake_dictionary if overtake_dictionary is not None else None

        return state

    # ------------------------------------------------------------------
    # In case of changing reservation of a block
    # ------------------------------------------------------------------
    def release_reservation(self, block_id: str, new_owner: Optional[str] = None):
        """Takes in an occupied block of a vehicle and releases it to another one effectively shifting the priority.
        Possible to release it to none too"""
        if new_owner is not None:
            self.block_reservations[block_id] = new_owner
        else:
            self.block_reservations.pop(block_id, None)
    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def print_state(self, states: Dict[str, VehicleSafetyState]) -> None:
        """Print a compact summary of all vehicle safety states."""
        print(f"\n  {'vehicle':<40} {'block':<35} {'next':^6} {'reroute':^8} {'mask'}")
        print(f"  {'-'*40} {'-'*35} {'-'*6} {'-'*8} {'-'*30}")
        for vid, s in states.items():
            next_str    = "FREE" if s.next_block_free    else "HELD"
            reroute_str = "FREE" if s.reroute_block_free else ("N/A" if s.reroute_block is None else "HELD")
            print(
                f"  {vid:<40} {(s.current_block or 'unknown'):<35} "
                f"{next_str:^6} {reroute_str:^8} {s.action_mask}"
            )
    # ------------------------------------------------------------------
    # Diagnostic tools for deadlocks caused by cycles and wait 
    # ------------------------------------------------------------------
    def _blocking_block(self, vid: str, state: VehicleSafetyState) -> Optional[str]:
        """Block the vehicle is actually waiting on: the latched ATP block
        (may be several blocks ahead) if any, else the next block."""
        return self._la.get(vid) or state.next_block

    def build_wait_for_graph(self, states: Dict[str, VehicleSafetyState]) -> Dict[str, str]:
        """
        For every currently-held vehicle, resolve the single entity it's waiting on.
        Occupant takes priority over reservation-holder, since occupancy is what
        is_free() checks first. Out-degree <= 1 per node -> functional graph.
        """
        graph: Dict[str, str] = {}
        for vid, state in states.items():
            if state.speed_override != 0.0:
                continue  # not held -> can't be part of a permanent wait cycle
            next_blk = self._blocking_block(vid, state)
            if next_blk is None:
                continue
            blocker = self.block_occupancy.get(next_blk)
            if blocker is None:
                blocker = self.block_reservations.get(next_blk)
            if blocker is not None and blocker != vid:
                graph[vid] = blocker
        return graph


    def find_wait_cycles(self, states: Dict[str, VehicleSafetyState]) -> List[List[str]]:
        """
        Chains that terminate at a non-held (moving) vehicle are NOT deadlocks —
        the head will eventually move and free the queue. Only actual cycles are
        permanent. Returns list of cycles, each a list of vehicle_ids in wait order.
        """
        graph = self.build_wait_for_graph(states)
        cycles: List[List[str]] = []
        resolved: Set[str] = set()  # nodes proven to NOT be in a cycle, or already reported

        for start in graph:
            if start in resolved:
                continue
            path, path_set = [], set()
            node = start
            while node in graph:
                if node in path_set:
                    cycle_start = path.index(node)
                    cycles.append(path[cycle_start:])
                    resolved.update(path)
                    break
                if node in resolved:
                    break
                path.append(node)
                path_set.add(node)
                node = graph[node]
            else:
                resolved.update(path)  # ran off the end into a non-held vehicle -> fine

        return cycles

    def diagnose_blocking_chain(
        self,
        start_vid: str,
        states: Dict[str, VehicleSafetyState],
        selected_actions: Optional[Dict[str, object]] = None,
    ) -> List[str]:
        """
        Diagnostic only.

        Follow the blocking chain starting from start_vid:

            vehicle
            -> its next block
            -> vehicle occupying/reserving that block
            -> that vehicle's next block
            -> ...

        The chain terminates when:
        - the current vehicle has no next block,
        - its next block has no occupant/reservation,
        - the blocker has no safety state,
        - or a cycle is detected.

        At the terminal vehicle, print its current safety state and,
        if supplied, the action actually selected by the agent.

        This does NOT make any control decision.
        """

        selected_actions = selected_actions or {}

        chain: List[str] = []
        visited: Set[str] = set()

        vid = start_vid

        print("\n" + "=" * 80)
        print(f"BLOCKING CHAIN DIAGNOSTIC: {start_vid}")
        print("=" * 80)

        while vid is not None:

            # --------------------------------------------------------------
            # Cycle detection
            # --------------------------------------------------------------
            if vid in visited:
                chain.append(vid)
                print(
                    f"\n  !!! CYCLE DETECTED: {vid} already appeared in chain !!!"
                )
                break

            visited.add(vid)
            chain.append(vid)

            state = states.get(vid)

            if state is None:
                print(f"\n  {vid}: no safety state available")
                break

            next_blk = self._blocking_block(vid, state)

            print(f"\n  [{len(chain)}] {vid}")
            print(f"      current block : {state.current_block}")
            print(f"      blocking block    : {next_blk}")
            print(f"      next free     : {state.next_block_free}")
            print(f"      reroute block : {state.reroute_block}")
            print(f"      reroute free  : {state.reroute_block_free}")
            print(f"      speed override: {state.speed_override}")
            print(f"      forced held   : {state.forced_held}")

            # --------------------------------------------------------------
            # Show the actual selected action, if caller supplied it.
            #
            # IMPORTANT:
            # state.action_mask is NOT the selected action.
            # It only says which actions are permitted.
            # --------------------------------------------------------------
            if vid in selected_actions:
                print(f"      selected action: {selected_actions[vid]}")
            else:
                print("      selected action: <not supplied>")

            if next_blk is None:
                print("      -> END OF ROUTE")
                break

            # --------------------------------------------------------------
            # Occupancy has priority because is_free() checks occupancy
            # before reservations.
            # --------------------------------------------------------------
            occupant = self.block_occupancy.get(next_blk)

            if occupant is not None and occupant != vid:
                blocker = occupant
                blocker_type = "PHYSICAL OCCUPANT"
            else:
                reservation_holder = self.block_reservations.get(next_blk)

                if reservation_holder is not None and reservation_holder != vid:
                    blocker = reservation_holder
                    blocker_type = "RESERVATION HOLDER"
                else:
                    blocker = None
                    blocker_type = None

            if blocker is None:
                print(
                    f"      -> next block {next_blk} has no blocker"
                )
                print("      -> CHAIN TERMINATES HERE")
                break

            print(
                f"      -> blocked by {blocker} "
                f"({blocker_type} of {next_blk})"
            )

            # Continue following the chain.
            vid = blocker

        # ------------------------------------------------------------------
        # Print compact chain summary
        # ------------------------------------------------------------------
        print("\n  CHAIN:")
        print("    " + " -> ".join(chain))

        if len(chain) > 1:
            print(f"\n  Lead/terminal vehicle: {chain[-1]}")

            terminal = states.get(chain[-1])

            if terminal is not None:
                print(
                    f"    current block : {terminal.current_block}\n"
                    f"    next block    : {terminal.next_block}\n"
                    f"    next free     : {terminal.next_block_free}\n"
                    f"    reroute block : {terminal.reroute_block}\n"
                    f"    reroute free  : {terminal.reroute_block_free}\n"
                    f"    speed override: {terminal.speed_override}\n"
                    f"    forced held   : {terminal.forced_held}\n"
                    f"    selected action: "
                    f"{selected_actions.get(chain[-1], '<not supplied>')}"
                )

        print("=" * 80)

        return chain

    def diagnose_stopped_train(
        self,
        vid: str,
        states: Dict[str, VehicleSafetyState],
        selected_actions: Optional[Dict[str, object]] = None,
        visited: Optional[Set[str]] = None,
        depth: int = 0,
    ) -> None:
        """
        Recursively diagnose why a stopped train is not moving.

        For each train:
        - print its current state
        - print its next block and whether it is free
        - print reservation/occupancy information
        - print safety/action state
        - identify the vehicle blocking its next block
        - recursively diagnose that blocking vehicle

        The recursion ends when:
        - the train has no next block
        - the next block is free and there is no other reason for stopping
        - no blocking vehicle can be identified
        - a cycle is detected
        """

        if visited is None:
            visited = set()

        indent = "    " * depth

        # Prevent infinite recursion if the blocking graph contains a cycle.
        if vid in visited:
            print(f"{indent}↳ {vid}: CYCLE DETECTED")
            return

        visited.add(vid)

        state = states.get(vid)

        print(f"\n{indent}{'=' * 70}")
        print(f"{indent}TRAIN: {vid}")

        if state is None:
            print(f"{indent}  No VehicleSafetyState")
            return

        # ------------------------------------------------------------
        # Current block / next block
        # ------------------------------------------------------------

        current_block = self.vehicle_block.get(vid)
        next_block = self._blocking_block(vid, state)

        print(f"{indent}  current block:       {current_block}")
        print(f"{indent}  blocking block block:          {next_block}")

        # ------------------------------------------------------------
        # SUMO state
        # ------------------------------------------------------------

        try:
            import traci

            speed = traci.vehicle.getSpeed(vid)
            lane = traci.vehicle.getLaneID(vid)
            pos = traci.vehicle.getLanePosition(vid)
            waiting = traci.vehicle.getWaitingTime(vid)

            leader = traci.vehicle.getLeader(vid, 1000.0)

            print(f"{indent}  SUMO speed:          {speed:.3f}")
            print(f"{indent}  SUMO lane:           {lane}")
            print(f"{indent}  SUMO position:       {pos:.3f}")
            print(f"{indent}  SUMO waiting time:   {waiting:.1f}s")
            print(f"{indent}  SUMO leader:         {leader}")

        except Exception as e:
            speed = None
            leader = None
            print(f"{indent}  SUMO state error:    {e}")

        # ------------------------------------------------------------
        # Safety state
        # ------------------------------------------------------------

        print(f"{indent}  next block free:     {state.next_block_free}")
        print(f"{indent}  reroute block:       {state.reroute_block}")
        print(f"{indent}  reroute free:        {state.reroute_block_free}")
        print(f"{indent}  speed override:      {state.speed_override}")
        print(f"{indent}  forced held:         {state.forced_held}")
        print(f"{indent}  end of route:        {state.end_of_route}")
        print(f"{indent}  reroute type:        {state.reroute_type}")
        print(f"{indent}  action mask:         {state.action_mask}")

        if selected_actions is not None:
            print(
                f"{indent}  selected action:     "
                f"{selected_actions.get(vid)}"
            )

        # ------------------------------------------------------------
        # Occupancy / reservation
        # ------------------------------------------------------------

        occupant = (
            self.block_occupancy.get(next_block)
            if next_block is not None
            else None
        )

        reservation_holder = (
            self.block_reservations.get(next_block)
            if next_block is not None
            else None
        )

        print(f"{indent}  next block occupant: {occupant}")
        print(f"{indent}  reservation holder:  {reservation_holder}")

        # ------------------------------------------------------------
        # Determine why this train is stopped
        # ------------------------------------------------------------

        reasons = []

        if state.forced_held:
            reasons.append("forced_held")

        if state.speed_override == 0.0:
            reasons.append("speed_override=0")

        if occupant is not None and occupant != vid:
            reasons.append(f"next_block_occupied_by={occupant}")

        if (
            reservation_holder is not None
            and reservation_holder != vid
        ):
            reasons.append(
                f"next_block_reserved_by={reservation_holder}"
            )

        if state.next_block is None:
            reasons.append("end_of_route")

        # ------------------------------------------------------------
        # If there is no blocking reason, this is the interesting case.
        # ------------------------------------------------------------

        if not reasons:
            print(f"{indent}  STATUS: FREE / NO BLOCKING REASON")

            if speed is not None and speed < 0.1:
                print(
                    f"{indent}  !!! TRAIN IS STOPPED BUT HAS NO "
                    f"IDENTIFIED BLOCKING REASON !!!"
                )

            return

        print(f"{indent}  REASONS:")
        for reason in reasons:
            print(f"{indent}    - {reason}")

        # ------------------------------------------------------------
        # Follow physical blocker first.
        # ------------------------------------------------------------

        blocker = None

        if occupant is not None and occupant != vid:
            blocker = occupant
            print(
                f"{indent}  BLOCKED BY OCCUPANT: {blocker}"
            )

        elif (
            reservation_holder is not None
            and reservation_holder != vid
        ):
            blocker = reservation_holder
            print(
                f"{indent}  BLOCKED BY RESERVATION HOLDER: "
                f"{blocker}"
            )

        # ------------------------------------------------------------
        # No vehicle can be identified as the blocker.
        # ------------------------------------------------------------

        if blocker is None:
            print(
                f"{indent}  STATUS: BLOCKED/HELD, "
                f"BUT NO BLOCKING VEHICLE IDENTIFIED"
            )
            return

        # ------------------------------------------------------------
        # Recurse into the blocker.
        # ------------------------------------------------------------

        print(f"{indent}  ↓ FOLLOWING BLOCKER: {blocker}")

        self.diagnose_stopped_train(
            blocker,
            states,
            selected_actions=selected_actions,
            visited=visited,
            depth=depth + 1,
        )