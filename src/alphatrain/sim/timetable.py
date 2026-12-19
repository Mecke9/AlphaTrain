from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
import copy,re
from alphatrain.scenario.route_times import RouteTimes, PAD_VALUE, _is_platform_edge
from alphatrain.scenario.disturbance_generator import DisturbanceManager
import numpy as np



# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------
_TRACK_RE = re.compile(r'^(.*_t)(\d+)(_\d+)$')

_PLAT_BLOCK_RE = re.compile(r'^(.+?)(?:_platform_\d+|_p\d+_(?:in|out)_edge)$')

def _parallel_block(block_id: str) -> Optional[str]:
    """Match a block section ID with the one it can reroute to, if any. Else returns None"""
    m = _TRACK_RE.match(block_id)
    if m is None:
        return None
    prefix, track, suffix = m.groups()
    other_track = '1' if track == '0' else '0'
    return f"{prefix}{other_track}{suffix}"

def single_timetable(
    timetable_base: RouteTimes,
    route_id:       str,
    vtype_id:       str,
    departure_time: int,
) -> np.ndarray:
    """
    Generate a nominal timetable for one vehicle by shifting the base
    vector by its departure time.

    Parameters
    ----------
    timetable_base : pre-computed RouteTimes from build_route_times()
    route_id       : route the vehicle will run
    vtype_id       : vehicle type
    departure_time : simulation time (s) at which the vehicle departs

    Returns
    -------
    int32 ndarray of length timetable_base.max_edges.
    Real positions contain absolute entry times; padded positions remain -1.
    """
    vec  = timetable_base.vectors[(route_id, vtype_id)].copy()
    mask = vec != PAD_VALUE
    vec[mask] += int(departure_time)
    return vec


def generate_nominal_timetables(
    timetable_base: RouteTimes,
    vehicles:       list,
) -> dict:
    """
    Generate nominal timetables for all vehicles by shifting the base
    vectors by their respective departure times.

    Parameters
    ----------
    timetable_base : pre-computed RouteTimes from build_route_times()
    vehicles       : list of ScheduledVehicle dataclass instances

    Returns
    -------
    dict mapping vehicle_id to int32 ndarray of length timetable_base.max_edges.
    Real positions contain absolute entry times; padded positions remain -1.
    """
    nominal_timetables = {}
    for v in vehicles:
        nominal_timetables[v.vehicle_id] = single_timetable(
            timetable_base, v.route_id, v.vtype_id, v.depart_s
        )
    return nominal_timetables


# ---------------------------------------------------------------------------
# Block interval type
# ---------------------------------------------------------------------------

@dataclass
class BlockInterval:
    """
    A vehicle's occupancy of a single block section.

    Attributes
    ----------
    block_id  : block section identifier (from block_sections.json, or edge_id
                for self-mapped platform / connector edges)
    entry_s   : scheduled entry time (s) from working timetable
    exit_s    : scheduled exit time (s) — entry time of the next edge whose
                block differs, or of the first PAD edge (end of route)
    edge_idx  : index of the *first* edge of this block in the vehicle's route,
                used to report route-local conflict position to the agent
    """
    block_id: str
    entry_s:  int
    exit_s:   int
    edge_idx: int


# ---------------------------------------------------------------------------
# Timetable
# ---------------------------------------------------------------------------

@dataclass
class Timetable:
    """
    Episode-level timetable manager.

    Attributes
    ----------
    working       : mutable schedule updated as delays occur during simulation
    nominal       : frozen reference copy — never mutated after init
    routes        : vehicle_id -> route_id
    route_timings : pre-computed RouteTimes (edge lengths / velocity profiles)
    delays        : latest measured delay per vehicle (seconds)
    edge_to_block : edge_id -> block_section_id (built once per episode)
    block_intervals : vehicle_id -> list of BlockInterval (rebuilt each step
                      detect_conflicts is called, or lazily on demand)
    """
    working:        Dict[str, np.ndarray]
    nominal:        Dict[str, np.ndarray]
    routes:         Dict[str, str]
    route_timings:  RouteTimes
    working_delays:         Dict[str, int] # Delays against the current working timetable, not the nominal one
    absolute_delays:         Dict[str, int] # Delays against the nominal timetable, not the working one
    edge_to_block:  Dict[str, str]

    # set by _build_edge_index
    max_edge_idx_seen: Dict[str, int]        = field(default_factory=dict)
    prev_edge_index: Dict[str, int]            = field(default_factory=dict)
    entry_times:     Dict[str, int]            = field(default_factory=dict)
    _station_platform_blocks: Dict[str, set] = field(default_factory=dict)

    # precomputed per vehicle: which other vehicles share at least one block
    _conflict_candidates: Dict[str, List[str]] = field(default_factory=dict)

    # Counting the number of unique conflicts during an episde
    unique_conflicts: set[Tuple[str,str,str]] = field(default_factory=set)

    def __init__(
        self,
        route_timings: RouteTimes,
        vehicles:      list,
        edge_to_block: Dict[str, str],
        static:        Dict,
        disturbance_manager: Optional[DisturbanceManager] = None,
    ):
        self.routes        = {v.vehicle_id: v.route_id for v in vehicles}
        self.nominal       = generate_nominal_timetables(route_timings, vehicles)
        self.working       = copy.deepcopy(self.nominal)
        self.route_timings = route_timings
        self.working_delays = {vid: 0 for vid in self.nominal}
        self.absolute_delays = {vid: 0 for vid in self.nominal}
        self.edge_to_block = edge_to_block
        self.static        = static
        self._station_platform_blocks = self._build_station_platform_blocks()
        self.disturbance_manager = disturbance_manager 

        self._build_edge_index()
        self._precompute_conflict_candidates()

        # Needed to track the last edge index and traversal time for each vehicle 
        self._last_idx, self._last_trav = {}, {}
        for v in vehicles:
            self._last_idx[v.vehicle_id]  = route_timings._route_edge_counts[v.route_id] - 1
            self._last_trav[v.vehicle_id] = route_timings._last_traversal[(v.route_id, v.vtype_id)]

        # Counting the number of unique conflicts during an episde
        self.unique_conflicts = set()


    # ------------------------------------------------------------------
    # Setup helpers (called once at episode start)
    # ------------------------------------------------------------------
    def build_all_intervals(self, active_vehicles: List[str]) -> Dict[str, List[BlockInterval]]:
        """Returns the block interval dictionary given the list of active vehicles"""
        return {vid: self._build_block_intervals(vid) for vid in active_vehicles} 


    def _build_edge_index(self) -> None:
        """
        Pre-build reverse edge lookup per route for O(1) edge -> index
        resolution.  Also initialises per-vehicle tracking dicts.
        """
        self.prev_edge_index = {vid: 0 for vid in self.nominal}
        self.max_edge_idx_seen = {vid: 0 for vid in self.nominal}   # Needed to handle a route where an edge is visited multiple times and when it has multiple possible next edges
        self.entry_times     = {vid: 0 for vid in self.nominal}

    def get_edge_index(self, vehicle_id: str, current_edgeID: str) -> Optional[int]:
        """Handles the case where a route contains the same edge multiple times 
        and the edge has multiple possible next edges.
        """
        route_id = self.routes[vehicle_id]
        edges    = self.static["routes"][route_id]["edges"]
        floor    = self.max_edge_idx_seen[vehicle_id]

        for i in range(floor, len(edges)):
            if edges[i] == current_edgeID:
                self.max_edge_idx_seen[vehicle_id] = i
                return i

        return None

    def _route_block_set(self, vehicle_id: str) -> set:
        route_id = self.routes[vehicle_id]
        edges    = self.static["routes"][route_id]["edges"]

        blocks = set()
        for e in edges:
            block_id = self.edge_to_block.get(e, e)
            blocks.add(block_id)

            m = _PLAT_BLOCK_RE.match(block_id)
            if m:
                station = m.group(1)
                blocks |= self._station_platform_blocks.get(station, {block_id})
            else:
                neighbour = _parallel_block(block_id)
                if neighbour is not None:
                    blocks.add(neighbour)

        return blocks

    def _precompute_conflict_candidates(self) -> None:
        """
        For each vehicle, store the list of other vehicles whose routes share
        at least one block section.  Built once at episode start so
        detect_conflicts avoids repeated set intersections.
        """
        block_sets = {vid: self._route_block_set(vid)
                      for vid in self.nominal}

        self._conflict_candidates = {}
        vehicle_ids = list(self.nominal.keys())
        for i, vid_a in enumerate(vehicle_ids):
            candidates = []
            for vid_b in vehicle_ids[i + 1:]:
                if block_sets[vid_a] & block_sets[vid_b]:
                    candidates.append(vid_b)
            self._conflict_candidates[vid_a] = candidates
            # ensure every vehicle has an entry even if it has no candidates
            

        # make the mapping symmetric so each vehicle can look up its own list
        symmetric: Dict[str, List[str]] = {vid: [] for vid in vehicle_ids}
        for vid_a, candidates in self._conflict_candidates.items():
            for vid_b in candidates:
                symmetric[vid_a].append(vid_b)
                symmetric[vid_b].append(vid_a)
        self._conflict_candidates = symmetric

    # ------------------------------------------------------------------
    # Block interval computation
    # ------------------------------------------------------------------

    def _build_station_platform_blocks(self):
        station_blocks = {}
        for block_id in set(self.edge_to_block.values()):
            m = _PLAT_BLOCK_RE.match(block_id)
            if m:
                station_blocks.setdefault(m.group(1), set()).add(block_id)
        return station_blocks

    def _build_block_intervals(
        self, vehicle_id: str
    ) -> List[BlockInterval]:
        """
        Derive a vehicle's block occupancy sequence from its current working
        timetable.

        Each BlockInterval covers the contiguous run of edges belonging to
        the same block section:
          entry_s = working timetable time of the first edge in the block
          exit_s  = working timetable time of the first edge of the *next*
                    block (or end-of-route sentinel if the route ends)

        Only edges from the vehicle's current position onward are included
        (past conflicts are ignored).
        """
        route_id   = self.routes[vehicle_id]
        edges      = self.static["routes"][route_id]["edges"]
        vec        = self.working[vehicle_id]
        start_idx  = self.prev_edge_index.get(vehicle_id, 0)

        intervals: List[BlockInterval] = []
        current_block: Optional[str] = None
        block_entry_s: int           = 0
        block_edge_idx: int          = start_idx

        for i in range(start_idx, len(edges)):
            t = int(vec[i])
            if t == PAD_VALUE:
                # end of real route — close the open interval
                if current_block is not None:
                    intervals.append(BlockInterval(
                        block_id  = current_block,
                        entry_s   = block_entry_s,
                        exit_s    = t,          # PAD signals route end
                        edge_idx  = block_edge_idx,
                    ))
                break

            edge      = edges[i]
            block_id  = self.edge_to_block.get(edge, edge)

            if block_id != current_block:
                # close previous interval
                if current_block is not None:
                    intervals.append(BlockInterval(
                        block_id  = current_block,
                        entry_s   = block_entry_s,
                        exit_s    = t,
                        edge_idx  = block_edge_idx,
                    ))
                # open new interval
                current_block  = block_id
                block_entry_s  = t
                block_edge_idx = i
        else:
            # loop finished without hitting PAD — close the last interval
            if current_block is not None:
                last_t = int(vec[len(edges) - 1])
                intervals.append(BlockInterval(
                    block_id  = current_block,
                    entry_s   = block_entry_s,
                    exit_s    = last_t,
                    edge_idx  = block_edge_idx,
                ))

        return intervals

    # ------------------------------------------------------------------
    # Conflict detection
    # ------------------------------------------------------------------
    def _record_unique_conflict(
        self,
        veh_id_a: str,
        veh_id_b: str,
        block_id: str,
    ) -> None:
        """Record a unique vehicle-pair/block conflict for this episode."""
        if veh_id_a == veh_id_b:
            return

        key = (
            min(veh_id_a, veh_id_b),
            max(veh_id_a, veh_id_b),
            block_id,
        )
        self.unique_conflicts.add(key)

    @property
    def unique_conflict_count(self) -> int:
        """Number of unique vehicle-pair/block conflicts this episode."""
        return len(self.unique_conflicts)

    def detect_conflicts(
        self, current_time: int, active_vehicles: List[str], active_reroutes: Dict[str,Dict] = None, intervals: Dict[str, List[BlockInterval]] = None,
    ) ->Tuple[Dict[str, Optional[Tuple[int, float, str]]],Dict[str, float]]:
        """
        Scan upcoming block occupancy intervals for every vehicle and return
        the earliest conflict as (edge_idx, time_to_conflict_s, conflict_vid) per vehicle.

        A conflict is defined as two vehicles being scheduled into the same
        block section with overlapping time windows [entry_s, exit_s).

        Only forward-looking intervals are considered (past the vehicle's
        current position, tracked via prev_edge_index).

        Parameters
        ----------
        current_time : current simulation time in seconds (from TraCI)

        Returns
        -------
        Dict[vehicle_id, (edge_idx, time_to_conflict_s, conflicting_vehicle_id) | None]
            edge_idx           — route-local index of the conflicting block entry
            time_to_conflict_s — seconds from now until the vehicle enters that
                                 block; always >= 0 since only forward intervals
                                 are considered
            conflicting_vehicle_id - The ID of the vehicle it has a conflct with it
            None               — no conflict detected for this vehicle
        """
        # Build block intervals for every vehicle once per call
        if intervals is None:
            intervals: Dict[str, List[BlockInterval]] = {
                vid: self._build_block_intervals(vid)
                for vid in active_vehicles
            }

        # For each vehicle track the earliest conflict seen so far as
        # (edge_idx, entry_s) — entry_s retained so we can pick the earliest
        # by time, then convert to time_to_conflict_s at the end.
        # Using entry_s rather than edge_idx as the comparison key handles the
        # edge case where two different blocks conflict and have the same index.
        active_reroutes = active_reroutes or {}
        best: Dict[str, Optional[Tuple[int, int, str]]] = {
            vid: None for vid in self.nominal   # (edge_idx, entry_s, conflicting_vehicle_id)
        }
        all_conflicts: Dict[str, float] = {
            vid: 0 for vid in self.nominal   
        }

        checked_pairs: set = set()

        for vid_a, candidates in self._conflict_candidates.items():
            if vid_a not in intervals:
                continue
            for vid_b in candidates:
                if vid_b not in intervals:
                    continue
                pair = frozenset((vid_a, vid_b))
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)

                # Find shared blocks and test for time overlap
                blocks_a = {iv.block_id: iv for iv in intervals[vid_a]}
                blocks_b = {iv.block_id: iv for iv in intervals[vid_b]}
                shared   = set(blocks_a) & set(blocks_b)

                for block_id in shared:
                    iv_a = blocks_a[block_id]
                    iv_b = blocks_b[block_id]

                    # Overlap: [entry_a, exit_a) ∩ [entry_b, exit_b) ≠ ∅
                    if iv_a.entry_s < iv_b.exit_s and iv_b.entry_s < iv_a.exit_s:
                        skip_a = {self.edge_to_block.get(e, e) for e in active_reroutes.get(vid_a, {}).get("skipped_edges", [])}
                        skip_b = {self.edge_to_block.get(e, e) for e in active_reroutes.get(vid_b, {}).get("skipped_edges", [])}
                        if block_id in skip_a or block_id in skip_b:
                            continue

                        # Record this conflict once for episode-level logging
                        self._record_unique_conflict(vid_a, vid_b, block_id)
                        # Add both conflicts to the global toll (Risk of double counting the number of conflicts?)
                        all_conflicts[vid_b] += 0.5 # Half a conflict added
                        all_conflicts[vid_a] += 0.5
                        # Update earliest conflict for vid_a
                        if best[vid_a] is None or iv_a.entry_s < best[vid_a][1]:
                            best[vid_a] = (iv_a.edge_idx, iv_a.entry_s, vid_b)

                        # Update earliest conflict for vid_b
                        if best[vid_b] is None or iv_b.entry_s < best[vid_b][1]:
                            best[vid_b] = (iv_b.edge_idx, iv_b.entry_s, vid_a)
        # Reroute conflicts
        reroute_conflicts = self._detect_reroute_conflicts(
            active_reroutes, intervals)
        
        for vid, info in reroute_conflicts.items():
            all_conflicts[vid] += 0.5
            all_conflicts[info[2]] += 0.5 
            if best.get(vid) is None or info[1] < best[vid][1]:
                best[vid] = info
        #===================================
        # Infrastructure conflict detection
        #===================================
        if self.disturbance_manager is not None:
            for vid in active_vehicles:
                if vid not in intervals:
                    continue
                for iv in intervals[vid]:
                    if not self.disturbance_manager.block_overlaps_closure(iv.block_id, iv.entry_s, iv.exit_s, current_time):
                        continue
                    existing = best.get(vid)
                    all_conflicts[vid] += 1 # One conflict added to the vehicle
                    if existing is None or iv.entry_s < existing[1]:
                        best[vid] = (iv.edge_idx, iv.entry_s, "__infrastructure__")
                    break  # earliest interval per vehicle is sufficient

        # Convert entry_s to time_to_conflict_s for the final output
        result: Dict[str, Optional[Tuple[int, float, str]]] = {}
        for vid, hit in best.items():
            if hit is None:
                result[vid] = None
            else:
                edge_idx, entry_s, conflict_vehicle_id = hit
                result[vid] = (edge_idx, float(max(0, entry_s - current_time)), conflict_vehicle_id)
        
        return result, all_conflicts

    def _block_window(self, vehicle_id, block_id, start_idx=None):
        route_id = self.routes[vehicle_id]
        edges    = self.static["routes"][route_id]["edges"]
        times    = self.working[vehicle_id]
        if start_idx is None:
            start_idx = self.prev_edge_index.get(vehicle_id, 0)
        entry_s = None
        for i in range(start_idx, len(edges)):
            e = edges[i]
            if self.edge_to_block.get(e, e) == block_id:
                if entry_s is None:
                    entry_s = times[i]
            elif entry_s is not None:
                return entry_s, times[i]
        return None, None
    
    def _detect_reroute_conflicts(
        self,
        active_reroutes: Dict,
        intervals: Dict[str, List[BlockInterval]],
    ) -> Dict[str, tuple[int,float,str]]:
        """
        Detect conflicts for vehicles currently on a detour.
        Uses the skipped block's working timetable window as the rerouted
        vehicle's occupancy, and compares against opposite-track vehicles'
        scheduled entry into the detour block.
        """
        results = {}

        for vid, reroute in active_reroutes.items():
            skipped_edges   = reroute.get("skipped_edges", [])
            detour_blocks   = [self.edge_to_block.get(edge, edge) for edge in reroute.get("detour_edges")]

            if not skipped_edges or not detour_blocks:
                continue

            # The rerouted vehicle's occupancy window = skipped block's
            # scheduled time in the working timetable
            skipped_blocks = [self.edge_to_block.get(e, e) for e in skipped_edges]

            start_idx = reroute["reentry_idx"] - len(skipped_edges) - 1

            if reroute.get("reroute_type") == "platform_swap":
                reroute_times = {detour_blocks[i]: self._block_window(vid, skipped_blocks[i], start_idx) for i in range(len(skipped_blocks))}
            else:
                reroute_times = {detour_blocks[1]: self._block_window(vid, skipped_blocks[0], start_idx)}
            
            if not reroute_times:
                continue

            # Check all candidates for overlap on the detour block
            for other_vid in self._conflict_candidates.get(vid, []):
                if other_vid in active_reroutes:
                    continue  # both rerouting, separate case
                for interval in intervals.get(other_vid, []):
                    if interval.block_id not in detour_blocks:
                        continue

                    w = reroute_times.get(interval.block_id)
                    if w is None or w[0] is None:
                        continue

                    # Standard overlap test
                    if w[0] < interval.exit_s and interval.entry_s < w[1]:
                        self._record_unique_conflict(vid, other_vid, interval.block_id)

                        if vid not in results or interval.entry_s < results[vid][1]:
                            results[vid] = (active_reroutes.get(vid).get("reentry_idx"), interval.entry_s, other_vid)
                    continue  # found the detour block interval for this vehicle

        return results

    # ------------------------------------------------------------------
    # Working timetable update
    # ------------------------------------------------------------------

    def _propagate_delay(
        self, vehicle_id: str, from_index: int, delay_s: int
    ) -> None:
        """Shift all working timetable entry times from from_index onward."""
        vec  = self.working[vehicle_id]
        mask = np.arange(len(vec)) >= from_index
        mask &= vec != PAD_VALUE
        vec[mask] += int(delay_s)

    def _update_working(self, vehicle_id: str, edge_idx: int, current_time: int) -> None:
        """Update the working timetable according to delay"""
        if edge_idx is None:
            return

        vec = self.working[vehicle_id]
        # --- Case 1: vehicle has moved to a new edge (existing logic) ---
        if edge_idx != self.prev_edge_index[vehicle_id]:
            self.entry_times[vehicle_id]     = current_time
            self.prev_edge_index[vehicle_id] = edge_idx
            scheduled_entry = int(vec[edge_idx])
            delay           = current_time - scheduled_entry
            self.working_delays[vehicle_id] = max(0, delay)
            if delay > 0:
                self._propagate_delay(vehicle_id, edge_idx, delay)
            return

        # --- Case 2: vehicle still on same edge, check if next entry time passed ---
        next_idx = edge_idx + 1
        if next_idx >= len(vec):
            return

        next_scheduled = int(vec[next_idx])
        if next_scheduled == PAD_VALUE:
            return

        if current_time > next_scheduled:
            overrun = current_time - next_scheduled
            self.working_delays[vehicle_id] = overrun
            self._propagate_delay(vehicle_id, next_idx, overrun)

    def _absolute_delay(self, vehicle_id: str, edge_idx: int) -> int:
        """Calculate the absolute delay"""
        work, nom = self.working[vehicle_id], self.nominal[vehicle_id]
        ref = edge_idx + 1  # next entry is where an overrun shows up first
        if ref < len(work) and work[ref] != PAD_VALUE:
            abs_delay = int(work[ref]) - int(nom[ref])
        else:
            abs_delay = int(work[edge_idx]) - int(nom[edge_idx])  # last real edge
        return max(0, abs_delay)

    def update(self, vehicle_id: str, edge_idx: int, current_time: int) -> None:
        """Update both the working and compute the absolute delay compared to the original timetable"""
        if edge_idx is None:
            return
        self._update_working(vehicle_id, edge_idx, current_time)
        self.absolute_delays[vehicle_id] = self._absolute_delay(vehicle_id, edge_idx)

    def expected_finish_s(self, vid) -> float:
        """
        Calculate the expected finish time for a vehicle according to the working timetable.
        """
        return float(self.working[vid][self._last_idx[vid]] + self._last_trav[vid])
    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def print_vehicle(
        self,
        vehicle_id: str,
        working:    bool = False,
    ) -> None:
        """Print the timetable for a single vehicle."""
        vec      = self.working[vehicle_id] if working else self.nominal[vehicle_id]
        route_id = self.routes[vehicle_id]
        edges    = self.static["routes"][route_id]["edges"]
        label    = "working" if working else "nominal"

        print(f"\n  Vehicle : {vehicle_id}  [{label}]")
        print(f"  Route   : {route_id}")
        print(f"  {'#':<5} {'edge':<40} {'entry (s)':>10} {'entry (hh:mm:ss)':>16}")
        print(f"  {'-'*5} {'-'*40} {'-'*10} {'-'*16}")

        for i, (edge_id, t) in enumerate(zip(edges, vec)):
            if t == PAD_VALUE:
                break
            t      = int(t)
            hh, r  = divmod(t, 3600)
            mm, ss = divmod(r, 60)
            marker = "  [STOP]" if _is_platform_edge(edge_id) else ""
            print(f"  {i:<5} {edge_id:<40} {t:>10}"
                  f"  {hh:02d}:{mm:02d}:{ss:02d}{marker}")

    def print_all(
        self,
        working: bool = False,
    ) -> None:
        """Print timetables for all vehicles."""
        label = "working" if working else "nominal"
        print(f"\n{'='*60}")
        print(f"  ALL VEHICLE TIMETABLES  [{label}]")
        print(f"  Vehicles : {len(self.nominal)}")
        print(f"{'='*60}")
        for vehicle_id in self.nominal:
            self.print_vehicle(vehicle_id, working)
        print(f"\n{'='*60}")