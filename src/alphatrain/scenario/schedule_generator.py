"""
Schedule Generator
==================
Generates a vehicles.rou.xml for one simulation episode.
Receives pre-loaded static data from schedule_loader.load_static_data()
and a DifficultyConfig from difficulty.py.
No file I/O happens here except the final XML write.

Typical usage:

    from alphatrain.scenario.schedule_loader import load_static_data
    from alphatrain.config.difficulty import DifficultyConfig, PRESETS
    from alphatrain.scenario.schedule_generator import ScheduleGenerator

    # Once before training loop
    static = load_static_data("routes.rou.xml", "vehicles.rou.xml", "additional.add.xml")

    # Each episode
    cfg = DifficultyConfig(**PRESETS["medium"])
    cfg.base_trains_per_station = {"Eksjo": 2, "Vetlanda": 2, "Nassjo_branch": 1}

    gen      = ScheduleGenerator(static, cfg, seed=episode)
    vehicles = gen.generate()
    gen.write(vehicles, "vehicles_episode.rou.xml")
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from alphatrain.scenario.vehicle_types import CARGO_TYPES
from alphatrain.config.difficulty import (
    DifficultyConfig,
    DEPARTURE_BUFFER,
    VTYPE_COLORS,
    WORK_RATIO_RANGE,
    stochastic_round,
)


# ============================================================================
# Data classes
# ============================================================================

@dataclass
class StopSpec:
    bus_stop_id:  str
    duration_s:   float
    station_role: str
    passengers: Optional[int] = None   # passenger trains
    alighting: Optional[int] = None   # How much of the load is being removed at this station



@dataclass
class ScheduledVehicle:
    vehicle_id: str
    route_id:   str
    route_type: str
    vtype_id:   str
    sigma:      float
    depart_s:   float
    stops:      List[StopSpec]
    total_bookings: int = 0
    work_ratio: Optional[float] = None   # passenger trains only — fraction of load traveling for work
    cargo_type: Optional[str]   = None   # cargo trains only — cargo sub-type


# ============================================================================
# Schedule Generator
# ============================================================================

class ScheduleGenerator:

    def __init__(self, static: Dict, cfg: DifficultyConfig, traversal_times: Dict[str, int],seed: int = 0):
        self._static = static
        self._cfg    = cfg
        self._rng    = random.Random(seed)
        self._seed   = seed
        self._traversal_times = traversal_times

        # station_routes is looked up directly from static — no per-call scanning

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> List[ScheduledVehicle]:
        departures = self._schedule_departures()
        return self._assemble_vehicles(departures)

    def write(self, vehicles: List[ScheduledVehicle], output_path: str):
        _write_xml(vehicles, output_path, self._seed, self._cfg)

    # ------------------------------------------------------------------
    # Latest valid departure time per route
    # ------------------------------------------------------------------

    def _latest_departure(self, route_id: str) -> float:
        """
        Last moment a train can depart and still complete the route
        before episode end in ideal conditions.

            latest = sim_duration
                     - traversal_time
                     - DEPARTURE_BUFFER
        """
        info        = self._static["routes"][route_id]
        rtype       = info["route_type"]
        traversal   = self._traversal_times.get(rtype, 1800)#Now includes stop
        latest      = (
            self._cfg.sim_duration_s
            - traversal
            - DEPARTURE_BUFFER
        )
        return max(latest, float(self._cfg.warmup_s))

    def _ceiling_for_pool(self, pool: List[str]) -> float:
        """
        Latest valid departure across a pool — derived from the longest
        (most time-consuming) route in it. Using the worst case (longest traversal time) means
        slot_gap and max_trains are computed conservatively: every train
        assigned to any slot is guaranteed enough time to finish regardless
        of which specific route it is later assigned.
        """
        #return min(self._latest_departure(rid) for rid in pool) #For a schedule where the the routes in a pool have different latest_departure times
        return min(self._latest_departure(rid) for rid in pool)

    # ------------------------------------------------------------------
    # Train count resolution
    # ------------------------------------------------------------------

    def _train_counts(self) -> Dict[str, int]:
        """
        Returns {station: n_trains} after applying the difficulty multiplier.
        Result is always a whole number (rounded, minimum 1 if base > 0).
        """
        counts = {}
        for station, base in self._cfg.base_trains_per_station.items():
            if base <= 0:
                continue
            scaled = base * self._cfg.train_count_multiplier
            counts[station] = max(1, stochastic_round(scaled, self._rng))
        return counts

    # ------------------------------------------------------------------
    # vType assignment — largest-remainder rounding
    # ------------------------------------------------------------------

    def _assign_vtypes(self, n: int) -> List[str]:
        """
        Distribute n trains across vtypes according to cfg.vtype_proportions
        using largest-remainder method so total is always exactly n.
        """
        props  = self._cfg.vtype_proportions
        vtypes = list(props.keys())
        exact  = {vt: props[vt] * n for vt in vtypes}
        floors = {vt: int(v) for vt, v in exact.items()}
        remainder = n - sum(floors.values())

        # Distribute remaining slots by largest fractional part
        fracs = sorted(vtypes, key=lambda vt: -(exact[vt] - floors[vt]))
        for i in range(remainder):
            floors[fracs[i]] += 1

        # Build list in shuffled order
        result = []
        for vt, count in floors.items():
            result.extend([vt] * count)
        self._rng.shuffle(result)
        return result

    # ------------------------------------------------------------------
    # Departure scheduling
    # ------------------------------------------------------------------

    def _sample_gap(self, mean: float) -> float:
        """
        Sample one inter-departure gap.
        Poisson mode: exponential distribution clipped to [min, max].
        Fixed mode:   mean gap with optional small jitter.
        """
        min_h = float(self._cfg.min_headway_s)
        max_h = float(self._cfg.max_headway_s) if self._cfg.max_headway_s else math.inf

        if self._cfg.departure_mode == "fixed":
            gap = mean
        else:
            # Poisson: exponential inter-arrivals
            gap = self._rng.expovariate(1.0 / mean)

        return max(min_h, min(gap, max_h))

    def _schedule_for_station(
        self,
        station:   str,
        n_trains:  int,
        pool:      List[str],
        tier:      str,
        t_start:   float,
        t_ceiling: float,
    ) -> List[Tuple[float, str, str]]:
        """
        Slot-based departure scheduling:

        1. Derive max_trains — the most trains that physically fit in
           [t_start, t_ceiling] given min_headway_s spacing.
        2. slot_gap = usable / max_trains — spacing as if all slots filled.
        3. Assign n_trains to the first n_trains slots starting at t_start.
           Remaining slots are left empty; trains are always front-loaded.
        4. Apply Poisson/fixed jitter around each slot anchor, floored at
           min_headway_s and ceilinged at max_headway_s.
        """
        if not pool:
            print(f"  Warning: empty route pool for station '{station}' tier '{tier}'")
            return []

        usable = t_ceiling - t_start
        if usable <= 0:
            print(f"  Warning: no usable window for station '{station}' — skipping")
            return []

        min_h      = float(self._cfg.min_headway_s)
        max_trains = max(1, int(usable / min_h))
        slot_gap   = usable / max_trains

        if n_trains > max_trains:
            print(
                f"  Warning: station '{station}' requested {n_trains} trains "
                f"but window only fits {max_trains} — capping"
            )
            n_trains = max_trains

        events: List[Tuple[float, str, str]] = []
        t = t_start + self._rng.uniform(0, slot_gap)  # So the first departure isn't always exactly at t_start

        for _ in range(n_trains):
            route_id = self._random_route_pick(pool)
            events.append((round(t, 1), route_id, station))
            t += self._sample_gap(slot_gap)

        return events

    def _random_route_pick(self, pool: List[str]) -> str:
        """
        Pick a random route from the pool
        No weight
        """
        return self._rng.choice(pool)

    def _schedule_departures(self) -> List[Tuple[float, str, str]]:
        """
        Returns sorted [(depart_s, route_id, station), ...].

        Long-tier logic (unchanged):
        1. Schedule all long-pool routes first across [warmup, latest_long].
        2. If medium_routes_depart_last, schedule medium-pool routes in
            [after_last_long_departure, latest_medium].
        3. Otherwise interleave freely.

        medium_short_mix logic (new — mirrors long-tier structure):
        Same pattern, medium pool takes the primary slot and short pool
        fills in via short_routes_depart_last, split by medium_short_ratio.

        Default (short/medium) logic:
        Single-pool scheduling as before. For tier="medium" specifically,
        if the station's requested count gets capped by window capacity,
        the shortfall is padded with short-route departures scheduled
        after the medium window closes — reactive, only engages on cap,
        and never exceeds the originally requested n_trains.
        """
        cfg    = self._cfg
        tier   = cfg.route_tier
        counts = self._train_counts()
        station_routes = self._static["station_routes"]
        all_events: List[Tuple[float, str, str]] = []

        if tier == "long":
            # --- unchanged ---
            long_events:   List[Tuple[float, str, str]] = []
            medium_events: List[Tuple[float, str, str]] = []

            for station, n_trains in counts.items():
                long_from   = station_routes.get(station, {}).get("long",   [])
                medium_from = station_routes.get(station, {}).get("medium", [])

                n_long   = round(n_trains * cfg.long_medium_ratio)
                n_medium = n_trains - n_long

                if not long_from:
                    n_medium = n_trains
                    n_long = 0

                if long_from and n_long > 0:
                    ceiling_long = self._ceiling_for_pool(long_from)
                    evts = self._schedule_for_station(
                        station, n_long, long_from, "long",
                        t_start=float(cfg.warmup_s),
                        t_ceiling=ceiling_long,
                    )
                    long_events.extend(evts)

                if medium_from and n_medium > 0:
                    ceiling_medium = self._ceiling_for_pool(medium_from)
                    if cfg.medium_routes_depart_last and long_events:
                        station_long = [e for e in long_events if e[2] == station]
                        t_after_long = (
                            max(e[0] for e in station_long) + cfg.min_headway_s
                            if station_long else float(cfg.warmup_s)
                        )
                    else:
                        t_after_long = float(cfg.warmup_s)

                    evts = self._schedule_for_station(
                        station, n_medium, medium_from, "medium",
                        t_start=t_after_long,
                        t_ceiling=ceiling_medium,
                    )
                    medium_events.extend(evts)

            all_events = long_events + medium_events

        elif tier == "medium_short_mix":
            medium_events: List[Tuple[float, str, str]] = []
            short_events:  List[Tuple[float, str, str]] = []

            for station, n_trains in counts.items():
                medium_from = station_routes.get(station, {}).get("medium", [])
                short_from  = station_routes.get(station, {}).get("short",  [])

                n_medium = round(n_trains * cfg.medium_short_ratio)
                n_short  = n_trains - n_medium

                if not medium_from:
                    n_short  = n_trains
                    n_medium = 0

                if medium_from and n_medium > 0:
                    ceiling_medium = self._ceiling_for_pool(medium_from)
                    evts = self._schedule_for_station(
                        station, n_medium, medium_from, "medium",
                        t_start=float(cfg.warmup_s),
                        t_ceiling=ceiling_medium,
                    )
                    medium_events.extend(evts)

                if short_from and n_short > 0:
                    ceiling_short = self._ceiling_for_pool(short_from)
                    if cfg.short_routes_depart_last and medium_events:
                        station_medium = [e for e in medium_events if e[2] == station]
                        t_after_medium = (
                            max(e[0] for e in station_medium) + cfg.min_headway_s
                            if station_medium else float(cfg.warmup_s)
                        )
                    else:
                        t_after_medium = float(cfg.warmup_s)

                    evts = self._schedule_for_station(
                        station, n_short, short_from, "short",
                        t_start=t_after_medium,
                        t_ceiling=ceiling_short,
                    )
                    short_events.extend(evts)

            all_events = medium_events + short_events

        else:
            for station, n_trains in counts.items():
                routes_from = station_routes.get(station, {}).get(tier, [])
                if not routes_from:
                    continue
                ceiling = self._ceiling_for_pool(routes_from)
                events = self._schedule_for_station(
                    station, n_trains, routes_from, tier,
                    t_start=float(cfg.warmup_s),
                    t_ceiling=ceiling,
                )
                all_events.extend(events)

                if tier == "medium" and len(events) < n_trains:
                    shortfall  = n_trains - len(events)
                    short_from = station_routes.get(station, {}).get("short", [])
                    if short_from:
                        ceiling_short = self._ceiling_for_pool(short_from)
                        t_after_medium = (
                            max(e[0] for e in events) + cfg.min_headway_s
                            if events else float(cfg.warmup_s)
                        )
                        pad_events = self._schedule_for_station(
                            station, shortfall, short_from, "short",
                            t_start=t_after_medium,
                            t_ceiling=ceiling_short,
                        )
                        all_events.extend(pad_events)
                        if len(pad_events) < shortfall:
                            print(f"  Note: station '{station}' padded {len(pad_events)}/{shortfall} "
                                f"short-route departures after medium cap — still short of target.")

        all_events.sort(key=lambda x: x[0])
        return all_events



    # ------------------------------------------------------------------
    # Vehicle assembly
    # ------------------------------------------------------------------

    def _sample_stop_duration(self, station_role: str) -> float:
        params = self._cfg.stop_duration.get(
            station_role,
            self._cfg.stop_duration["intermediate"],
        )
        dist = params.get("dist", "normal")
        lo   = params.get("min_s", 240)
        hi   = params.get("max_s", 420)

        if dist == "fixed":
            return float(lo)
        
        if dist == "uniform":
            return self._rng.uniform(lo, hi)
        
        if dist == "half_normal":
            extra = abs(self._rng.gauss(0, params.get("std_s", 60)))
            return round(min(lo+extra, hi), 1)

        raise ValueError(f"Unknown stop-duration distribution: {dist}")
    
########################### Values needed to model costs later (change according to reasonable)###########################################
    def _sample_bookings(self, load_type: str) -> int:
        """Samples load bookings count for a stop based on station role and config parameters."""
        params = self._cfg.demand_bookings.get(
            load_type)

        mean = params.get("mean", 500)
        std  = params.get("std", 200)
        lo   = params.get("min", 0)
        hi   = params.get("max", 1500)

        raw = self._rng.gauss(mean, std)
        return int(max(lo, min(hi, round(raw))))
    
########################################################################
    def _build_stops(self, route_id: str, vtype_id: str) -> Tuple[List[StopSpec], int]:
        """Builds the stops for a vehicle and states the number of passengers that alight at that station"""
        is_cargo = vtype_id == "cargo_train"
        route_stops = self._static["route_stops"][route_id]
        n_stops = len(route_stops)
        stops = []

        if is_cargo:
            # Sample total cargo once for the entire route
            total_cargo = self._sample_bookings("cargo")  # Check if I want to have distribution that depends 

            # Distribute alightings — only at branch and end stations
            # Last stop absorbs all remaining cargo
            remaining = total_cargo
            for i, entry in enumerate(route_stops):
                role = entry["station_role"]
                is_last = i == n_stops - 1

                if is_last:
                    alighting = remaining
                elif role in ("branch", "central"):
                    # Sample a fraction of remaining cargo to alight here
                    fraction  = self._rng.uniform(0.1, 0.3) # Set these to dictate how much of the cargo is left at intermediate stops
                    alighting = int(round(remaining * fraction))
                    remaining -= alighting
                else:
                    alighting = 0  # intermediate stops: no cargo alighting

                stops.append(StopSpec(
                    bus_stop_id  = entry["stop_id"],
                    duration_s   = self._sample_stop_duration(role),
                    station_role = role,
                    alighting   = alighting,
                ))
            return stops, total_cargo

        else:
            # Sample total passengers once for the entire route
            total_passengers = self._sample_bookings("passengers")

            # Distribute alightings across all stops
            # Last stop absorbs all remaining passengers
            remaining = total_passengers
            for i, entry in enumerate(route_stops):
                role    = entry["station_role"]
                is_last = i == n_stops - 1

                if is_last:
                    alighting = remaining
                elif role == "central":
                    fraction  = self._rng.uniform(0.2, 0.5)
                    alighting = int(round(remaining * fraction))
                    remaining -= alighting
                else:
                    # Sample a fraction of remaining passengers to alight here
                    fraction  = self._rng.uniform(0.1, 0.4)
                    alighting = int(round(remaining * fraction))
                    remaining -= alighting

                stops.append(StopSpec(
                    bus_stop_id  = entry["stop_id"],
                    duration_s   = self._sample_stop_duration(role),
                    station_role = role,
                    alighting   = alighting,
                ))
            return stops, total_passengers
        

    def _assemble_vehicles(
        self, departures: List[Tuple[float, str, str]]
    ) -> List[ScheduledVehicle]:
        id_counters: Dict[str, int] = defaultdict(int)

        # Pre-assign vtypes per station using largest-remainder
        station_vtypes: Dict[str, List[str]] = {}
        station_counts: Dict[str, int] = defaultdict(int)
        for _, _, station in departures:
            station_counts[station] += 1
        for station, n in station_counts.items():
            station_vtypes[station] = self._assign_vtypes(n)

        station_indices: Dict[str, int] = defaultdict(int)
        vehicles: List[ScheduledVehicle] = []

        for depart_s, route_id, station in departures:
            n   = id_counters[route_id]
            vid = f"{route_id}_{n:04d}"
            id_counters[route_id] += 1

            si     = station_indices[station]
            vtype  = station_vtypes[station][si % len(station_vtypes[station])]
            station_indices[station] += 1

            stops, total_bookings = self._build_stops(route_id, vtype)

            # Cost attributes which relates to the cost rate for the vehicle type
            is_cargo   = vtype == "cargo_train"
            work_ratio = None
            cargo_type = None
            if is_cargo:
                cargo_type = self._rng.choice(CARGO_TYPES) # Uniform random choice of cargo type for cargo trains
            else:
                lo, hi = WORK_RATIO_RANGE
                work_ratio = self._rng.uniform(lo, hi)
            
            vehicles.append(ScheduledVehicle(
                vehicle_id = vid,
                route_id   = route_id,
                route_type = self._static["routes"][route_id]["route_type"],
                vtype_id   = vtype,
                sigma      = self._cfg.sigma,
                depart_s   = depart_s,
                stops      = stops,
                total_bookings      = total_bookings,
                work_ratio = work_ratio,
                cargo_type = cargo_type,
            ))

        return vehicles


# ============================================================================
# XML writer
# ============================================================================

def _write_xml(
    vehicles:    List[ScheduledVehicle],
    output_path: str,
    seed:        int,
    cfg:         DifficultyConfig,
):
    vehicles = sorted(vehicles, key=lambda v: int(v.depart_s))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(
            f'<!-- schedule_generator.py | seed={seed} | tier={cfg.route_tier} | '
            f'sigma={cfg.sigma} | vehicles={len(vehicles)} -->\n'
        )
        f.write('<routes>\n\n')

        for v in vehicles:
            color = VTYPE_COLORS.get(v.vtype_id, "255,255,255")
            tag = f"work_ratio={v.work_ratio:.2f}" if v.work_ratio is not None else f"cargo_type={v.cargo_type}"
            f.write(
                f'    <vehicle id="{v.vehicle_id}" '
                f'type="{v.vtype_id}" '
                f'route="{v.route_id}" '
                f'depart="{int(v.depart_s)}" '
                f'color="{color}"> <!-- {tag} -->\n'
            )
            for stop in v.stops:
                f.write(
                    f'        <stop busStop="{stop.bus_stop_id}" '
                    f'duration="{stop.duration_s}"/>'
                    f' <!-- {stop.station_role} -->\n'
                )
            f.write('    </vehicle>\n')

        f.write('\n</routes>\n')

    print(
        f"  ✓ {output_path}  "
        f"({len(vehicles)} vehicles | tier={cfg.route_tier} | "
        f"sigma={cfg.sigma} | seed={seed})"
    )