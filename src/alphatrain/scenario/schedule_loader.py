"""
Schedule Loader
===============
Reads routes.rou.xml and vehicles.rou.xml **once** at startup and stores
everything in plain dictionaries. Call load_static_data() before your
training loop and pass the result into ScheduleGenerator each episode.

Typical usage in your TraCI env:

    from alphatrain.scenario.schedule_loader import load_static_data
    from alphatrain.scenario.schedule_generator import ScheduleGenerator

    # --- Once, before any episode ---
    static = load_static_data(
        routes_file     = "routes.rou.xml",
        vehicles_file   = "vehicles.rou.xml",
        additional_file = "additional.add.xml",
    )

    # --- Each episode ---
    gen = ScheduleGenerator(static, cfg, seed=episode_seed)
    gen.write("vehicles_episode.rou.xml")
    traci.start([..., "--route-files", "routes.rou.xml,vehicles_episode.rou.xml"])

Returned dict shape (StaticData):
    {
        "routes": {
            "<route_id>": {
                "edges":      [str, ...],
                "route_type": "line" | "through" | "roundtrip_line" | "roundtrip_through",
                "line_name":  str,
                "direction":  "t0" | "t1" | "",
                "n_stops":    n_stops,
            },
            ...
        },
        "vehicle_types": {
            "<vtype_id>": {
                "accel":      float | None,
                "decel":      float | None,
                "max_speed":  float | None,
                "length":     float | None,
                "raw":        dict,   # all XML attributes as-is
            },
            ...
        },
        "bus_stops": {
            "<stop_id>": {
                "edge":       str,
                "lane":       str,
                "start_pos":  float | None,
                "end_pos":    float | None,
            },
            ...
        },
        "station_roles": {
            "<station_name>": "central" | "branch" | "intermediate",
            ...
        },
        "stop_index": {
            # edge_id -> stop_id  (for quick lookup during route traversal)
            "<platform_edge_id>": "<stop_id>",
            ...
        },
        "route_stops": {
            # Pre-built ordered stop sequence per route.
            # Generator looks up route_id directly — no edge walking at
            # vehicle assembly time.
            "<route_id>": [
                {"stop_id": str, "station_role": str},
                ...
            ],
            ...
        },
        "station_routes": {
            # Routes indexed by their origin station (first platform edge).
            # Covers all stations including central — include a station name
            # in cfg.base_trains_per_station to schedule departures from it.
            # Further split by route tier for direct pool lookup in generator.
            "<station_name>": {
                "short":  [route_id, ...],   # line routes
                "medium": [route_id, ...],   # through + roundtrip_line
                "long":   [route_id, ...],   # roundtrip_through
            },
            ...
        },
    }
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Dict, List, Optional

# Type alias for the static data bundle
StaticData = Dict


# ============================================================================
# Public entry point
# ============================================================================

def load_static_data(
    routes_file: str,
    vehicles_file: str,
    additional_file: str,
    verbose: bool = True,
    net_file: Optional[str] = None,
) -> StaticData:
    """
    Parse all three XML files and return a single StaticData dict.
    Call this once before your training loop.
    """
    if verbose:
        print("=" * 60)
        print("SCHEDULE LOADER — reading static data")
        print("=" * 60)

    routes        = _parse_routes(routes_file, verbose)
    vehicle_types = _parse_vehicle_types(vehicles_file, verbose)
    bus_stops     = _parse_bus_stops(additional_file, verbose)
    station_roles = _classify_station_roles(routes, verbose)
    stop_index    = _build_stop_index(bus_stops)
    route_stops     = _build_route_stops(routes, stop_index, station_roles, verbose)
    station_routes  = _build_station_routes(routes, verbose)
    edge_lengths = _parse_edge_lengths(net_file, verbose) if net_file else {}

    static: StaticData = {
        "routes":         routes,
        "vehicle_types":  vehicle_types,
        "bus_stops":      bus_stops,
        "station_roles":  station_roles,
        "stop_index":     stop_index,
        "route_stops":    route_stops,
        "station_routes": station_routes,
        "edge_lengths":   edge_lengths,
    }

    if verbose:
        _print_summary(static)

    return static


# ============================================================================
# Routes  (routes.rou.xml  ->  <route> elements)
# ============================================================================

def _classify_route(rid: str):
    """Return (route_type, line_name, direction) for a route id."""
    if rid.startswith("roundtrip_") and "_via_" in rid:
        return "roundtrip_through", rid, ""
    if rid.startswith("roundtrip_"):
        return "roundtrip_line", rid, ""
    if rid.startswith("through_"):
        return "through", rid, ""
    m = re.match(r"^(line_.+)_(t0|t1)$", rid)
    if m:
        return "line", m.group(1), m.group(2)
    # Fallback — treat as a plain line, no direction
    return "line", rid, ""


def _parse_routes(routes_file: str, verbose: bool) -> Dict:
    tree = ET.parse(routes_file)
    routes: Dict = {}

    for elem in tree.getroot().findall("route"):
        rid   = elem.get("id", "")
        edges = elem.get("edges", "").split()
        rtype, line_name, direction = _classify_route(rid)
        n_stops     = sum(
                1 for e in edges
                if re.match(r"^(.+)_platform_\d+$", e))


        routes[rid] = {
            "edges":      edges,
            "route_type": rtype,
            "line_name":  line_name,
            "direction":  direction,
            "n_stops":    n_stops,
        }

    if verbose:
        print(f"\n  routes.rou.xml    : {len(routes)} routes")
    return routes


# ============================================================================
# Vehicle types  (vehicles.rou.xml  ->  <vType> elements)
# ============================================================================

def _safe_float(val: Optional[str]) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except ValueError:
        return None


def _parse_vehicle_types(vehicles_file: str, verbose: bool) -> Dict:
    tree = ET.parse(vehicles_file)
    vtypes: Dict = {}

    for elem in tree.getroot().findall("vType"):
        vid = elem.get("id", "")
        vtypes[vid] = {
            "accel":     _safe_float(elem.get("accel")),
            "decel":     _safe_float(elem.get("decel")),
            "max_speed": _safe_float(elem.get("maxSpeed")),
            "length":    _safe_float(elem.get("length")),
            "raw":       dict(elem.attrib),   # full attribute dict for anything else
        }

    if verbose:
        print(f"  vehicles.rou.xml  : {len(vtypes)} vehicle types")
    return vtypes


# ============================================================================
# Bus stops  (additional.add.xml  ->  <busStop> elements)
# ============================================================================

def _parse_bus_stops(additional_file: str, verbose: bool) -> Dict:
    tree = ET.parse(additional_file)
    stops: Dict = {}

    for elem in tree.getroot().findall("busStop"):
        sid  = elem.get("id", "")
        lane = elem.get("lane", "")
        # lane is "{edge}_0"; strip trailing "_0" to get edge id
        edge = lane.rsplit("_", 1)[0] if "_" in lane else lane

        stops[sid] = {
            "edge":      edge,
            "lane":      lane,
            "start_pos": _safe_float(elem.get("startPos")),
            "end_pos":   _safe_float(elem.get("endPos")),
        }

    if verbose:
        print(f"  additional.add.xml: {len(stops)} bus stops")
    return stops


# ============================================================================
# Station role classification
# ============================================================================

def _classify_station_roles(routes: Dict, verbose: bool) -> Dict[str, str]:
    """
    Central      — appears in routes from the most distinct lines.
    Branch       — appears in only one line.
    Intermediate — everything in between.
    """
    station_lines: Dict[str, set] = defaultdict(set)

    for rid, info in routes.items():
        if info["route_type"] not in ("line", "through"):
            continue
        for edge in info["edges"]:
            m = re.match(r"^(.+)_platform_\d+$", edge)
            if m:
                station_lines[m.group(1)].add(info["line_name"])

    if not station_lines:
        return {}

    max_lines = max(len(v) for v in station_lines.values())
    roles: Dict[str, str] = {}

    for station, lines in station_lines.items():
        n = len(lines)
        if n == max_lines:
            roles[station] = "central"
        elif n == 1:
            roles[station] = "branch"
        else:
            roles[station] = "intermediate"

    if verbose:
        counts: Dict[str, int] = defaultdict(int)
        for r in roles.values():
            counts[r] += 1
        print(f"  Station roles     : {dict(counts)}")

    return roles


# ============================================================================
# Stop index  (platform_edge -> stop_id)
# ============================================================================

def _build_stop_index(bus_stops: Dict) -> Dict[str, str]:
    """
    Inverts the bus_stops dict so the generator can look up
    stop_id by edge_id in O(1) rather than scanning.
    """
    return {info["edge"]: sid for sid, info in bus_stops.items()}


# ============================================================================
# Route stops  (route_id -> ordered stop sequence)
# ============================================================================

def _build_route_stops(
    routes:        Dict,
    stop_index:    Dict[str, str],
    station_roles: Dict[str, str],
    verbose:       bool,
) -> Dict[str, List[Dict]]:
    """
    Pre-builds the ordered stop sequence for every route.
    Walks each route's edge list once here so the generator never
    needs to do edge-walking at vehicle assembly time — it just looks
    up route_id and iterates the result.

    Each entry: {"stop_id": str, "station_role": str}
    """
    route_stops: Dict[str, List[Dict]] = {}

    for route_id, info in routes.items():
        stops: List[Dict] = []
        for edge in info["edges"]:
            stop_id = stop_index.get(edge)
            if stop_id is None:
                continue
            m       = re.match(r"^(.+)_platform_\d+$", edge)
            station = m.group(1) if m else edge
            role    = station_roles.get(station, "intermediate")
            stops.append({"stop_id": stop_id, "station_role": role})
        route_stops[route_id] = stops

    if verbose:
        total_stops = sum(len(v) for v in route_stops.values())
        print(f"  Route stop seqs   : {len(route_stops)} routes, {total_stops} stops total")

    return route_stops



# ============================================================================
# Station routes  (station -> routes by tier)
# ============================================================================

def _build_station_routes(routes: Dict, verbose: bool) -> Dict[str, Dict[str, List[str]]]:
    """
    Indexes routes by their origin station (first platform edge) and tier.
    Built once so the generator never needs to scan routes per station.

    Covers all stations including central — add a station to
    cfg.base_trains_per_station to schedule departures from it.
    """
    TIER: Dict[str, str] = {
        "line":               "short",
        "through":            "medium",
        "roundtrip_line":     "medium",
        "roundtrip_through":  "long",
    }

    station_routes: Dict[str, Dict[str, List[str]]] = defaultdict(
        lambda: {"short": [], "medium": [], "long": []}
    )

    for route_id, info in routes.items():
        # First platform edge determines origin station
        origin = None
        for edge in info["edges"]:
            m = re.match(r"^(.+)_platform_\d+$", edge)
            if m:
                origin = m.group(1)
                break

        if origin is None:
            continue  # no platform edges — skip

        tier = TIER.get(info["route_type"], "short")
        station_routes[origin][tier].append(route_id)

    # Convert defaultdict to plain dict for cleaner access
    result = {s: dict(tiers) for s, tiers in station_routes.items()}

    if verbose:
        print(f"  Station origins   : {len(result)} stations with departing routes")

    return result
# ============================================================================
# Edge length lookup for the entire network
# ============================================================================
def _parse_edge_lengths(net_file: str, verbose: bool) -> Dict[str, float]:
    """edge_id -> length (m) from the compiled .net.xml; internal edges skipped."""
    lengths: Dict[str, float] = {}
    for _, elem in ET.iterparse(net_file, events=("end",)):
        if elem.tag == "edge":
            if elem.get("function") != "internal":
                lane = elem.find("lane")
                if lane is not None:
                    lengths[elem.get("id")] = float(lane.get("length"))
            elem.clear()
    if verbose:
        print(f"  net.xml           : {len(lengths)} edge lengths")
    return lengths
# ============================================================================
# Summary
# ============================================================================

def _print_summary(static: StaticData):
    by_type: Dict[str, int] = defaultdict(int)
    for info in static["routes"].values():
        by_type[info["route_type"]] += 1

    print("\n  Route breakdown:")
    for rtype, count in sorted(by_type.items()):
        print(f"    {rtype:25s}: {count}")

    print(f"\n  Vehicle types     : {list(static['vehicle_types'].keys())}")
    print("=" * 60)