"""
RouteTimes Generator
===================
Pre-computes a per-edge entry-time vector for every (route_id, vtype_id)
combination, using only static file data — no TraCI required.

The vector encodes **when a train enters each edge**, measured in seconds
from its own departure (t=0 at the first edge).

Vector semantics
----------------
  v[i] = time (s) at which the train enters edge i of its route.

  v[0]  = 0
  v[i]  = v[i-1] + traversal_time(edge[i-1]) + stop_time(edge[i-1])

  stop_time(e) only on platform edges; otherwise 0.

Storage
-------
  timetable.vectors : Dict[Tuple[str, str], np.ndarray]
      key   = (route_id, vtype_id)
      value = int32 array of length timetable.max_edges

  timetable.as_matrix(route_id) -> np.ndarray  shape (n_vtypes, max_edges)
      rows = vehicle types (stable insertion order)
      cols = edge positions (padded positions contain PAD_VALUE)

  timetable.total_time(route_id, vtype_id) -> int
      entry time of last real edge + traversal time of that edge
      (terminal stop time is NOT included — train is done on arrival)

  timetable.real_slice(route_id, vtype_id) -> np.ndarray
      non-padded portion of a vector

Typical usage
-------------
    from timetable_generator import build_timetable

    timetable = build_timetable(
        edge_file      = "edges.edg.xml",
        vehicles_file = "vehicles.rou.xml",
        static        = static,      # from schedule_loader.load_static_data()
        verbose       = True,
    )

    vec = timetable.vectors[("line_Eksjo_Nassjo_t0", "regional_train")]
    mat = timetable.as_matrix("line_Eksjo_Nassjo_t0")   # (n_vtypes, max_edges)
    dur = timetable.total_time("line_Eksjo_Nassjo_t0", "regional_train")
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PAD_VALUE:       int   = -1    # fill value for unused positions in padded vectors
DEFAULT_ACCEL:   float = 1.0   # m/s²  — fallback when vType accel is absent
DEFAULT_DECEL:   float = 1.0   # m/s²  — fallback when vType decel is absent


# ---------------------------------------------------------------------------
# Edge file parsing
# ---------------------------------------------------------------------------

def _parse_net_edges(edges_file: str) -> Dict[str, Dict[str, float]]:
    """
    Parse a simplified edges XML file.

    Expected format:
        <edges>
            <edge id="..." speed="..." length="..." />
        </edges>

    Returns
    -------
    Dict[str, Dict[str, float]]
        {
            edge_id: {
                "speed": float,
                "length": float
            }
        }
    """
    tree = ET.parse(edges_file)
    root = tree.getroot()

    net_edges: Dict[str, Dict[str, float]] = {}

    for edge in root.findall("edge"):
        edge_id = edge.get("id")
        if edge_id is None:
            continue

        speed = float(edge.get("speed", 0))
        length = float(edge.get("length", 0))

        net_edges[edge_id] = {
            "speed": speed,
            "length": length,
        }

    return net_edges

# ---------------------------------------------------------------------------
# Vehicle type parsing
# ---------------------------------------------------------------------------

def _parse_vtypes(vehicles_file: str) -> Dict[str, Dict]:
    """
    Parse <vType> elements and return the kinematic fields needed for the
    velocity profile model.

    Returns
    -------
    Dict[vtype_id, {"max_speed": float, "accel": float, "decel": float}]
    """
    tree   = ET.parse(vehicles_file)
    vtypes: Dict[str, Dict] = {}

    for elem in tree.getroot().findall("vType"):
        vid = elem.get("id", "")

        def _f(attr: str, fallback: float) -> float:
            try:
                return float(elem.get(attr, fallback))
            except (ValueError, TypeError):
                return fallback

        vtypes[vid] = {
            "max_speed": _f("maxSpeed", 1e9),   # large fallback → edge limit wins
            "accel":     _f("accel",    DEFAULT_ACCEL),
            "decel":     _f("decel",    DEFAULT_DECEL),
        }

    return vtypes


# ---------------------------------------------------------------------------
# Edge classification
# ---------------------------------------------------------------------------

def _is_platform_edge(edge_id: str) -> bool:
    """True for edges whose id ends with  _platform_<digits>."""
    return bool(re.match(r"^.+_platform_\d+$", edge_id))


# ---------------------------------------------------------------------------
# Two-pass speed profile
# ---------------------------------------------------------------------------
 
def _compute_entry_speeds(
    edges:     List[str],
    net_edges: Dict[str, Dict],
    vtype:     Dict,
) -> List[float]:
    """
    Compute the actual entry speed for each edge in the route using a
    forward-backward two-pass algorithm that approximates SUMO's default speed
    mode: the train pre-emptively decelerates for lower-speed edges ahead
    and accelerates from rest after every platform stop.
 
    Returns
    -------
    List[float] of length len(edges).
        v_entry[i] = speed (m/s) at which the train enters edge i.
        Always 0.0 for the first edge and for any edge following a platform.
    """
    n = len(edges)
    if n == 0:
        return []
 
    a = vtype["accel"]
    d = vtype["decel"]
 
    # Effective cruise speed per edge: min(edge_limit, vtype_max_speed)
    v_eff: List[float] = []
    for eid in edges:
        info = net_edges.get(eid)
        if info is None or info["speed"] <= 0:
            v_eff.append(0.0)
        else:
            v_eff.append(min(info["speed"], vtype["max_speed"]))
 
    def edge_length(i: int) -> float:
        info = net_edges.get(edges[i])
        return info["length"] if info else 0.0
 
    # ------------------------------------------------------------------
    # Forward pass — maximum achievable exit speed per edge
    # v_fwd[i] = speed the train exits edge i if it accelerates freely
    # Platform edges force exit to 0 (train stops).
    # ------------------------------------------------------------------
    v_fwd: List[float] = [0.0] * n
    v_in = 0.0   # cold start
 
    for i in range(n):
        L   = edge_length(i)
        ve  = v_eff[i]
 
        if _is_platform_edge(edges[i]):
            # Train always stops at platforms — exit speed is 0
            v_fwd[i] = 0.0
            v_in     = 0.0
            continue
 
        # Distance needed to accelerate from v_in to v_eff
        accel_dist = max(0.0, (ve ** 2 - v_in ** 2) / (2.0 * a))
 
        if accel_dist <= L:
            # Reaches cruise speed — exits at v_eff
            v_fwd[i] = ve
        else:
            # Still accelerating at edge end
            v_fwd[i] = math.sqrt(max(0.0, v_in ** 2 + 2.0 * a * L))
 
        v_in = v_fwd[i]
 
    # ------------------------------------------------------------------
    # Backward pass — maximum permissible entry speed per edge
    # v_bwd[i] = fastest the train may enter edge i and still be able to
    #            match the required speed at the start of edge i+1.
    # Required speed at start of edge i+1:
    #   - 0 if edge i+1 is a platform (or i is the last edge)
    #   - min(v_eff[i+1], v_bwd[i+1]) otherwise
    # ------------------------------------------------------------------
    v_bwd: List[float] = [0.0] * n
 
    # Seed: last edge must exit at 0 (terminal stop)
    v_target = 0.0
 
    for i in range(n - 1, -1, -1):
        L  = edge_length(i)
        ve = v_eff[i]
 
        if _is_platform_edge(edges[i]):
            # Platform — train enters and exits at 0
            v_bwd[i] = 0.0
            v_target = 0.0
            continue
 
        # Maximum entry speed such that the train can decelerate to
        # v_target by the end of this edge:
        #   v_entry² = v_target² + 2·d·L
        v_bwd[i] = min(ve, math.sqrt(max(0.0, v_target ** 2 + 2.0 * d * L)))
 
        # Propagate: the target for edge i-1 is the entry speed of edge i
        v_target = v_bwd[i]
 
    # ------------------------------------------------------------------
    # Combine: actual entry speed is the minimum of both constraints
    # ------------------------------------------------------------------
    # v_entry[0] is always 0 (cold start); for subsequent edges it is
    # the exit speed of the previous edge, bounded by both passes.
    v_entry: List[float] = [0.0] * n
    for i in range(n):
        if i == 0 or _is_platform_edge(edges[i - 1]):
            v_entry[i] = 0.0          # forced rest after platform or at start
        else:
            v_entry[i] = min(v_fwd[i - 1], v_bwd[i])
 
    return v_entry
 
 
# ---------------------------------------------------------------------------
# Single-edge traversal time given entry and exit speeds
# ---------------------------------------------------------------------------
 
def _edge_traversal_seconds(
    L:       float,
    v_eff:   float,
    v_entry: float,
    v_exit:  float,
    a:       float,
    d:       float,
) -> int:
    """
    Compute ceiling traversal time (s) for one edge given:
      L       : edge length (m)
      v_eff   : cruise speed cap for this edge (m/s)
      v_entry : speed at edge entry (m/s)
      v_exit  : speed at edge exit  (m/s)
      a       : acceleration (m/s²)
      d       : deceleration (m/s²)
 
    Profile
    -------
    Trapezoidal when the train can reach v_eff between the ramps:
        t = (v_eff - v_entry)/a  +  cruise_dist/v_eff  +  (v_eff - v_exit)/d
 
    Triangular when the edge is too short — peaks at v_peak:
        v_peak = sqrt((2·a·d·L + d·v_entry² + a·v_exit²) / (a + d))
        t = (v_peak - v_entry)/a  +  (v_peak - v_exit)/d
    """
    if v_eff <= 0.0 or L <= 0.0:
        return 1
 
    # Distance consumed by the two ramps
    accel_dist = max(0.0, (v_eff ** 2 - v_entry ** 2) / (2.0 * a))
    decel_dist = max(0.0, (v_eff ** 2 - v_exit  ** 2) / (2.0 * d))
 
    if accel_dist + decel_dist <= L:
        # Trapezoidal: reaches cruise speed
        cruise_dist = L - accel_dist - decel_dist
        t = (
            (v_eff - v_entry) / a
            + cruise_dist / v_eff
            + (v_eff - v_exit)  / d
        )
    else:
        # Triangular: never reaches v_eff
        # Derive peak speed from energy balance over L:
        #   (v_p² - v_e²)/(2a)  +  (v_p² - v_x²)/(2d)  =  L
        #   v_p² · (1/2a + 1/2d)  =  L + v_e²/(2a) + v_x²/(2d)
        #   v_p² · (a+d)/(2ad)   =  L + v_e²/(2a) + v_x²/(2d)
        v_peak_sq = (2.0 * a * d * L + d * v_entry ** 2 + a * v_exit ** 2) / (a + d)
        v_peak    = math.sqrt(max(0.0, v_peak_sq))
        t = (v_peak - v_entry) / a + (v_peak - v_exit) / d
 
    return max(1, math.ceil(t)) # ceil introduces som slack in the system
 
 
# ---------------------------------------------------------------------------
# Entry-time vector builder
# ---------------------------------------------------------------------------
 
def _build_entry_vector(
    edges:     List[str],
    net_edges: Dict[str, Dict],
    vtype:     Dict,
    max_edges: int,
    stop_time_per_station: int,
) -> Tuple[np.ndarray, int]:
    """
    Build the padded entry-time vector for one (route, vtype) pair.
 
    Uses the two-pass speed profile to determine v_entry and v_exit for
    every edge, then computes traversal times via _edge_traversal_seconds.
 
    Returns
    -------
    (vec, last_traversal)
        vec            : int32 ndarray of length max_edges, padded with PAD_VALUE
        last_traversal : traversal time of edges[-1] (for total_time())
    """
    vec = np.full(max_edges, PAD_VALUE, dtype=np.int32)
    if not edges:
        return vec, 0
 
    a = vtype["accel"]
    d = vtype["decel"]
    n = len(edges)
 
    # Resolve entry speeds for every edge via two-pass algorithm
    v_entry = _compute_entry_speeds(edges, net_edges, vtype)
 
    # Exit speed of edge i = entry speed of edge i+1
    # Last edge always exits at 0 (terminal stop)
    v_exit = v_entry[1:] + [0.0]
 
    t = 0
    for i, edge_id in enumerate(edges):
        vec[i] = t
 
        info  = net_edges.get(edge_id)
        L     = info["length"] if info else 0.0
        v_eff = min(info["speed"], vtype["max_speed"]) if info else 0.0
 
        trav = _edge_traversal_seconds(L, v_eff, v_entry[i], v_exit[i], a, d)
        stop = stop_time_per_station if _is_platform_edge(edge_id) else 0
        t   += trav + stop
 
    # Last traversal time (recompute cleanly for total_time())
    info_last  = net_edges.get(edges[-1])
    L_last     = info_last["length"] if info_last else 0.0
    v_eff_last = min(info_last["speed"], vtype["max_speed"]) if info_last else 0.0
    last_trav  = _edge_traversal_seconds(L_last, v_eff_last, v_entry[-1], 0.0, a, d)
 
    return vec, last_trav
 
 
# ---------------------------------------------------------------------------
# RouteTimes container
# ---------------------------------------------------------------------------
 
@dataclass
class RouteTimes:
    """
    Container for pre-computed per-edge entry-time vectors.
 
    Attributes
    ----------
    vectors : Dict[(route_id, vtype_id), np.ndarray]
        int32 arrays of length max_edges, right-padded with PAD_VALUE (-1).
        v[i] = seconds after departure at which the train enters edge i.
 
    max_edges : int
        Uniform length of every vector (global max route edge count).
 
    vtype_ids : List[str]
        Stable-ordered list of vehicle type IDs.
 
    route_ids : List[str]
        Stable-ordered list of route IDs.
 
    _route_edge_counts : Dict[str, int]
        Number of real (non-padded) edges per route.
 
    _last_traversal : Dict[(route_id, vtype_id), int]
        Traversal time of the final real edge, used by total_time().
    """
 
    vectors:            Dict[Tuple[str, str], np.ndarray] = field(default_factory=dict)
    max_edges:          int                               = 0
    vtype_ids:          List[str]                        = field(default_factory=list)
    route_ids:          List[str]                        = field(default_factory=list)
    _route_edge_counts: Dict[str, int]                   = field(default_factory=dict)
    _last_traversal:    Dict[Tuple[str, str], int]       = field(default_factory=dict)
 
    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
 
    def as_matrix(self, route_id: str) -> np.ndarray:
        """
        Stack all vtype vectors for one route into a 2-D matrix.
 
        Shape : (n_vtypes, max_edges)
        Rows  : vehicle types in self.vtype_ids order.
        Cols  : edge positions; padded positions contain PAD_VALUE.
        """
        rows = [self.vectors[(route_id, vt)] for vt in self.vtype_ids]
        return np.stack(rows, axis=0)
 
    def total_time(self, route_id: str, vtype_id: str) -> int:
        """
        Full journey duration in seconds:
            entry time of last real edge  +  traversal time of that edge.
 
        Terminal stop time is NOT included — the train is done on arrival.
        """
        vec  = self.vectors[(route_id, vtype_id)]
        n    = self._route_edge_counts[route_id]
        last = int(vec[n - 1])
        trav = self._last_traversal[(route_id, vtype_id)]
        return last + trav
 
    def real_slice(self, route_id: str, vtype_id: str) -> np.ndarray:
        """Return only the non-padded (real) portion of a vector."""
        n = self._route_edge_counts[route_id]
        return self.vectors[(route_id, vtype_id)][:n]
 
    def summary(self) -> str:
        lines = [
            "RouteTimes summary",
            f"  Routes    : {len(self.route_ids)}",
            f"  Vtypes    : {len(self.vtype_ids)}  {self.vtype_ids}",
            f"  Max edges : {self.max_edges}",
            f"  Vectors   : {len(self.vectors)}",
        ]
        return "\n".join(lines)
    
    def print_route(self, route_id: str, vtype_id: str, static: Dict):
        """
        Print the route times for one (route_id, vtype_id) pair.
        """
        edges = static["routes"][route_id]["edges"]
        vec   = self.real_slice(route_id, vtype_id)

        print(f"\n  Route  : {route_id}")
        print(f"  Vtype  : {vtype_id}")
        print(f"  {'#':<5} {'edge':<40} {'entry (s)':>10} {'entry (mm:ss)':>14}")
        print(f"  {'-'*5} {'-'*40} {'-'*10} {'-'*14}")

        for i, (edge_id, t) in enumerate(zip(edges, vec)):
            t      = int(t)
            mm, ss = divmod(t, 60)
            marker = "  [STOP]" if _is_platform_edge(edge_id) else ""
            print(f"  {i:<5} {edge_id:<40} {t:>10} {f'{mm:02d}:{ss:02d}':>14}{marker}")

        print(f"\n  Total journey : {self.total_time(route_id, vtype_id)} s")


    def print_matrix(self, static: Dict):
        """
        Print entry times for all (route_id, vtype_id) combinations as a
        matrix where rows are routes and columns are edge positions.
        One sub-table is printed per vtype.

        Padded positions are shown as ' --- '.
        Platform edges are marked with an asterisk in the header.
        """
        # Build a header that marks platform edges with *
        # Use the longest route to build the full column header
        longest_route_id = max(
            self.route_ids, key=lambda r: self._route_edge_counts[r]
        )
        longest_edges = static["routes"][longest_route_id]["edges"]

        col_markers = [
            f"e{i}{'*' if _is_platform_edge(e) else ' '}"
            for i, e in enumerate(longest_edges)
        ]

        route_col_w = max(len(r) for r in self.route_ids)

        for vtype_id in self.vtype_ids:
            print(f"\n{'='*60}")
            print(f"  Vtype: {vtype_id}   (* = platform edge)")
            print(f"{'='*60}")

            # Header
            header = f"  {'route':<{route_col_w}}  " + "  ".join(f"{c:>6}" for c in col_markers)
            print(header)
            print(f"  {'-'*route_col_w}  " + "  ".join(["-"*6] * self.max_edges))

            for route_id in self.route_ids:
                vec = self.vectors[(route_id, vtype_id)]
                n   = self._route_edge_counts[route_id]
                cells = []
                for i in range(self.max_edges):
                    if i < n:
                        mm, ss = divmod(int(vec[i]), 60)
                        cells.append(f"{mm:02d}:{ss:02d}")
                    else:
                        cells.append("  --- ")
                row = f"  {route_id:<{route_col_w}}  " + "  ".join(f"{c:>6}" for c in cells)
                print(row)

            print()
 
 
# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------
 
def build_route_times(
    edge_file:      str,
    vehicles_file: str,
    static:        Dict,
    stop_time_per_station: int,
    verbose:       bool = True,
) -> RouteTimes:
    """
    Build and return a fully populated RouteTimes.
 
    Parameters
    ----------
    edge_file      : path to edges.edg.xml
    vehicles_file : path to vehicles.rou.xml
    static        : StaticData dict from schedule_loader.load_static_data()
    verbose       : print progress to stdout
 
    Returns
    -------
    RouteTimes
    """
    if verbose:
        print("=" * 60)
        print("TIMETABLE GENERATOR — building entry-time vectors")
        print("=" * 60)
 
    # --- Parse edge and vehicle types --------------------------------------
    if verbose:
        print(f"\n  Parsing edge file  : {edge_file}")
    net_edges = _parse_net_edges(edge_file)
    if verbose:
        print(f"    {len(net_edges)} edges loaded")
 
    if verbose:
        print(f"  Parsing vtypes    : {vehicles_file}")
    vtypes = _parse_vtypes(vehicles_file)
    if verbose:
        print(f"    {len(vtypes)} vehicle types: {list(vtypes.keys())}")
 
    # --- Sizes ------------------------------------------------------------
    routes    = static["routes"]
    route_ids = list(routes.keys())
    vtype_ids = list(vtypes.keys())
 
    edge_counts: Dict[str, int] = {
        rid: len(info["edges"]) for rid, info in routes.items()
    }
    max_edges = max(edge_counts.values()) if edge_counts else 0
 
    if verbose:
        print(f"\n  Routes            : {len(route_ids)}")
        print(f"  Max edges/route   : {max_edges}  (pad length)")
 
    # --- Build vectors ----------------------------------------------------
    tt = RouteTimes(
        max_edges          = max_edges,
        vtype_ids          = vtype_ids,
        route_ids          = route_ids,
        _route_edge_counts = edge_counts,
    )
 
    for route_id, info in routes.items():
        edges = info["edges"]
 
        for vtype_id, vtype in vtypes.items():
            vec, last_trav = _build_entry_vector(edges, net_edges, vtype, max_edges, stop_time_per_station)
            tt.vectors[(route_id, vtype_id)]         = vec
            tt._last_traversal[(route_id, vtype_id)] = last_trav
 
    if verbose:
        print(
            f"  Vectors built     : {len(tt.vectors)}"
            f"  ({len(route_ids)} routes × {len(vtype_ids)} vtypes)"
        )
        print("\n" + tt.summary())
        print("=" * 60)
 
    return tt