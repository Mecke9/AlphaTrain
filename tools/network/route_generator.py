"""
Route Generator — Step 1: Line Routes + Through Routes + Round Trips
=====================================================================
Generates SUMO routes for:

  Line routes (one per dead-end station, both directions):
    {line_name}_t0   dead-end -> central   (platform 0 at branches,
    {line_name}_t1   central  -> dead-end   dedicated platform at central)

  Through routes (all pairs of dead-end stations, both directions):
    through_{A}_to_{B}   dead-end A -> central -> dead-end B
    through_{B}_to_{A}   dead-end B -> central -> dead-end A

  Round trips — line (dead-end <-> central, returning to origin):
    roundtrip_{A}   dead-end A -> central -> dead-end A
      Splices: line t0 (dead-end -> central) + line t1 (central -> dead-end)

  Round trips — central (central <-> dead-end, returning to central):
    roundtrip_central_to_{A}   central -> dead-end A -> central
      Splices: line t1 (central -> dead-end) + line t0 (dead-end -> central)

  Round trips — through (dead-end A -> B -> A, returning to origin):
    roundtrip_{A}_via_{B}   dead-end A -> central -> B -> central -> A
      Splices: through_A_to_B + through_B_to_A with turnaround at B

  Central platform assignment (per line, same platform both directions):
    - Defined in network_config.json under "central_platforms":
        {"line_Eksjo": 0, "line_Flisby": 1, ...}
    - If not defined, auto-assigned by sorted line index (0, 1, 2, ...)

Convention (network_config.json):
  Every connection: from=<branch_station>, to=<central_station>
    t0 block edges: edge_{from}_{to}_{i}
    t1 block edges: edge_{to}_{from}_{i}   (station order reversed)

Station traversal sequence:
  {S}_p{n}_in_edge -> {S}_platform_{n} -> {S}_p{n}_out_edge

Usage:
    python route_generator.py <network_config.json> <edges.edg.xml> [output.rou.xml]
"""

import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from itertools import permutations
from typing import Dict, List, Optional, Tuple


# ============================================================================
# Utilities — must match normalize_station_name() in block_network_builder.py
# ============================================================================

def normalize(name: str) -> str:
    replacements = {'å':'a','Å':'A','ä':'a','Ä':'A','ö':'o','Ö':'O'}
    for old, new in replacements.items():
        name = name.replace(old, new)
    name = name.replace(' ', '_')
    return ''.join(c for c in name if c.isalnum() or c == '_')


# ============================================================================
# Connection graph
# ============================================================================

class ConnectionGraph:
    """
    Reads network_config.json.
    Every connection expected as: from=<branch>, to=<central>.
    """

    def __init__(self, config_path: str):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)

        self.connections: List[Tuple[str, str]] = []
        self.neighbours:  Dict[str, set]        = defaultdict(set)
        # Optional central platform overrides from config
        self.central_platforms: Dict[str, int]  = {
            k: v for k, v in
            self.config.get('central_platforms', {}).items()
        }
        self._load()

    def _load(self):
        for conn in self.config.get('connections', []):
            a = normalize(conn['from'])
            b = normalize(conn['to'])
            self.connections.append((a, b))
            self.neighbours[a].add(b)
            self.neighbours[b].add(a)

    @property
    def stations(self) -> List[str]:
        return list(self.neighbours.keys())

    def central_station(self) -> str:
        return max(self.neighbours, key=lambda s: len(self.neighbours[s]))

    def dead_end_stations(self) -> List[str]:
        return sorted(s for s, nb in self.neighbours.items() if len(nb) == 1)

    def path_to_central(self, start: str, central: str) -> Optional[List[str]]:
        from collections import deque
        visited = {start}
        queue   = deque([[start]])
        while queue:
            path = queue.popleft()
            if path[-1] == central:
                return path
            for nb in self.neighbours[path[-1]]:
                if nb not in visited:
                    visited.add(nb)
                    queue.append(path + [nb])
        return None


# ============================================================================
# Edge index
# ============================================================================

class EdgeIndex:
    """
    Indexes block and platform edges from edges.edg.xml.

    Block edges:
      Forward (t0): edge_{from}_{to}[_t{n}]_{i}
      Reverse (t1): edge_{to}_{from}[_t{n}]_{i}   (station order reversed, no _rev)

    Platform edges per station S, platform p:
      S_p{p}_in_edge  ->  S_platform_{p}  ->  S_p{p}_out_edge
    """

    def __init__(self, edges_file: str, known_stations: set):
        self._blocks:    Dict[Tuple, List[str]] = defaultdict(list)
        self._platforms: Dict[str, List[int]]   = defaultdict(list)
        self._load(edges_file, known_stations)

    def _load(self, edges_file: str, known_stations: set):
        tree = ET.parse(edges_file)

        # Longest-first so Nassjo_central matches before Nassjo
        sorted_stations = sorted(known_stations, key=len, reverse=True)
        st = '|'.join(re.escape(s) for s in sorted_stations)
        block_pattern    = re.compile(
            rf'^edge_({st})_({st})(?:_t(\d+))?_(\d+)$'
        )
        platform_pattern = re.compile(r'^([A-Za-z0-9_]+)_platform_(\d+)$')

        raw: Dict[Tuple, List[Tuple[int, str]]] = defaultdict(list)

        for edge in tree.getroot().findall('edge'):
            eid = edge.get('id', '')

            m = block_pattern.match(eid)
            if m:
                from_s = m.group(1)
                to_s   = m.group(2)
                track  = int(m.group(3)) if m.group(3) else 0
                idx    = int(m.group(4))
                raw[(from_s, to_s, track)].append((idx, eid))
                continue

            m = platform_pattern.match(eid)
            if m:
                station = m.group(1)
                p_idx   = int(m.group(2))
                if p_idx not in self._platforms[station]:
                    self._platforms[station].append(p_idx)

        for key, blocks in raw.items():
            blocks.sort()
            self._blocks[key] = [eid for _, eid in blocks]

        for s in self._platforms:
            self._platforms[s].sort()

    def t0_edges(self, from_s: str, to_s: str, track: int = 0) -> List[str]:
        result = self._blocks.get((from_s, to_s, track), [])
        if not result:
            tracks = {tr: e for (fs, ts, tr), e in self._blocks.items()
                    if fs == from_s and ts == to_s}
            if tracks:
                result = tracks[min(tracks)]
        if not result:
            print(f"  ⚠  No t0 block edges: {from_s} -> {to_s}")
        return result

    def t1_edges(self, from_s: str, to_s: str, track: int = 1) -> List[str]:
        result = self._blocks.get((to_s, from_s, track), [])
        if not result:
            # fall back to track 0 if there's genuinely only a single physical track here
            result = self._blocks.get((to_s, from_s, 0), [])
        if not result:
            print(f"  ⚠  No t1 block edges: {to_s} -> {from_s}")
        return result

    def platform_edges(self, station: str, platform: int) -> List[str]:
        """Three edges for traversing platform p at station S."""
        available = self._platforms.get(station, [0])
        p = platform if platform in available else available[0]
        return [
            f"{station}_p{p}_in_edge",
            f"{station}_platform_{p}",
            f"{station}_p{p}_out_edge",
        ]

    def platform_count(self, station: str) -> int:
        return len(self._platforms.get(station, [0]))


# ============================================================================
# Route assembly helpers
# ============================================================================

def _build_segments(station_path: List[str],
                    graph: ConnectionGraph,
                    edge_index: EdgeIndex
                    ) -> List[Tuple[str, str, List[str], List[str]]]:
    """
    Resolve per-segment block edges for a station path.
    Returns list of (cfg_from, cfg_to, t0_blocks, t1_blocks).
    """
    config_pairs = set(graph.connections)
    segments = []
    for i in range(len(station_path) - 1):
        a, b = station_path[i], station_path[i + 1]
        if (a, b) in config_pairs:
            cfg_from, cfg_to = a, b
        elif (b, a) in config_pairs:
            cfg_from, cfg_to = b, a
        else:
            print(f"  ⚠  Segment {a} <-> {b} not in config, skipping")
            continue
        segments.append((
            cfg_from, cfg_to,
            edge_index.t0_edges(cfg_from, cfg_to),
            edge_index.t1_edges(cfg_from, cfg_to),
        ))
    return segments


def assemble_line(station_path: List[str],
                  graph: ConnectionGraph,
                  edge_index: EdgeIndex,
                  central_platform: int,
                  branch_platform_t0: int = 0,
                  branch_platform_t1: int = 1,
                  ) -> Tuple[List[str], List[str]]:
    """
    Full t0 and t1 edge sequences for a single line.

    t0 (dead-end -> central):
      platform(dead_end, branch_platform_t0)
      -> blocks -> platform(intermediate, branch_platform_t0)
      -> blocks -> platform(central, central_platform)

    t1 (central -> dead-end):
      platform(central, central_platform)
      -> blocks -> platform(intermediate, branch_platform_t1)
      -> blocks -> platform(dead_end, branch_platform_t1)
    """
    segments = _build_segments(station_path, graph, edge_index)
    central  = station_path[-1]

    # t0: dead-end -> central
    t0_all = []
    for cfg_from, cfg_to, t0_blocks, _ in segments:
        p = central_platform if cfg_from == central else branch_platform_t0
        t0_all.extend(edge_index.platform_edges(cfg_from, p))
        t0_all.extend(t0_blocks)
    if segments:
        t0_all.extend(edge_index.platform_edges(central, central_platform))
        t0_all.append(f"{central}_depot_siding")

    # t1: central -> dead-end
    t1_all = []
    for cfg_from, cfg_to, _, t1_blocks in reversed(segments):
        p = central_platform if cfg_to == central else branch_platform_t1
        t1_all.extend(edge_index.platform_edges(cfg_to, p))
        t1_all.extend(t1_blocks)
    if segments:
        dead_end = station_path[0]
        t1_all.extend(edge_index.platform_edges(dead_end, branch_platform_t1))
        t1_all.append(f"{dead_end}_depot_siding")

    return t0_all, t1_all


def assemble_through_route(line_a: dict,
                           line_b: dict,
                           edge_index: EdgeIndex,
                           graph: ConnectionGraph,
                           ) -> List[str]:
    """
    Through route from dead-end of line_a to dead-end of line_b via central.

    Built by splicing:
      line_a t0  up to (but not including) the central platform edges
      central platform edges (using line_a's central platform assignment)
      line_b t1  from after the central platform edges to dead_end_B

    The central platform is always taken from line_a (the originating line),
    so that platform assignment follows the starting station's line convention.
    This avoids a platform mismatch when combining paths.
    """
    central_platform = line_a['central_platform']
    central = line_a['stations'][-1]

    # Central platform sequence: in_edge, platform, out_edge (3 edges)
    central_platform_edges = edge_index.platform_edges(central, central_platform)

    # line_a t0 ends with: [...blocks..., central_in, central_plat, central_out, depot_siding]
    # Strip the trailing central platform (3 edges) + depot_siding (1 edge) = 4 edges,
    # BUT only if t0 actually ends with depot_siding.  Guard against short/missing edges.
    t0 = line_a['t0_edges']
    if t0 and t0[-1].endswith('_depot_siding'):
        t0_before_central = t0[:-4]   # drop: in_edge, platform, out_edge, depot_siding
    else:
        t0_before_central = t0[:-3]   # drop: in_edge, platform, out_edge

    # line_b t1 starts with: [central_in, central_plat, central_out, ...blocks..., dead_end_..., depot_siding]
    # Rebuild line_b's t1 with line_a's central platform so that the platform
    # assignment of the central station always follows the originating line.
    t1_b = line_b['t1_edges']
    # Find where line_b's central platform section ends (skip its leading 3 platform edges)
    t1_after_central = t1_b[3:]   # strip: central_in, central_plat, central_out

    return t0_before_central + central_platform_edges + t1_after_central

def assemble_line_roundtrip(line: dict) -> List[str]:
    """
    Round trip for a single line: dead-end -> central -> dead-end.

    Built by splicing:
      line t0  (dead-end -> central)
      line t1  (central -> dead-end)

    The depot_siding at the end of t0 is the turnaround at central and is
    dropped so that t1 can begin immediately with the central platform edges.
    t1's trailing depot_siding is kept as the final resting point at the
    dead-end origin.
    """
    t0 = line['t0_edges']
    t1 = line['t1_edges']

    # t0 ends: [..., central_in, central_plat, central_out, depot_siding]
    # Drop depot_siding — t1 begins with the same central platform edges.
    if t0 and t0[-1].endswith('_depot_siding'):
        t0_without_central = t0[:-4]
    else:
        t0_without_central = t0[:-3]

    return t0_without_central + t1


def assemble_central_roundtrip(line: dict) -> List[str]:
    """
    Round trip originating at central: central -> dead-end -> central.

    Built by splicing:
      line t1  (central -> dead-end)
      line t0  (dead-end -> central)

    The depot_siding at the end of t1 is the turnaround at the dead-end and is
    dropped so that t0 can begin immediately with the dead-end platform edges.
    t0's trailing depot_siding is kept as the final resting point at central.
    """
    t0 = line['t0_edges']
    t1 = line['t1_edges']

    # t1 ends: [..., dead_end_in, dead_end_plat, dead_end_out, depot_siding]
    # Drop depot_siding — t0 begins with the same dead-end platform edges.
    if t1 and t1[-1].endswith('_depot_siding'):
        t1_without_turnaround = t1[:-4]
    else:
        t1_without_turnaround = t1[:-3]

    return t1_without_turnaround + t0


def assemble_through_roundtrip(line_a: dict,
                                line_b: dict,
                                edge_index: EdgeIndex,
                                graph: ConnectionGraph,
                                ) -> List[str]:
    """
    Round trip via a second dead-end: dead-end A -> central -> B -> central -> A.

    Built by splicing:
      through_A_to_B  (dead-end A -> central -> dead-end B)
      through_B_to_A  (dead-end B -> central -> dead-end A)

    The turnaround at B is the depot_siding at the end of through_A_to_B.
    This is dropped so that through_B_to_A can begin with B's platform edges.
    through_B_to_A's trailing depot_siding at A is kept as the final rest point.

    Platform convention: each leg follows its own originating line (A for the
    outbound leg, B for the return leg), consistent with assemble_through_route.
    """
    leg_out = assemble_through_route(line_a, line_b, edge_index, graph)
    leg_ret = assemble_through_route(line_b, line_a, edge_index, graph)

    # leg_out ends: [..., B_in, B_plat, B_out, B_depot_siding]
    # Drop depot_siding at B — leg_ret begins with B's platform edges.
    if leg_out and leg_out[-1].endswith('_depot_siding'):
        leg_out_without_turnaround = leg_out[:-4]
    else:
        leg_out_without_turnaround = leg_out[:-3]

    return leg_out_without_turnaround + leg_ret



def write_routes(lines: List[dict],
                 through_routes: List[dict],
                 line_roundtrips: List[dict],
                 central_roundtrips: List[dict],
                 through_roundtrips: List[dict],
                 output_path: str):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes>\n\n')

        # --- Line routes ---
        f.write('    <!-- ===== Line Routes ===== -->\n\n')
        for line in lines:
            name = line['name']
            path = line['stations']
            cp   = line['central_platform']
            f.write(f'    <!-- {name}: {path[0]} <-> {path[-1]}'
                    f'  (central platform {cp}) -->\n')
            if line['t0_edges']:
                f.write(f'    <route id="{name}_t0" '
                        f'edges="{" ".join(line["t0_edges"])}"/>\n')
            else:
                f.write(f'    <!-- WARNING: no t0 edges for {name} -->\n')
            if line['t1_edges']:
                f.write(f'    <route id="{name}_t1" '
                        f'edges="{" ".join(line["t1_edges"])}"/>\n')
            else:
                f.write(f'    <!-- WARNING: no t1 edges for {name} -->\n')
            f.write('\n')

        # --- Through routes ---
        if through_routes:
            f.write('    <!-- ===== Through Routes (dead-end to dead-end) ===== -->\n\n')
            for tr in through_routes:
                name  = tr['name']
                edges = tr['edges']
                f.write(f'    <!-- {tr["from"]} -> {tr["to"]} -->\n')
                if edges:
                    f.write(f'    <route id="{name}" '
                            f'edges="{" ".join(edges)}"/>\n')
                else:
                    f.write(f'    <!-- WARNING: no edges for {name} -->\n')
                f.write('\n')

        # --- Line round trips ---
        if line_roundtrips:
            f.write('    <!-- ===== Line Round Trips (dead-end -> central -> dead-end) ===== -->\n\n')
            for rt in line_roundtrips:
                name  = rt['name']
                edges = rt['edges']
                f.write(f'    <!-- {rt["end"]} -> {rt["central"]} -> {rt["end"]} -->\n')
                if edges:
                    f.write(f'    <route id="{name}" '
                            f'edges="{" ".join(edges)}"/>\n')
                else:
                    f.write(f'    <!-- WARNING: no edges for {name} -->\n')
                f.write('\n')

        # --- Central round trips ---
        if central_roundtrips:
            f.write('    <!-- ===== Central Round Trips (central -> dead-end -> central) ===== -->\n\n')
            for rt in central_roundtrips:
                name  = rt['name']
                edges = rt['edges']
                f.write(f'    <!-- {rt["central"]} -> {rt["end"]} -> {rt["central"]} -->\n')
                if edges:
                    f.write(f'    <route id="{name}" '
                            f'edges="{" ".join(edges)}"/>\n')
                else:
                    f.write(f'    <!-- WARNING: no edges for {name} -->\n')
                f.write('\n')

        # --- Through round trips ---
        if through_roundtrips:
            f.write('    <!-- ===== Through Round Trips (A -> central -> B -> central -> A) ===== -->\n\n')
            for rt in through_roundtrips:
                name  = rt['name']
                edges = rt['edges']
                f.write(f'    <!-- {rt["origin"]} -> {rt["via"]} -> {rt["origin"]} -->\n')
                if edges:
                    f.write(f'    <route id="{name}" '
                            f'edges="{" ".join(edges)}"/>\n')
                else:
                    f.write(f'    <!-- WARNING: no edges for {name} -->\n')
                f.write('\n')

        f.write('</routes>\n')


# ============================================================================
# Main
# ============================================================================

def main():
    if len(sys.argv) < 3:
        print("Usage: python route_generator.py <network_config.json> "
              "<edges.edg.xml> [output.rou.xml]")
        sys.exit(1)

    config_path = sys.argv[1]
    edges_path  = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "routes.rou.xml"

    print("=" * 60)
    print("ROUTE GENERATOR — Step 1: Line + Through Routes")
    print("=" * 60)

    graph      = ConnectionGraph(config_path)
    central    = graph.central_station()
    dead_ends  = graph.dead_end_stations()
    edge_index = EdgeIndex(edges_path, known_stations=set(graph.stations))

    print(f"\nCentral station  : {central} "
          f"({len(graph.neighbours[central])} connections)")
    print(f"Dead-end stations: {', '.join(dead_ends)}")

    # --- Assign central platforms ---
    # Use config mapping if present, otherwise auto-assign by line index
    lines = []
    print(f"\nTracing lines...")

    for line_idx, end_station in enumerate(dead_ends):
        path = graph.path_to_central(end_station, central)
        if path is None:
            print(f"  ⚠  No path: {end_station} -> {central}")
            continue

        line_name = f"line_{end_station}"

        # Central platform: config override or auto-assign
        if line_name in graph.central_platforms:
            cp = graph.central_platforms[line_name]
            cp_source = "config"
        else:
            cp = line_idx % edge_index.platform_count(central)
            cp_source = "auto"

        t0_edges, t1_edges = assemble_line(
            path, graph, edge_index,
            central_platform=cp,
            branch_platform_t0=0,
            branch_platform_t1=1,
        )

        print(f"\n  {line_name}")
        print(f"    stations         : {' -> '.join(path)}")
        print(f"    central platform : {cp}  ({cp_source})")
        print(f"    t0 edges         : {len(t0_edges)}")
        print(f"    t1 edges         : {len(t1_edges)}")

        for s in path[:-1]:   # exclude central (checked separately)
            if edge_index.platform_count(s) < 2:
                print(f"    ⚠  {s} has 1 platform — t1 uses platform 0")

        lines.append({
            'name':             line_name,
            'stations':         path,
            'end':              end_station,
            'central_platform': cp,
            't0_edges':         t0_edges,
            't1_edges':         t1_edges,
        })

    # --- Through routes: all ordered pairs of dead-end stations ---
    through_routes = []
    print(f"\nBuilding through routes...")

    line_by_end = {l['end']: l for l in lines}

    for end_a, end_b in permutations(dead_ends, 2):
        if end_a not in line_by_end or end_b not in line_by_end:
            continue
        line_a = line_by_end[end_a]
        line_b = line_by_end[end_b]

        edges = assemble_through_route(line_a, line_b, edge_index, graph)
        route_name = f"through_{end_a}_to_{end_b}"

        through_routes.append({
            'name':  route_name,
            'from':  end_a,
            'to':    end_b,
            'edges': edges,
        })

    print(f"  {len(through_routes)} through routes assembled "
          f"({len(dead_ends)} x {len(dead_ends)-1} pairs)")

    # --- Line round trips: dead-end -> central -> dead-end ---
    line_roundtrips = []
    print(f"\nBuilding line round trips...")

    for line in lines:
        edges = assemble_line_roundtrip(line)
        route_name = f"roundtrip_{line['end']}"
        line_roundtrips.append({
            'name':    route_name,
            'end':     line['end'],
            'central': central,
            'edges':   edges,
        })
        print(f"  {route_name}: {len(edges)} edges")

    # --- Central round trips: central -> dead-end -> central ---
    central_roundtrips = []
    print(f"\nBuilding central round trips...")

    for line in lines:
        edges = assemble_central_roundtrip(line)
        route_name = f"roundtrip_central_to_{line['end']}"
        central_roundtrips.append({
            'name':    route_name,
            'end':     line['end'],
            'central': central,
            'edges':   edges,
        })
        print(f"  {route_name}: {len(edges)} edges")

    # --- Through round trips: A -> central -> B -> central -> A ---
    through_roundtrips = []
    print(f"\nBuilding through round trips...")

    for end_a, end_b in permutations(dead_ends, 2):
        if end_a not in line_by_end or end_b not in line_by_end:
            continue
        line_a = line_by_end[end_a]
        line_b = line_by_end[end_b]

        edges = assemble_through_roundtrip(line_a, line_b, edge_index, graph)
        route_name = f"roundtrip_{end_a}_via_{end_b}"

        through_roundtrips.append({
            'name':   route_name,
            'origin': end_a,
            'via':    end_b,
            'edges':  edges,
        })

    print(f"  {len(through_roundtrips)} through round trips assembled "
          f"({len(dead_ends)} x {len(dead_ends)-1} pairs)")

    write_routes(lines, through_routes, line_roundtrips, central_roundtrips, through_roundtrips, output_path)
    total_routes = len(lines) * 2 + len(through_routes) + len(line_roundtrips) + len(central_roundtrips) + len(through_roundtrips)
    print(f"\n✅ {total_routes} routes total -> {output_path}")
    print(f"   {len(lines)*2} line routes  +  {len(through_routes)} through routes  "
          f"+  {len(line_roundtrips)} line round trips  +  {len(central_roundtrips)} central round trips  "
          f"+  {len(through_roundtrips)} through round trips")


if __name__ == "__main__":
    main()