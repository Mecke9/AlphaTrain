"""
Railway Network Builder with Block Sections and Signaling
==========================================================

Builds railway networks with:
- Proper station naming from GeoJSON (PlNamn)
- Block sections (800-1200m segments)
- Crossovers between parallel tracks at block boundaries
- Signal-controlled occupancy

Perfect for RL-based train dispatching with realistic signaling.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import unicodedata
import re
from collections import defaultdict


# ============================================================================
# UTILITIES
# ============================================================================

def normalize_station_name(name: str) -> str:
    """
    Convert station name to valid ID:
    - Replace spaces with _
    - å, ä -> a
    - ö -> o
    - Remove other special characters
    """
    # Swedish character replacements
    replacements = {
        'å': 'a', 'Å': 'A',
        'ä': 'a', 'Ä': 'A',
        'ö': 'o', 'Ö': 'O'
    }
    
    result = name
    for old, new in replacements.items():
        result = result.replace(old, new)
    
    # Replace spaces with underscore
    result = result.replace(' ', '_')
    
    # Remove any remaining non-alphanumeric except underscore
    result = ''.join(c for c in result if c.isalnum() or c == '_')
    
    return result


def calculate_block_sections(total_distance: float, 
                            min_length: float = 800.0,
                            max_length: float = 1200.0) -> List[float]:
    """
    Divide distance into block sections of 800-1200m.
    Returns list of block lengths.
    """
    if total_distance <= max_length:
        return [total_distance]
    
    # Target length is midpoint
    target_length = (min_length + max_length) / 2.0
    
    # Calculate number of blocks
    num_blocks = max(2, round(total_distance / target_length))
    
    # Equal division
    block_length = total_distance / num_blocks
    
    # Adjust if too small
    if block_length < min_length:
        num_blocks = max(2, int(total_distance / min_length))
        block_length = total_distance / num_blocks
    
    return [block_length] * num_blocks


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class NetworkConfig:
    """Configuration for railway network"""
    
    # Input files
    stations_file: str
    
    # Output
    output_dir: str = "."
    network_name: str = "Railway_Network"
    
    # Block section parameters
    block_min_length: float = 800.0   # Minimum block section length (m)
    block_max_length: float = 1200.0  # Maximum block section length (m)
    
    # Parallel track parameters
    crossover_at_blocks: bool = True   # Add crossovers at block boundaries

    num_platforms: int = 2
    station_platforms: Dict[str, int] = field(default_factory=dict)
    
    # Default values
    default_speed: float = 80.0  # km/h
    
    # Layout
    use_schematic_layout: bool = True  # False = use geographic coordinates


@dataclass
class Station:
    """Railway station"""
    id: str  # Normalized name
    name: str  # Original PlNamn
    x: float
    y: float


@dataclass
class Connection:
    """Connection between adjacent stations"""
    from_station: str  # Station ID
    to_station: str    # Station ID
    distance: float    # meters
    speed: float       # km/h
    num_tracks: int = 1  # Number of parallel tracks
    bidirectional: bool = True


@dataclass
class BlockSection:
    """A block section between signals"""
    id: str
    from_node: str
    to_node: str
    length: float
    speed: float
    track_number: int = 0  # For parallel tracks



# ============================================================================
# STATION LOADER
# ============================================================================

class StationLoader:
    """Load stations from GeoJSON with proper naming"""
    
    def __init__(self, stations_file: str):
        self.stations_file = stations_file
        self.stations: Dict[str, Station] = {}
    
    def load(self) -> Dict[str, Station]:
        """Load stations from GeoJSON"""
        print(f"Loading stations from {self.stations_file}")
        
        with open(self.stations_file, 'r', encoding='utf-8') as f:
            geojson = json.load(f)
        
        for feature in geojson.get('features', []):
            geom = feature.get('geometry', {})
            props = feature.get('properties', {})
            
            if geom.get('type') != 'Point':
                continue
            
            # Get station name from PlNamn
            pl_name = props.get('PlNamn', props.get('plnamn', props.get('name', None)))
            
            if not pl_name:
                print(f"  ⚠ Skipping station without PlNamn: {props}")
                continue
            
            # Normalize to ID
            station_id = normalize_station_name(pl_name)
            
            coord = geom['coordinates']
            x, y = coord[0], coord[1]
            
            self.stations[station_id] = Station(
                id=station_id,
                name=pl_name,
                x=x,
                y=y
            )
        
        print(f"  ✓ Loaded {len(self.stations)} stations")
        
        # Show some examples
        for i, (station_id, station) in enumerate(list(self.stations.items())[:5]):
            print(f"    {station.name} -> {station_id}")
        
        if len(self.stations) > 5:
            print(f"    ... and {len(self.stations) - 5} more")
        
        return self.stations


# ============================================================================
# NETWORK BUILDER
# ============================================================================

class RailwayNetworkBuilder:
    """Build railway network with block sections and crossovers"""
    
    def __init__(self, config: NetworkConfig):
        self.config = config
        
        # Data structures
        self.stations: Dict[str, Station] = {}
        self.connections: List[Connection] = []
        
        # Generated network elements
        self.nodes: Dict[str, Dict] = {}  # All nodes (stations + block boundaries)
        self.edges: List[Dict] = []  # All edges (block sections)
        self.crossovers: List[Dict] = []  # Crossover connections
        # Keep track of edge connectivity for crossover connections
        self.edge_connections: List[Tuple[str, str]] = []  # (from_edge, to_edge)
        self.edge_lookup: Dict[Tuple[str, str], str] = {}  # (from_node, to_node) -> edge_id
        # Block sections: exported as JSON for TraCI constraint handling
        self.block_sections: Dict[str, Dict] = {}
        self.edge_to_block: Dict[str, str] = {}

        # Counters
        self.node_counter = 0
        self.edge_counter = 0

    def _is_connectable_node(self, node_id: str) -> bool:
        """Exclude platform and station nodes"""
        return (
            "_p" not in node_id and
            not node_id.endswith("_in") and
            not node_id.endswith("_out")
        )

    def _normalize_node_id(self, node_id: str) -> str:
        """
        Remove track index (_t0, _t1, etc.)
        """
        return re.sub(r"_t\d+", "", node_id)

    def _create_station_structures(self):

        #print("Creating station structures (2-node + per-platform edges)...")

        for station_id, station in self.stations.items():

            # --- Direction estimation ---
            ux, uy = None, None

            for conn in self.connections:
                if conn.from_station == station_id:
                    other = self.stations[conn.to_station]
                elif conn.to_station == station_id:
                    other = self.stations[conn.from_station]
                else:
                    continue

                dx = other.x - station.x
                dy = other.y - station.y
                length = math.hypot(dx, dy)

                if length == 0:
                    continue

                ux = dx / length
                uy = dy / length
                break

            if ux is None:
                ux, uy = 1, 0

            # Perpendicular for spacing
            px = -uy
            py = ux

            # --- External nodes ---
            station_in = f"{station_id}_in"
            station_out = f"{station_id}_out"
            self.nodes[station_in] = {
                'id': station_in,
                'x': station.x - ux * 40,
                'y': station.y - uy * 40,
                'type': 'station_in',
                'station': station_id
            }

            self.nodes[station_out] = {
                'id': station_out,
                'x': station.x + ux * 40,
                'y': station.y + uy * 40,
                'type': 'station_out',
                'station': station_id
            }

            # --- Platforms ---
            # Use original name (PlNamn) for lookup
            num_platforms = self.config.station_platforms.get(
                station.name,  # IMPORTANT: use original name
                self.config.num_platforms
            )
            SPACING = 10
            PLATFORM_LENGTH = 200

            for i in range(num_platforms):

                offset = (i - (num_platforms - 1) / 2) * SPACING

                def shift(along, lateral):
                    return (
                        station.x + ux * along + px * lateral,
                        station.y + uy * along + py * lateral
                    )

                # Nodes
                p_in = f"{station_id}_p{i}_in"
                p_out = f"{station_id}_p{i}_out"

                x_in, y_in = shift(-PLATFORM_LENGTH / 2, offset)
                x_out, y_out = shift(PLATFORM_LENGTH / 2, offset)

                self.nodes[p_in] = {
                    'id': p_in,
                    'x': x_in,
                    'y': y_in,
                    'type': 'station'
                }

                self.nodes[p_out] = {
                    'id': p_out,
                    'x': x_out,
                    'y': y_out,
                    'type': 'station'
                }

                # --- Edges ---

                # Entry fan-out
                self.edges.append({
                    'id': f"{station_id}_p{i}_in_edge",
                    'from': station_in,
                    'to': p_in,
                    'length': 20,
                    'speed': 30,
                    'track': i
                })

                # PLATFORM EDGE (busStop goes here)
                self.edges.append({
                    'id': f"{station_id}_platform_{i}",
                    'from': p_in,
                    'to': p_out,
                    'length': PLATFORM_LENGTH,
                    'speed': 30,
                    'track': i,
                    'type': 'platform'
                })

                # Exit fan-in
                self.edges.append({
                    'id': f"{station_id}_p{i}_out_edge",
                    'from': p_out,
                    'to': station_out,
                    'length': 20,
                    'speed': 30,
                    'track': i
                })



    
    def _create_depot_sidings(self, length: float = 200.0):
        """
        Add one depot siding per station, branching from station_out.

        Direction strategy
        ------------------
        The main-line direction at station_out is (ux, uy) — the unit vector
        toward the first neighbouring station found in self.connections.
        To avoid overlapping any main-line edge we place the siding end-node
        at 90° to the left of that direction (perpendicular), offset by
        `length` metres.  A small forward nudge (length * 0.1) is added so
        the siding clears the station_out node visually and stays away from
        the incoming platform stubs, which fan in from the opposite side.

        Topology added per station
        --------------------------
          station_out  -->  {station_id}_depot_node  (siding edge, dead-end)

        The depot node has no outgoing edges — trains park here and are
        later managed via TraCI.
        """
        SIDING_LENGTH = length
        FORWARD_NUDGE = length * 0.1   # slight forward offset to clear fan-in stubs

        print(f"\n  Creating depot sidings (length={SIDING_LENGTH:.0f}m)...")
        siding_count = 0

        for station_id, station in self.stations.items():

            # --- Determine main-line direction at this station ---
            ux, uy = None, None
            for conn in self.connections:
                if conn.from_station == station_id:
                    other = self.stations[conn.to_station]
                elif conn.to_station == station_id:
                    other = self.stations[conn.from_station]
                else:
                    continue
                dx = other.x - station.x
                dy = other.y - station.y
                dist = math.hypot(dx, dy)
                if dist == 0:
                    continue
                ux, uy = dx / dist, dy / dist
                break

            if ux is None:
                ux, uy = 1.0, 0.0   # fallback for isolated stations

            # Perpendicular (90° left of travel direction)
            px, py = -uy, ux

            # station_out node position (matches _create_station_structures)
            out_x = station.x + ux * 40
            out_y = station.y + uy * 40

            # Depot end-node: perpendicular + small forward nudge
            depot_x = out_x + px * SIDING_LENGTH + ux * FORWARD_NUDGE
            depot_y = out_y + py * SIDING_LENGTH + uy * FORWARD_NUDGE

            depot_node_id = f"{station_id}_depot_node"
            station_out_id = f"{station_id}_out"

            self.nodes[depot_node_id] = {
                'id':   depot_node_id,
                'x':    depot_x,
                'y':    depot_y,
                'type': 'dead_end',
            }

            self.edges.append({
                'id':           f"{station_id}_depot_siding",
                'from':         station_out_id,
                'to':           depot_node_id,
                'length':       SIDING_LENGTH,
                'speed':        30.0,   # slow shunting speed
                'type':         'depot_siding',
                'block_section': False,
            })

            siding_count += 1

        print(f"  ✓ Added {siding_count} depot sidings")

    def load_stations(self):
        """Load stations from GeoJSON"""
        loader = StationLoader(self.config.stations_file)
        self.stations = loader.load()
    
    def load_connections_from_config(self, connections_config: List[Dict]):
        """Load connections from configuration"""
        print(f"\nLoading {len(connections_config)} connections")
        
        for conn in connections_config:
            from_name = normalize_station_name(conn['from'])
            to_name = normalize_station_name(conn['to'])
            
            if from_name not in self.stations:
                print(f"  ⚠ Warning: Station '{conn['from']}' ({from_name}) not found")
                continue
            
            if to_name not in self.stations:
                print(f"  ⚠ Warning: Station '{conn['to']}' ({to_name}) not found")
                continue
            
            # Calculate distance if not provided
            if 'distance' in conn:
                distance = conn['distance']
            else:
                from_station = self.stations[from_name]
                to_station = self.stations[to_name]
                distance = math.hypot(
                    to_station.x - from_station.x,
                    to_station.y - from_station.y
                )
            
            self.connections.append(Connection(
                from_station=from_name,
                to_station=to_name,
                distance=distance,
                speed=conn.get('speed', self.config.default_speed),
                num_tracks=conn.get('tracks', 1),
                bidirectional=conn.get('bidirectional', True)
            ))
        
        print(f"  ✓ Loaded {len(self.connections)} valid connections")
    
    def build_network(self):
        """Build complete network with block sections"""
        print("\n" + "=" * 70)
        print("BUILDING NETWORK WITH BLOCK SECTIONS")
        print("=" * 70)

        # Create structured stations first
        self._create_station_structures()
        self._create_depot_sidings()

        # Process each connection
        for conn in self.connections:
            self._process_connection(conn)
        # NEW: connect parallel tracks globally
        self._connect_parallel_tracks()
        # Generate summary
        self._print_summary()
    
    def _process_connection(self, conn: Connection):
        """Process a connection with block sections and parallel tracks"""
        print(f"\nProcessing: {conn.from_station} -> {conn.to_station}")
        print(f"  Distance: {conn.distance:.0f}m, Tracks: {conn.num_tracks}, Speed: {conn.speed}km/h")
        
        # Calculate block sections
        block_lengths = calculate_block_sections(
            conn.distance,
            self.config.block_min_length,
            self.config.block_max_length
        )
        
        print(f"  Divided into {len(block_lengths)} blocks: {[f'{b:.0f}m' for b in block_lengths]}")
        
        # Process for each track
        for track_num in range(conn.num_tracks):
            self._create_track_blocks(
                conn.from_station,
                conn.to_station,
                block_lengths,
                conn.speed,
                track_num,
                conn.num_tracks,
                direction='forward'
            )
            
            if conn.bidirectional:
                self._create_track_blocks(
                    conn.to_station,
                    conn.from_station,
                    block_lengths[::-1],  # Reverse order
                    conn.speed,
                    track_num,
                    conn.num_tracks,
                    direction='reverse'
                )
        
        # Add crossovers between parallel tracks at block boundaries
        #if conn.num_tracks > 1 and self.config.crossover_at_blocks:
        #    self._add_crossovers(
        #        conn.from_station,
        #        conn.to_station,
        #        block_lengths,
        #        conn.num_tracks,
        #        conn.speed
        #    )
    
    def _create_track_blocks(self, from_station: str, to_station: str,
                           block_lengths: List[float], speed: float,
                           track_num: int, total_tracks: int,
                           direction: str):
        """Create block sections for one track.

        Block IDs use the sorted (s1, s2) station pair so both directions
        share the same block entry.  The reverse direction counts its index
        from the opposite end, so index i (from B) maps to index n-1-i
        (from A) to align with the same physical location on the line.
        """

        track_suffix = f"_t{track_num}" if total_tracks > 1 else ""
        n = len(block_lengths)
        s1, s2 = sorted([from_station, to_station])
        is_reverse = (direction == 'reverse')

        current_node = f"{from_station}_out"

        for i, block_length in enumerate(block_lengths):
            # Determine next node
            if i == n - 1:
                # Last block - ends at destination station
                next_node = f"{to_station}_in"
            else:
                # Intermediate block - create block boundary node
                block_node_id = f"block_{from_station}_{to_station}{track_suffix}_{i+1}"

                if block_node_id not in self.nodes:
                    from_node = f"{from_station}_out"
                    to_node = f"{to_station}_in"

                    from_pos = self.nodes[from_node]
                    to_pos = self.nodes[to_node]

                    # Linear interpolation
                    total_dist = sum(block_lengths)
                    dist_so_far = sum(block_lengths[:i+1])
                    t = dist_so_far / total_dist

                    base_x = from_pos['x'] + t * (to_pos['x'] - from_pos['x'])
                    base_y = from_pos['y'] + t * (to_pos['y'] - from_pos['y'])

                    dx = to_pos['x'] - from_pos['x']
                    dy = to_pos['y'] - from_pos['y']
                    length = math.hypot(dx, dy)

                    if length == 0:
                        px, py = 0, 0
                    else:
                        px = -dy / length
                        py = dx / length

                    TRACK_SPACING = 12
                    offset = (track_num - (total_tracks - 1) / 2) * TRACK_SPACING

                    x = base_x + px * offset
                    y = base_y + py * offset
                    MIN_DIST = 5

                    if math.hypot(x - from_pos['x'], y - from_pos['y']) < MIN_DIST:
                        x += px * MIN_DIST
                        y += py * MIN_DIST

                    self.nodes[block_node_id] = {
                        'id': block_node_id,
                        'x': x,
                        'y': y,
                        'type': 'block_boundary',
                        'name': f"Block {i+1}"
                    }

                next_node = block_node_id

            # Create edge for this block section
            edge_id = f"edge_{from_station}_{to_station}{track_suffix}_{i}"

            # Map to canonical block index: reverse direction counts from the
            # opposite end, so index i from s2 aligns with index n-1-i from s1.
            canonical_i = (n - 1 - i) if is_reverse else i
            block_id = f"block_{s1}_{s2}_t{track_num}_{canonical_i}"

            if block_id not in self.block_sections:
                self.block_sections[block_id] = {
                    'edges': [],
                    'nodes': set(),
                    'track': track_num
                }

            self.block_sections[block_id]['edges'].append(edge_id)
            self.block_sections[block_id]['nodes'].update([current_node, next_node])
            self.edge_to_block[edge_id] = block_id

            edge_data = {
                'id': edge_id,
                'from': current_node,
                'to': next_node,
                'length': block_length,
                'speed': speed,
                'track': track_num,
                'block_section': True
            }

            self.edges.append(edge_data)
            self.edge_lookup[(current_node, next_node)] = edge_id
            if i > 0:
                prev_edge_id = f"edge_{from_station}_{to_station}{track_suffix}_{i-1}"
                self.edge_connections.append((prev_edge_id, edge_id))

            current_node = next_node
    
    def _add_crossovers(self, from_station: str, to_station: str,
                       block_lengths: List[float], num_tracks: int, speed: float):
        """Add crossover connections between parallel tracks at block boundaries"""
        
        print(f"  Adding crossovers between {num_tracks} parallel tracks")
        
        # Crossovers at each block boundary
        for i in range(len(block_lengths) - 1):  # Not at last boundary (that's a station)
            s1, s2 = sorted([from_station, to_station])
            block_node_base = f"block_{s1}_{s2}"
            
            for track_a in range(num_tracks):
                for track_b in range(num_tracks):
                    if track_a == track_b:
                        continue
                    
                    # Forward direction crossover
                    block_node = f"{block_node_base}_t{track_a}_{i+1}"
                    
                    if block_node in self.nodes:
                        crossover_id = f"crossover_{block_node}_to_t{track_b}"
                        
                        # Connect to the other track's block node
                        other_block_node = f"{block_node_base}_t{track_b}_{i+1}"
                        
                        if other_block_node in self.nodes:
                            self.crossovers.append({
                                'id': crossover_id,
                                'from': block_node,
                                'to': other_block_node,
                                'from_track': track_a,
                                'to_track': track_b,
                                'type': 'block_crossover',
                                'length': 50.0,
                                'speed': speed * 0.3
                            })

                            # --- CONNECT CROSSOVER TO TRACKS ---

                            incoming_edges = [
                                e for e in self.edges
                                if e['to'] == block_node and e['track'] == track_a
                            ]

                            outgoing_edges = [
                                e for e in self.edges
                                if e['from'] == other_block_node and e['track'] == track_b
                            ]

                            for in_edge in incoming_edges:
                                self.edge_connections.append((in_edge['id'], crossover_id))

                            for out_edge in outgoing_edges:
                                self.edge_connections.append((crossover_id, out_edge['id']))
        
        print(f"    ✓ Added {len([c for c in self.crossovers if from_station in c['id']])} crossovers")
    
    def _connect_parallel_tracks(self):
        """
        Connect all nodes that share the same base identity
        (i.e., differ only by track index t0, t1, etc.)
        """

        print("\nConnecting parallel track nodes (generalized)...")

        groups = defaultdict(list)

        # --- Group nodes ---
        for node_id in self.nodes:
            if not self._is_connectable_node(node_id):
                continue

            base_id = self._normalize_node_id(node_id)
            groups[base_id].append(node_id)

        connection_count = 0

        # --- Create connections ---
        for base_id, node_list in groups.items():
            if len(node_list) < 2:
                continue

            for i in range(len(node_list)):
                for j in range(len(node_list)):
                    if i == j:
                        continue

                    from_node = node_list[i]
                    to_node = node_list[j]

                    crossover_id = f"crossover_{from_node}_to_{to_node}"

                    self.crossovers.append({
                        'id': crossover_id,
                        'from': from_node,
                        'to': to_node,
                        'type': 'track_connection',
                        'length': 50.0,
                        'speed': 30.0
                    })

                    connection_count += 1

        print(f"  ✓ Added {connection_count} generalized track connections")


    def _print_summary(self):
        """Print network summary"""
        print("\n" + "=" * 70)
        print("NETWORK SUMMARY")
        print("=" * 70)
        print(f"Stations: {len([n for n in self.nodes.values() if n['type'] == 'station_in'])}")
        print(f"Block boundaries: {len([n for n in self.nodes.values() if n['type'] == 'block_boundary'])}")
        print(f"Total nodes: {len(self.nodes)}")
        print(f"Block sections: {len(self.edges)}")
        print(f"Block sections (for TraCI): {len(self.block_sections)}")
        print(f"Crossovers: {len(self.crossovers)}")
        print(f"Depot sidings: {len([e for e in self.edges if e.get('type') == 'depot_siding'])}")
        print("=" * 70)
    
    def write_outputs(self):
        """Write all output files"""
        output_path = Path(self.config.output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"\nWriting outputs to {output_path}/")
        
        self._write_nodes(output_path)
        self._write_edges(output_path)
        self._write_connections(output_path)  # SUMO connection file for crossovers
        self._write_additional(output_path)
        self._write_block_sections_json(output_path)
        self._write_summary_report(output_path)
    
    def _write_nodes(self, output_path: Path):
        """Write SUMO nodes file"""
        filepath = output_path / "nodes.nod.xml"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<nodes>\n')
            
            for node_id, node in self.nodes.items():
                node_type = "priority"
                if node.get('type') in ['station_in', 'station_out']:
                    node_type = "rail_signal"
                    radius = 20 
                else:
                    node_type = "priority"
                    radius = 10
                f.write(
                    f'<node id="{node["id"]}" x="{node["x"]:.2f}" y="{node["y"]:.2f}" '
                    f'type="{node_type}" radius="{radius}"/>\n'
                )
            
            f.write('</nodes>\n')
        
        print(f"  ✓ {filepath}")
    
    def _write_edges(self, output_path: Path):
        """Write SUMO edges file"""
        filepath = output_path / "edges.edg.xml"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<edges>\n')
            
            # Block section edges
            for edge in self.edges:
                speed_ms = edge['speed'] / 3.6 # Convert km/h to m/s
                f.write(
                    f'<edge id="{edge["id"]}" from="{edge["from"]}" to="{edge["to"]}" '
                    f'numLanes="1" speed="{speed_ms:.2f}" length="{edge["length"]}"/>\n'
                )
            
            # Crossover edges
            for crossover in self.crossovers:
                speed_ms = crossover['speed'] / 3.6
                f.write(f'    <edge id="{crossover["id"]}" from="{crossover["from"]}" to="{crossover["to"]}" ')
                f.write(f'numLanes="1" speed="{speed_ms:.2f}" length="{crossover["length"]:.2f}"/>\n')
            
            f.write('</edges>\n')
        
        print(f"  ✓ {filepath}")
    
    def _write_connections(self, output_path: Path):
        """Write SUMO connections file.

        Station topology per platform track i:
            [last block] --> station_in --> p{i}_in_edge --> platform_{i}
                         --> p{i}_out_edge --> station_out --> [first block]

        We need explicit <connection> entries for every junction where
        more than one outgoing edge is possible, i.e. everywhere a train
        could take the wrong branch if left unspecified.
        """
        filepath = output_path / "connections.con.xml"

        # ------------------------------------------------------------------
        # Build fast lookup: from_node -> [edge_id, ...]
        # Covers both block edges AND station fan-in/fan-out edges.
        # ------------------------------------------------------------------
        edges_from: Dict[str, List[str]] = defaultdict(list)
        edges_to:   Dict[str, List[str]] = defaultdict(list)
        all_edge_ids = set()

        for edge in self.edges:
            edges_from[edge['from']].append(edge['id'])
            edges_to[edge['to']].append(edge['id'])
            all_edge_ids.add(edge['id'])

        # Crossovers live separately; add them too
        for xo in self.crossovers:
            edges_from[xo['from']].append(xo['id'])
            edges_to[xo['to']].append(xo['id'])

        def write_conn(f, from_edge, to_edge):
            f.write(
                f'    <connection from="{from_edge}" to="{to_edge}" '
                f'fromLane="0" toLane="0"/>\n'
            )

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<connections>\n')

            # ==============================================================
            # 1. Consecutive block-to-block on the same track
            #    (already tracked in self.edge_connections during build)
            # ==============================================================
            f.write('\n    <!-- 1. Consecutive block sections -->\n')
            block_count = 0
            for from_edge_id, to_edge_id in self.edge_connections:
                write_conn(f, from_edge_id, to_edge_id)
                block_count += 1
            print(f"    Added {block_count} block-to-block connections")

            # ==============================================================
            # 2. Last block --> station_in --> p{i}_in_edge
            #    (block ends at station_in; fan-out to each platform entry)
            # ==============================================================
            f.write('\n    <!-- 2. Approaching block -> station entry fan-out -->\n')
            approach_count = 0
            for edge in self.edges:
                if not edge.get('block_section'):
                    continue
                to_node = edge['to']
                # Is this a station_in node?
                if not to_node.endswith('_in'):
                    continue
                # Connect block -> every p{i}_in_edge that departs from station_in
                for fan_edge_id in edges_from.get(to_node, []):
                    write_conn(f, edge['id'], fan_edge_id)
                    approach_count += 1
            print(f"    Added {approach_count} approach-block -> platform-entry connections")

            # ==============================================================
            # 3. p{i}_in_edge --> platform_{i}
            #    (fan-out edge to the actual platform edge)
            # ==============================================================
            f.write('\n    <!-- 3. Platform entry fan-out -> platform track -->\n')
            entry_count = 0
            for edge in self.edges:
                if not edge['id'].endswith('_in_edge'):
                    continue
                to_node = edge['to']
                for next_edge_id in edges_from.get(to_node, []):
                    write_conn(f, edge['id'], next_edge_id)
                    entry_count += 1
            print(f"    Added {entry_count} platform-entry -> platform connections")

            # ==============================================================
            # 4. platform_{i} --> p{i}_out_edge
            #    (platform edge to the exit stub)
            # ==============================================================
            f.write('\n    <!-- 4. Platform track -> platform exit stub -->\n')
            plat_exit_count = 0
            for edge in self.edges:
                if edge.get('type') != 'platform':
                    continue
                to_node = edge['to']
                for next_edge_id in edges_from.get(to_node, []):
                    write_conn(f, edge['id'], next_edge_id)
                    plat_exit_count += 1
            print(f"    Added {plat_exit_count} platform -> platform-exit connections")

            # ==============================================================
            # 5. p{i}_out_edge --> station_out --> first block(s)
            #    Two sub-steps: out_edge->station_out, then station_out->block
            # ==============================================================
            f.write('\n    <!-- 5. Platform exit stub -> station_out -->\n')
            exit_stub_count = 0
            for edge in self.edges:
                if not edge['id'].endswith('_out_edge'):
                    continue
                to_node = edge['to']
                for next_edge_id in edges_from.get(to_node, []):
                    write_conn(f, edge['id'], next_edge_id)
                    exit_stub_count += 1
            print(f"    Added {exit_stub_count} platform-exit -> station_out connections")

            f.write('\n    <!-- 6. station_out -> first block sections -->\n')
            depart_count = 0
            for edge in self.edges:
                if not edge.get('block_section'):
                    continue
                from_node = edge['from']
                # Only blocks that depart directly from a station_out
                if not from_node.endswith('_out'):
                    continue
                # Find all edges arriving at station_out (the exit stubs)
                for in_edge_id in edges_to.get(from_node, []):
                    # Avoid block->block (already handled in section 1)
                    in_edge = next(
                        (e for e in self.edges if e['id'] == in_edge_id), None
                    )
                    if in_edge and in_edge.get('block_section'):
                        continue
                    write_conn(f, in_edge_id, edge['id'])
                    depart_count += 1
            print(f"    Added {depart_count} station_out -> departing-block connections")

            # ==============================================================
            # 7. Crossover connections
            #    Any edge arriving at crossover['from'], and any edge
            #    departing from crossover['to'] (blocks + other crossovers)
            # ==============================================================
            f.write('\n    <!-- 7. Crossover (track switch) connections -->\n')
            xo_in_count = 0
            xo_out_count = 0

            all_edges_list = self.edges + self.crossovers  # unified for lookup

            for xo in self.crossovers:
                # Edges/crossovers leading INTO this crossover
                for e_in in all_edges_list:
                    if e_in['to'] == xo['from'] and e_in['id'] != xo['id']:
                        write_conn(f, e_in['id'], xo['id'])
                        xo_in_count += 1

                # Edges/crossovers leading OUT OF this crossover
                for e_out in all_edges_list:
                    if e_out['from'] == xo['to'] and e_out['id'] != xo['id']:
                        write_conn(f, xo['id'], e_out['id'])
                        xo_out_count += 1

            print(f"    Added {xo_in_count} crossover-in connections")
            print(f"    Added {xo_out_count} crossover-out connections")

            # ==============================================================
            # 8. station_out -> depot siding
            #    The siding departs from station_out, same as the first
            #    departing block. One connection entry per siding is enough;
            #    netconvert resolves the fork at station_out automatically.
            # ==============================================================
            f.write('\n    <!-- 8. station_out -> depot siding -->\n')
            depot_count = 0
            for edge in self.edges:
                if edge.get('type') != 'depot_siding':
                    continue
                # Find all platform exit stubs that arrive at station_out
                # and connect each one to the siding so the junction is complete
                from_node = edge['from']   # station_out
                for in_edge_id in edges_to.get(from_node, []):
                    write_conn(f, in_edge_id, edge['id'])
                    depot_count += 1
        

            f.write('</connections>\n')

        total = (block_count + approach_count + entry_count + plat_exit_count
                 + exit_stub_count + depart_count + xo_in_count + xo_out_count
                 + depot_count)
        print(f"  ✓ {filepath} (Total: {total} connections)")
    
    def _write_additional(self, output_path: Path):
        """Write additional file with bus stops only.

        Signal constraints and block occupancy are handled entirely in TraCI.
        See block_sections.json for the block topology used by the TraCI controller.
        """
        filepath = output_path / "additional.add.xml"

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<additional xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                    'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/additional_file.xsd">\n')

            # Station bus stops (one per platform edge)
            f.write('    <!-- Station Stops -->\n')
            for edge in self.edges:
                if edge.get('type') == 'platform':
                    f.write(
                        f'    <busStop id="stop_{edge["id"]}" '
                        f'lane="{edge["id"]}_0" '
                        f'startPos="0" endPos="{edge["length"]}" '
                        f'name="{edge["id"]}"/>\n'
                    )

            f.write('</additional>\n')

        print(f"  ✓ {filepath}")

    def _write_block_sections_json(self, output_path: Path):
        """Export block section topology as JSON for the TraCI controller.

        Two entry types are written to the same file:

        Regular block::

            "block_A_B_t0_3": {
                "type": "block",
                "edges": ["edge_A_B_t0_3", "edge_B_A_t0_3"],
                "forward_edge": "edge_A_B_t0_3",
                "reverse_edge": "edge_B_A_t0_3"
            }

        Physical crossover (4 SUMO edges, 1 entry)::

            "connector_A_B_1": {
                "type": "connector",
                "edges": [
                    "crossover_block_A_B_t0_1_to_block_A_B_t1_1",
                    "crossover_block_A_B_t1_1_to_block_A_B_t0_1",
                    "crossover_block_B_A_t0_10_to_block_B_A_t1_10",
                    "crossover_block_B_A_t1_10_to_block_B_A_t0_10"
                ],
                "between": [
                    "block_A_B_t0_1", "block_A_B_t1_1",
                    "block_B_A_t0_10", "block_B_A_t1_10"
                ]
            }

        Connector index pairing: for n blocks, boundary i pairs with boundary
        (n + 1 - i), e.g. n=10: 1<->10, 2<->9, 3<->8 ...

        Usage in TraCI::

            with open("block_sections.json") as f:
                units = json.load(f)

            def is_occupied(unit_id):
                return any(
                    traci.edge.getLastStepVehicleNumber(e) > 0
                    for e in units[unit_id]["edges"]
                )
        """
        import re
        filepath = output_path / "block_sections.json"

        export: Dict[str, Dict] = {}

        # ── Regular blocks ────────────────────────────────────────────────────
        # Build a station set for reliable prefix matching (handles underscores
        # in names like Nassjo_central).
        known_stations = set(self.stations.keys())

        for block_id, block in self.block_sections.items():
            # block_id: "block_{s1}_{s2}_t{track}_{i}" where s1 < s2 (sorted).
            # Recover s1/s2 by matching against known station ids.
            body = block_id[len("block_"):]
            s1 = s2 = None
            for st in sorted(known_stations, key=len, reverse=True):
                if body.startswith(st + "_"):
                    s1 = st
                    remainder = body[len(st) + 1:]
                    for st2 in sorted(known_stations, key=len, reverse=True):
                        if remainder.startswith(st2 + "_"):
                            s2 = st2
                            break
                    break
            entry: Dict = {
                "type": "block",
                "edges": block["edges"],
            }
            if s1 and s2:
                for e in block["edges"]:
                    if e.startswith(f"edge_{s1}_"):
                        entry["forward_edge"] = e
                    else:
                        entry["reverse_edge"] = e
            export[block_id] = entry

        # ── Connectors (physical crossovers) ─────────────────────────────────
        # Crossover id: crossover_block_{A}_{B}_t{ti}_{i}_to_block_{A}_{B}_t{tj}_{i}
        # One physical crossover = 4 SUMO edges grouped by (sorted(A,B), i_forward).
        # For n blocks, forward boundary i pairs with reverse boundary (n+1-i).
        # Station names may contain underscores, so parse by matching known stations.

        # Count max block index per sorted station pair
        blocks_per_pair: Dict[Tuple[str, str], int] = {}
        for bid in self.block_sections:
            body = bid[len('block_'):]
            bp_s1 = bp_s2 = None
            for st in sorted(known_stations, key=len, reverse=True):
                if body.startswith(st + '_'):
                    bp_s1 = st
                    rem = body[len(st) + 1:]
                    for st2 in sorted(known_stations, key=len, reverse=True):
                        if rem.startswith(st2 + '_'):
                            bp_s2 = st2
                            break
                    break
            if bp_s1 and bp_s2:
                bidx = int(bid.split('_')[-1])
                bkey = (bp_s1, bp_s2)
                blocks_per_pair[bkey] = max(blocks_per_pair.get(bkey, 0), bidx)

        connector_groups: Dict[Tuple, List[str]] = defaultdict(list)

        for xo in self.crossovers:
            xo_id = xo['id']
            if not xo_id.startswith('crossover_block_'):
                continue
            body = xo_id[len('crossover_block_'):]
            a = b = None
            for st in sorted(known_stations, key=len, reverse=True):
                if body.startswith(st + '_'):
                    a = st
                    rem = body[len(st) + 1:]
                    for st2 in sorted(known_stations, key=len, reverse=True):
                        if rem.startswith(st2 + '_'):
                            b = st2
                            break
                    break
            if not a or not b:
                continue
            # Extract boundary index: last number before '_to_block_'
            after_ab = xo_id[len(f'crossover_block_{a}_{b}_'):]
            idx_match = re.search(r'_([0-9]+)_to_block_', after_ab)
            if not idx_match:
                continue
            idx = int(idx_match.group(1))
            s1, s2 = min(a, b), max(a, b)
            if a == s1:
                i_forward = idx
            else:
                n = blocks_per_pair.get((s1, s2), blocks_per_pair.get((s2, s1), idx))
                i_forward = n + 1 - idx
            connector_groups[(s1, s2, i_forward)].append(xo_id)

        for (s1, s2, i_fwd), edge_ids in connector_groups.items():
            connector_id = f'connector_{s1}_{s2}_{i_fwd}'
            n = blocks_per_pair.get((s1, s2), blocks_per_pair.get((s2, s1), i_fwd))
            i_rev = n + 1 - i_fwd
            export[connector_id] = {
                'type': 'connector',
                'edges': sorted(edge_ids),
                'between': [
                    f'block_{s1}_{s2}_t0_{i_fwd}',
                    f'block_{s1}_{s2}_t1_{i_fwd}',
                    f'block_{s2}_{s1}_t0_{i_rev}',
                    f'block_{s2}_{s1}_t1_{i_rev}',
                ]
            }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export, f, indent=2, ensure_ascii=False)

        n_blocks     = sum(1 for e in export.values() if e["type"] == "block")
        n_connectors = sum(1 for e in export.values() if e["type"] == "connector")
        print(f"  ✓ {filepath}  ({n_blocks} blocks, {n_connectors} connectors)")


    def _write_summary_report(self, output_path: Path):
        """Write detailed network report"""
        filepath = output_path / "network_report.txt"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"RAILWAY NETWORK: {self.config.network_name}\n")
            f.write("=" * 70 + "\n\n")
            
            # Stations
            f.write("STATIONS:\n")
            f.write("-" * 70 + "\n")
            for node_id, node in sorted(self.nodes.items()):
                if node['type'] == 'station_in':
                    f.write(f"{node_id.split('_')[0]:30} ({node_id})\n")
            
            # Connections with blocks
            f.write(f"\n\nCONNECTIONS WITH BLOCK SECTIONS:\n")
            f.write("-" * 70 + "\n")
            for conn in self.connections:
                f.write(f"\n{self.stations[conn.from_station].name} -> {self.stations[conn.to_station].name}\n")
                f.write(f"  Distance: {conn.distance:.0f}m\n")
                f.write(f"  Tracks: {conn.num_tracks}\n")
                f.write(f"  Speed: {conn.speed}km/h\n")
                
                # Count blocks for this connection
                block_count = len([e for e in self.edges 
                                 if conn.from_station in e['id'] and conn.to_station in e['id']])
                f.write(f"  Block sections: {block_count // (conn.num_tracks * (2 if conn.bidirectional else 1))}\n")
                
                # Crossovers
                crossover_count = len([c for c in self.crossovers 
                                      if conn.from_station in c['id'] or conn.to_station in c['id']])
                if crossover_count > 0:
                    f.write(f"  Crossovers: {crossover_count}\n")
            
            # Statistics
            f.write(f"\n\nNETWORK STATISTICS:\n")
            f.write("-" * 70 + "\n")
            f.write(f"Total stations: {len([n for n in self.nodes.values() if n['type'] == 'station_in'])}\n")
            f.write(f"Total block boundaries: {len([n for n in self.nodes.values() if n['type'] == 'block_boundary'])}\n")
            f.write(f"Total nodes: {len(self.nodes)}\n")
            f.write(f"Total edges: {len(self.edges)}\n")
            f.write(f"Total block sections (TraCI): {len(self.block_sections)}\n")
            f.write(f"Total crossovers: {len(self.crossovers)}\n")
            
            total_length = sum(e['length'] for e in self.edges)
            f.write(f"\nTotal track length: {total_length/1000:.2f} km\n")
            f.write(f"Average block section length: {total_length/len(self.edges):.0f}m\n")
        
        print(f"  ✓ {filepath}")


# ============================================================================
# CONFIGURATION FILE EXAMPLE
# ============================================================================

def create_example_config(stations: Dict[str, Station], output_file: str):
    """Create example configuration file"""
    
    # Get first few stations as example
    station_list = list(stations.keys())[:5]
    
    config = {
        "network_name": "My_Railway_Network",
        "description": "Define connections between adjacent stations",
        
        "connections": [
            {
                "comment": "Connection between adjacent stations",
                "from": "Station_A",  # Use actual station name from PlNamn
                "to": "Station_B",
                "distance": 10000,  # meters (optional - will calculate from coords)
                "speed": 80,  # km/h
                "tracks": 2,  # Number of parallel tracks
                "bidirectional": True
            },
            {
                "comment": "Example with available stations",
                "from": stations[station_list[0]].name if station_list else "Station_1",
                "to": stations[station_list[1]].name if len(station_list) > 1 else "Station_2",
                "distance": 8000,
                "speed": 100,
                "tracks": 1,
                "bidirectional": True
            }
        ],
        
        "block_section_config": {
            "min_length": 800,  # meters
            "max_length": 1200,  # meters
            "add_crossovers": True  # Add crossovers between parallel tracks
        },
        
        "notes": [
            "Connections define ADJACENT stations (next to each other)",
            "Each connection will be divided into block sections of 800-1200m",
            "Crossovers are automatically added at each block boundary for parallel tracks",
            "Station names should match PlNamn from GeoJSON",
            "Spaces, å, ä, ö will be normalized automatically"
        ]
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"Created example config: {output_file}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    import sys
    
    if len(sys.argv) < 2:
        print("Railway Network Builder with Block Sections")
        print("=" * 70)
        print("\nUsage:")
        print("  1. Create example configuration:")
        print("     python block_network_builder.py template <stations.geojson>")
        print()
        print("  2. Build network:")
        print("     python block_network_builder.py build <stations.geojson> <config.json>")
        print()
        print("Features:")
        print("  - Automatic station naming from PlNamn")
        print("  - Block sections (800-1200m) with signals")
        print("  - Crossovers between parallel tracks at block boundaries")
        print("  - Realistic railway signaling for RL training")
        print()
        sys.exit(0)
    
    command = sys.argv[1]
    
    if command == 'template':
        if len(sys.argv) != 3:
            print("Usage: python block_network_builder.py template <stations.geojson>")
            sys.exit(1)
        
        stations_file = sys.argv[2]
        
        # Load stations
        loader = StationLoader(stations_file)
        stations = loader.load()
        
        # Create example config
        create_example_config(stations, "network_config.json")
        
        print("\nNext step:")
        print("  Edit network_config.json to define your connections")
        print("  Then run: python block_network_builder.py build <stations.geojson> network_config.json")
    
    elif command == 'build':
        if len(sys.argv) != 4:
            print("Usage: python block_network_builder.py build <stations.geojson> <config.json>")
            sys.exit(1)
        
        stations_file = sys.argv[2]
        config_file = sys.argv[3]
        
        # Load configuration
        with open(config_file, 'r', encoding='utf-8') as f:
            user_config = json.load(f)
        
        # Create network config
        net_config = NetworkConfig(
            stations_file=stations_file,
            network_name=user_config.get('network_name', 'Railway_Network'),
            block_min_length=user_config.get('block_section_config', {}).get('min_length', 800),
            block_max_length=user_config.get('block_section_config', {}).get('max_length', 1200),
            crossover_at_blocks=user_config.get('block_section_config', {}).get('add_crossovers', True),

            num_platforms=user_config.get('num_platforms', 2),
            station_platforms=user_config.get('station_platforms', {})
        )
        
        # Build network
        builder = RailwayNetworkBuilder(net_config)
        builder.load_stations()
        builder.load_connections_from_config(user_config.get('connections', []))
        builder.build_network()
        builder.write_outputs()
        
        print("\n" + "=" * 70)
        print("✅ NETWORK BUILD COMPLETE")
        print("=" * 70)
        print("\nGenerate SUMO network:")
        print("  netconvert --node-files=nodes.nod.xml \\")
        print("             --edge-files=edges.edg.xml \\")
        print("             --connection-files=connections.con.xml \\")
        print("             --output-file=railway.net.xml")
        print("\nUse in simulation:")
        print("  sumo --net-file=railway.net.xml \\")
        print("       --additional-files=additional.add.xml \\")
        print("       --route-files=routes.rou.xml")
    
    else:
        print(f"Unknown command: {command}")
        print("Use 'template' or 'build'")
        sys.exit(1)


if __name__ == "__main__":
    main()