"""
Railway Graph Extractor - Build Schematic Networks from GeoJSON
================================================================

This tool extracts the LOGICAL topology from messy geographic railway data:
- Identifies junctions (where tracks meet)
- Detects parallel tracks
- Maps stations to track segments
- Generates simplified schematic SUMO network + editable JSON config

Perfect for RL train dispatching where you need topology, not exact geometry.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict
import sys
import unicodedata
# ============================================================================
# Helper station ID function for SUMO
# ============================================================================
def normalize_id(name):
    # Convert ä → a, ö → o, etc.
    name_ascii = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    return name_ascii.replace(" ", "_")
# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class ExtractionConfig:
    """Configuration for graph extraction"""
    # Input files
    tracks_file: str
    stations_file: str
    
    # Output files
    output_dir: str = "."
    network_json: str = "railway_network.json"  # Editable topology
    
    # Topology extraction
    junction_snap_distance: float = 10.0   # Merge track endpoints within this distance
    parallel_track_distance: float = 15.0  # Detect parallel tracks within this distance
    station_snap_distance: float = 50.0    # Snap stations to tracks
    
    # Junction detection
    min_junction_degree: int = 3  # Minimum connections to be a junction (3+ = junction)
    
    # Schematic layout
    use_geographic_positions: bool = False  # False = schematic layout, True = real coords
    
    # SUMO parameters
    default_speed: float = 80.0  # km/h
    station_length: float = 200.0  # meters


# ============================================================================
# GRAPH STRUCTURES
# ============================================================================

@dataclass
class GraphNode:
    """A node in the railway graph (junction, endpoint, or station)"""
    id: str
    x: float
    y: float
    node_type: str  # 'junction', 'endpoint', 'station'
    degree: int = 0  # Number of connected edges
    station_name: Optional[str] = None


@dataclass
class GraphEdge:
    """An edge in the railway graph (track segment)"""
    id: str
    from_node: str
    to_node: str
    length: float
    geometry: List[Tuple[float, float]]  # Original coordinates
    track_type: str = "main"  # 'main', 'siding', 'parallel'
    bidirectional: bool = True


@dataclass
class ParallelTrackGroup:
    """Group of parallel tracks (e.g., express + local)"""
    track_ids: List[str]
    direction: str  # 'north-south', 'east-west', etc.


# ============================================================================
# GEOMETRY UTILITIES
# ============================================================================

def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Euclidean distance"""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def point_to_line_distance(point: Tuple[float, float], 
                           line_start: Tuple[float, float],
                           line_end: Tuple[float, float]) -> float:
    """Perpendicular distance from point to line segment"""
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0 and dy == 0:
        return distance(point, line_start)
    
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    
    return distance(point, (closest_x, closest_y))


def polyline_length(coords: List[Tuple[float, float]]) -> float:
    """Calculate total length of polyline"""
    total = 0.0
    for i in range(len(coords) - 1):
        total += distance(coords[i], coords[i + 1])
    return total


def get_direction(p1: Tuple[float, float], p2: Tuple[float, float]) -> str:
    """Get cardinal direction of line segment"""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    
    angle = math.degrees(math.atan2(dy, dx))
    
    if -45 <= angle < 45:
        return "east-west"
    elif 45 <= angle < 135:
        return "north-south"
    elif -135 <= angle < -45:
        return "north-south"
    else:
        return "east-west"


# ============================================================================
# RAILWAY GRAPH EXTRACTOR
# ============================================================================

class RailwayGraphExtractor:
    """Extract logical railway network topology from GeoJSON"""
    
    def __init__(self, config: ExtractionConfig):
        self.config = config
        
        # Graph components
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: Dict[str, GraphEdge] = {}
        self.stations: Dict[str, GraphNode] = {}
        
        # Topology detection
        self.junctions: Set[str] = set()
        self.parallel_groups: List[ParallelTrackGroup] = []
        
        # Temporary structures
        self._endpoint_map: Dict[Tuple[float, float], List[str]] = defaultdict(list)
        
    def load_and_process(self):
        """Main processing pipeline"""
        print("=" * 70)
        print("RAILWAY GRAPH EXTRACTION")
        print("=" * 70)
        
        # Step 1: Load tracks and extract endpoints
        self._load_tracks()
        
        # Step 2: Identify junctions (where tracks meet)
        self._identify_junctions()
        
        # Step 3: Load and snap stations
        self._load_stations()
        
        # Step 4: Detect parallel tracks
        self._detect_parallel_tracks()
        
        # Step 5: Build final graph
        self._build_graph()
        
        # Step 6: Generate outputs
        self._generate_outputs()
        
        print("\n" + "=" * 70)
        print("EXTRACTION COMPLETE")
        print("=" * 70)
    
    def _load_tracks(self):
        """Load track segments from GeoJSON"""
        print(f"\n[1/6] Loading tracks from {self.config.tracks_file}")
        
        with open(self.config.tracks_file, 'r') as f:
            geojson = json.load(f)
        
        edge_counter = 0
        
        for feature in geojson.get('features', []):
            geom = feature.get('geometry', {})
            
            # Handle LineString and MultiLineString
            if geom.get('type') == 'LineString':
                lines = [geom['coordinates']]
            elif geom.get('type') == 'MultiLineString':
                lines = geom['coordinates']
            else:
                continue
            
            for line in lines:
                if len(line) < 2:
                    continue
                
                # Extract endpoints
                start = tuple(line[0][:2])
                end = tuple(line[-1][:2])
                
                # Store edge
                edge_id = f"track_{edge_counter}"
                edge_counter += 1
                
                length = polyline_length([tuple(pt[:2]) for pt in line])
                
                self.edges[edge_id] = GraphEdge(
                    id=edge_id,
                    from_node="",  # Will be assigned after junction detection
                    to_node="",
                    length=length,
                    geometry=[tuple(pt[:2]) for pt in line]
                )
                
                # Map endpoints for junction detection
                self._endpoint_map[self._snap_point(start)].append((edge_id, 'start'))
                self._endpoint_map[self._snap_point(end)].append((edge_id, 'end'))
        
        print(f"  → Loaded {len(self.edges)} track segments")
    
    def _snap_point(self, point: Tuple[float, float]) -> Tuple[float, float]:
        """Snap point to grid for junction detection"""
        tolerance = self.config.junction_snap_distance
        x, y = point
        return (round(x / tolerance) * tolerance, round(y / tolerance) * tolerance)
    
    def _identify_junctions(self):
        """Identify junction nodes where multiple tracks meet"""
        print(f"\n[2/6] Identifying junctions (min degree: {self.config.min_junction_degree})")
        
        node_counter = 0
        
        for snapped_point, connections in self._endpoint_map.items():
            degree = len(connections)
            
            # Calculate actual centroid of all endpoints near this snap point
            all_points = []
            for edge_id, end_type in connections:
                edge = self.edges[edge_id]
                if end_type == 'start':
                    all_points.append(edge.geometry[0])
                else:
                    all_points.append(edge.geometry[-1])
            
            avg_x = sum(p[0] for p in all_points) / len(all_points)
            avg_y = sum(p[1] for p in all_points) / len(all_points)
            
            # Determine node type
            if degree >= self.config.min_junction_degree:
                node_type = 'junction'
                self.junctions.add(f"node_{node_counter}")
            else:
                node_type = 'endpoint'
            
            node_id = f"node_{node_counter}"
            node_counter += 1
            
            self.nodes[node_id] = GraphNode(
                id=node_id,
                x=avg_x,
                y=avg_y,
                node_type=node_type,
                degree=degree
            )
            
            # Update edges with node IDs
            for edge_id, end_type in connections:
                edge = self.edges[edge_id]
                if end_type == 'start':
                    edge.from_node = node_id
                else:
                    edge.to_node = node_id
        
        junction_count = len(self.junctions)
        endpoint_count = len(self.nodes) - junction_count
        
        print(f"  → Found {junction_count} junctions")
        print(f"  → Found {endpoint_count} endpoints")
    
    def _load_stations(self):
        """Load stations and snap to nearest tracks"""
        print(f"\n[3/6] Loading stations from {self.config.stations_file}")
        
        if not Path(self.config.stations_file).exists():
            print(f"  ⚠ Station file not found, skipping")
            return
        
        with open(self.config.stations_file, 'r') as f:
            geojson = json.load(f)
        
        station_counter = 0
        
        for feature in geojson.get('features', []):
            geom = feature.get('geometry', {})
            props = feature.get('properties', {})
            
            if geom.get('type') != 'Point':
                continue
            
            coord = tuple(geom['coordinates'][:2])
            name = props.get('PlNamn', props.get('Name', props.get('NAME', f'Station_{station_counter}')))
            
            # Find nearest edge
            min_dist = float('inf')
            nearest_edge_id = None
            nearest_point = None
            
            for edge_id, edge in self.edges.items():
                # Check distance to each segment in the edge geometry
                for i in range(len(edge.geometry) - 1):
                    dist = point_to_line_distance(coord, edge.geometry[i], edge.geometry[i + 1])
                    
                    if dist < min_dist:
                        min_dist = dist
                        nearest_edge_id = edge_id
                        # Calculate nearest point on line
                        nearest_point = self._project_point_on_line(coord, edge.geometry[i], edge.geometry[i + 1])
            
            # Create station node if close enough
            if min_dist < self.config.station_snap_distance:
                station_id = normalize_id(name)
                station_counter += 1
                
                x, y = nearest_point if nearest_point else coord
                
                self.stations[station_id] = GraphNode(
                    id=station_id,
                    x=x,
                    y=y,
                    node_type='station',
                    station_name=name
                )
                
                # Store which edge this station is on
                self.stations[station_id].degree = -1  # Marker for "on edge"
                # We'll handle splitting edges at stations in build_graph
            else:
                print(f"  ⚠ Station '{name}' too far from tracks ({min_dist:.1f}m)")
        
        print(f"  → Loaded {len(self.stations)} stations")
    
    def _project_point_on_line(self, point: Tuple[float, float],
                               line_start: Tuple[float, float],
                               line_end: Tuple[float, float]) -> Tuple[float, float]:
        """Project point onto line segment"""
        px, py = point
        x1, y1 = line_start
        x2, y2 = line_end
        
        dx = x2 - x1
        dy = y2 - y1
        
        if dx == 0 and dy == 0:
            return line_start
        
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
        
        return (x1 + t * dx, y1 + t * dy)
    
    def _detect_parallel_tracks(self):
        """Detect parallel track segments"""
        print(f"\n[4/6] Detecting parallel tracks")
        
        # Group edges by direction and proximity
        direction_groups = defaultdict(list)
        
        for edge_id, edge in self.edges.items():
            if len(edge.geometry) < 2:
                continue
            
            direction = get_direction(edge.geometry[0], edge.geometry[-1])
            direction_groups[direction].append(edge_id)
        
        parallel_count = 0
        
        for direction, edge_ids in direction_groups.items():
            # Check pairwise proximity
            checked = set()
            
            for i, edge_id_1 in enumerate(edge_ids):
                for edge_id_2 in edge_ids[i + 1:]:
                    if (edge_id_1, edge_id_2) in checked:
                        continue
                    
                    checked.add((edge_id_1, edge_id_2))
                    
                    edge1 = self.edges[edge_id_1]
                    edge2 = self.edges[edge_id_2]
                    
                    # Check if edges are parallel (similar length and close)
                    length_ratio = min(edge1.length, edge2.length) / max(edge1.length, edge2.length)
                    
                    if length_ratio < 0.7:  # Not similar length
                        continue
                    
                    # Check average distance between edges
                    avg_dist = self._average_distance_between_edges(edge1, edge2)
                    
                    if avg_dist < self.config.parallel_track_distance:
                        # Found parallel tracks
                        self.parallel_groups.append(ParallelTrackGroup(
                            track_ids=[edge_id_1, edge_id_2],
                            direction=direction
                        ))
                        parallel_count += 1
                        
                        # Mark as parallel
                        edge1.track_type = 'parallel'
                        edge2.track_type = 'parallel'
        
        print(f"  → Detected {parallel_count} parallel track pairs")
    
    def _average_distance_between_edges(self, edge1: GraphEdge, edge2: GraphEdge) -> float:
        """Calculate average distance between two edges"""
        # Sample points along edge1 and measure distance to edge2
        samples = min(10, len(edge1.geometry))
        step = max(1, len(edge1.geometry) // samples)
        
        total_dist = 0.0
        count = 0
        
        for i in range(0, len(edge1.geometry), step):
            point = edge1.geometry[i]
            
            # Find distance to edge2
            min_dist = float('inf')
            for j in range(len(edge2.geometry) - 1):
                dist = point_to_line_distance(point, edge2.geometry[j], edge2.geometry[j + 1])
                min_dist = min(min_dist, dist)
            
            total_dist += min_dist
            count += 1
        
        return total_dist / count if count > 0 else float('inf')
    
    def _build_graph(self):
        """Build final graph structure"""
        print(f"\n[5/6] Building final graph")
        
        # Merge station nodes into graph
        for station_id, station in self.stations.items():
            self.nodes[station_id] = station
        
        print(f"  → Total nodes: {len(self.nodes)}")
        print(f"  → Total edges: {len(self.edges)}")
        
        # Validate graph connectivity
        self._validate_graph()
    
    def _validate_graph(self):
        """Check for common issues"""
        issues = []
        
        # Check for disconnected edges
        for edge_id, edge in self.edges.items():
            if not edge.from_node or not edge.to_node:
                issues.append(f"Edge {edge_id} missing node connections")
            elif edge.from_node not in self.nodes or edge.to_node not in self.nodes:
                issues.append(f"Edge {edge_id} references non-existent nodes")
        
        if issues:
            print(f"  ⚠ Found {len(issues)} issues:")
            for issue in issues[:5]:  # Show first 5
                print(f"    - {issue}")
            if len(issues) > 5:
                print(f"    ... and {len(issues) - 5} more")
        else:
            print(f"  ✓ Graph validation passed")
    
    def _generate_outputs(self):
        """Generate all output files"""
        print(f"\n[6/6] Generating output files")
        
        output_path = Path(self.config.output_dir)
        output_path.mkdir(exist_ok=True)
        
        # 1. JSON topology (editable)
        self._write_topology_json(output_path / self.config.network_json)
        
        # 2. SUMO files
        self._write_sumo_files(output_path)
        
        # 3. Summary report
        self._write_summary(output_path / "network_summary.txt")
    
    def _write_topology_json(self, filepath: Path):
        """Write editable JSON topology"""
        topology = {
            'metadata': {
                'description': 'Railway network topology - edit this file to adjust the network',
                'source_tracks': self.config.tracks_file,
                'source_stations': self.config.stations_file,
                'extraction_config': asdict(self.config)
            },
            'nodes': {},
            'edges': {},
            'stations': {},
            'junctions': list(self.junctions),
            'parallel_track_groups': [
                {
                    'tracks': group.track_ids,
                    'direction': group.direction
                }
                for group in self.parallel_groups
            ]
        }
        
        # Convert nodes
        for node_id, node in self.nodes.items():
            topology['nodes'][node_id] = {
                'id': node.id,
                'x': round(node.x, 3),
                'y': round(node.y, 3),
                'type': node.node_type,
                'degree': node.degree
            }
            
            if node.station_name:
                topology['stations'][node_id] = {
                    'name': node.station_name,
                    'node_id': node.id
                }
        
        # Convert edges
        for edge_id, edge in self.edges.items():
            topology['edges'][edge_id] = {
                'id': edge.id,
                'from': edge.from_node,
                'to': edge.to_node,
                'length': round(edge.length, 2),
                'type': edge.track_type,
                'bidirectional': edge.bidirectional,
                'geometry_points': len(edge.geometry)
            }
        
        with open(filepath, 'w') as f:
            json.dump(topology, f, indent=2)
        
        print(f"  ✓ {filepath}")
    
    def _write_sumo_files(self, output_path: Path):
        """Write SUMO network files"""
        # Nodes
        nodes_file = output_path / "nodes.nod.xml"
        with open(nodes_file, 'w') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<nodes>\n')
            
            for node_id, node in self.nodes.items():
                f.write(f'    <node id="{node.id}" x="{node.x:.3f}" y="{node.y:.3f}" ')
                f.write(f'type="{"priority" if node.node_type == "junction" else "priority"}"/>\n')
            
            f.write('</nodes>\n')
        
        print(f"  ✓ {nodes_file}")
        
        # Edges
        edges_file = output_path / "edges.edg.xml"
        with open(edges_file, 'w') as f:
            f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            f.write('<edges>\n')
            
            for edge_id, edge in self.edges.items():
                speed_ms = self.config.default_speed / 3.6
                f.write(f'    <edge id="{edge.id}" from="{edge.from_node}" to="{edge.to_node}" ')
                f.write(f'numLanes="1" speed="{speed_ms:.2f}" length="{edge.length:.2f}"/>\n')
            
            f.write('</edges>\n')
        
        print(f"  ✓ {edges_file}")
        
        # Stations
        if self.stations:
            stations_file = output_path / "stations.add.xml"
            with open(stations_file, 'w') as f:
                f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
                f.write('<additional>\n')
                
                for station_id, station in self.stations.items():
                    # Find edge this station is on
                    # For now, just output station positions
                    # In a real implementation, we'd split edges at station locations
                    f.write(f'    <!-- Station: {station.station_name} at ({station.x:.1f}, {station.y:.1f}) -->\n')
                
                f.write('</additional>\n')
            
            print(f"  ✓ {stations_file}")
    
    def _write_summary(self, filepath: Path):
        """Write network summary report"""
        with open(filepath, 'w') as f:
            f.write("RAILWAY NETWORK EXTRACTION SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Source Files:\n")
            f.write(f"  Tracks: {self.config.tracks_file}\n")
            f.write(f"  Stations: {self.config.stations_file}\n\n")
            
            f.write(f"Network Statistics:\n")
            f.write(f"  Total Nodes: {len(self.nodes)}\n")
            f.write(f"    - Junctions: {len(self.junctions)}\n")
            f.write(f"    - Endpoints: {len([n for n in self.nodes.values() if n.node_type == 'endpoint'])}\n")
            f.write(f"    - Stations: {len(self.stations)}\n")
            f.write(f"  Total Edges: {len(self.edges)}\n")
            f.write(f"  Parallel Track Groups: {len(self.parallel_groups)}\n\n")
            
            total_length = sum(e.length for e in self.edges.values())
            f.write(f"  Total Track Length: {total_length / 1000:.2f} km\n")
            f.write(f"  Average Edge Length: {total_length / len(self.edges):.2f} m\n\n")
            
            f.write(f"Junctions (degree >= {self.config.min_junction_degree}):\n")
            for junction_id in sorted(self.junctions):
                node = self.nodes[junction_id]
                f.write(f"  {junction_id}: degree={node.degree} at ({node.x:.1f}, {node.y:.1f})\n")
            
            f.write(f"\nStations:\n")
            for station_id, station in sorted(self.stations.items()):
                f.write(f"  {station.station_name}: at ({station.x:.1f}, {station.y:.1f})\n")
        
        print(f"  ✓ {filepath}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main entry point"""
    
    config = ExtractionConfig(
        # UPDATE THESE PATHS:
        tracks_file="Rail_segments_small.geojson",
        stations_file="Stations.geojson",
        
        output_dir=".",
        network_json="railway_network.json",
        
        # Topology extraction parameters
        junction_snap_distance=10.0,      # Merge endpoints within 10m
        parallel_track_distance=15.0,     # Detect parallel tracks within 15m
        station_snap_distance=50.0,       # Snap stations within 50m
        min_junction_degree=3,            # 3+ connections = junction
        
        # SUMO parameters
        default_speed=80.0,
        station_length=200.0
    )
    
    extractor = RailwayGraphExtractor(config)
    extractor.load_and_process()
    
    print("\n" + "=" * 70)
    print("NEXT STEPS:")
    print("=" * 70)
    print("1. Review the network topology:")
    print(f"   - Open '{config.network_json}' to see detected junctions, stations, and connections")
    print(f"   - Check 'network_summary.txt' for statistics")
    print()
    print("2. Edit the topology if needed (add/remove connections, adjust classifications)")
    print()
    print("3. Generate SUMO network:")
    print(f"   netconvert --node-files=nodes.nod.xml --edge-files=edges.edg.xml \\")
    print(f"              --output-file=railway_network.net.xml")
    print()
    print("4. For RL training, you now have:")
    print("   - Clear junction points (decision points)")
    print("   - Station locations (stops)")
    print("   - Parallel tracks (routing options)")
    print("   - Simplified topology (faster simulation)")
    print("=" * 70)


if __name__ == "__main__":
    main()
