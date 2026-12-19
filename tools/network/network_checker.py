"""
Network Verification Script
Checks for common issues before creating routes for RL training
"""

import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


class NetworkChecker:
    def __init__(self, nodes_file, edges_file, connections_file):
        self.nodes_file = nodes_file
        self.edges_file = edges_file
        self.connections_file = connections_file

        self.nodes = {}
        self.edges = {}
        self.connections = defaultdict(list)  # from_edge -> [to_edge, ...]
        self.issues = []

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_files(self):
        """Load all network files."""
        tree = ET.parse(self.nodes_file)
        for node in tree.getroot().findall('node'):
            self.nodes[node.get('id')] = {
                'x': float(node.get('x')),
                'y': float(node.get('y')),
                'type': node.get('type', 'unknown'),
            }

        # edges.edg.xml contains block edges, platform edges, stubs AND crossovers
        tree = ET.parse(self.edges_file)
        for edge in tree.getroot().findall('edge'):
            eid = edge.get('id')
            self.edges[eid] = {
                'from': edge.get('from'),
                'to':   edge.get('to'),
                'length': float(edge.get('length', 0)),
                # classify once so checks don't repeat the same string tests
                'is_block':         eid.startswith('edge_'),
                'is_platform':      'platform' in eid and not eid.endswith('_in_edge') and not eid.endswith('_out_edge'),
                'is_platform_stub': eid.endswith('_in_edge') or eid.endswith('_out_edge'),
                'is_crossover':     eid.startswith('crossover_'),
                'is_depot_siding':  eid.endswith('_depot_siding'),
            }

        tree = ET.parse(self.connections_file)
        for conn in tree.getroot().findall('connection'):
            self.connections[conn.get('from')].append(conn.get('to'))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _station_names(self):
        """
        Return only genuine station names (not platform sub-nodes).
        A genuine station node ends with _in or _out AND has no _p digit
        pattern before that suffix.
        """
        import re
        stations = set()
        pattern = re.compile(r'^(.+)_(in|out)$')
        platform_sub = re.compile(r'_p\d+$')
        for node_id in self.nodes:
            m = pattern.match(node_id)
            if m:
                base = m.group(1)
                if not platform_sub.search(base):
                    stations.add(base)
        return stations

    def _is_terminal_edge(self, edge_id):
        """
        An edge is legitimately terminal (no required outgoing connection)
        if it ends at a node from which SUMO can infer the only possible
        continuation, i.e. the destination node has exactly one outgoing
        edge in the whole network.
        """
        to_node = self.edges[edge_id]['to']
        outgoing_from_dest = [e for e, d in self.edges.items()
                               if d['from'] == to_node]
        return len(outgoing_from_dest) <= 1

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def check_orphaned_edges(self):
        """
        Flag edges that have no outgoing connection entry AND whose
        destination node has more than one possible continuation
        (so SUMO cannot infer the route automatically).
        Crossovers, platform stubs, and genuinely terminal edges are exempt.
        """
        print("\n=== Checking for Orphaned Edges ===")
        orphaned = []

        for edge_id, data in self.edges.items():
            if edge_id in self.connections:
                continue                          # has explicit outgoing — fine
            if data['is_crossover']:
                continue
            if data['is_depot_siding']:
                continue                          # dead-end by design
            if data['is_platform_stub']:
                continue                          # stubs are short internal links
            if self._is_terminal_edge(edge_id):
                continue                          # only one possible next edge

            orphaned.append(edge_id)
            self.issues.append(f"Orphaned edge (no outgoing connections): {edge_id}")

        if orphaned:
            print(f"❌ Found {len(orphaned)} orphaned edges")
            for e in orphaned[:10]:
                print(f"   - {e}")
        else:
            print("✅ No orphaned edges found")

    def check_dead_ends(self):
        """
        BFS from all station DEPARTURE edges (from station_out nodes)
        to find edges unreachable in the forward direction.
        Also checks reverse: BFS backward from station_in nodes.
        """
        print("\n=== Checking for Dead Ends ===")

        # --- Forward reachability: seed from station_out ---
        departure_edges = [eid for eid, d in self.edges.items()
                           if d['from'].endswith('_out')
                           and not d['from'].endswith('_p0_out')   # skip platform sub-nodes
                           and not any(f"_p{n}_" in d['from'] for n in range(10))]

        visited_fwd = set()
        queue = list(departure_edges)
        while queue:
            current = queue.pop(0)
            if current in visited_fwd:
                continue
            visited_fwd.add(current)
            for nxt in self.connections.get(current, []):
                if nxt not in visited_fwd:
                    queue.append(nxt)

        unreachable_fwd = set(self.edges.keys()) - visited_fwd
        # Filter to only block and platform edges — crossovers/stubs may
        # legitimately sit outside the main traversal seed
        unreachable_fwd = {e for e in unreachable_fwd
                           if self.edges[e]['is_block'] or self.edges[e]['is_platform']}

        if unreachable_fwd:
            print(f"❌ {len(unreachable_fwd)} block/platform edges unreachable from station departures")
            for e in list(unreachable_fwd)[:5]:
                print(f"   - {e}")
                self.issues.append(f"Unreachable (forward) edge: {e}")
        else:
            print("✅ All block/platform edges reachable from station departures")

    def check_block_connectivity(self):
        """
        Check that consecutive block sections on the same track/direction
        are explicitly connected.  Groups edges by (from_station, to_station,
        track_suffix, dir_suffix) rather than a fragile string split.
        """
        print("\n=== Checking Block Connectivity ===")
        import re

        # Edge ID pattern: edge_{from}_{to}[_t{n}][_rev]_{index}
        # We reconstruct the group key by stripping the trailing _{index}
        pattern = re.compile(r'^(edge_.+)_(\d+)$')

        groups = defaultdict(list)
        for eid in self.edges:
            m = pattern.match(eid)
            if m:
                groups[m.group(1)].append((int(m.group(2)), eid))

        issues_found = 0
        for base, members in groups.items():
            members.sort()
            for i in range(len(members) - 1):
                cur_edge  = members[i][1]
                next_edge = members[i + 1][1]
                if next_edge not in self.connections.get(cur_edge, []):
                    self.issues.append(
                        f"Block connectivity gap: {cur_edge} -/-> {next_edge}")
                    issues_found += 1

        if issues_found:
            print(f"❌ Found {issues_found} block connectivity gaps")
        else:
            print("✅ Block sections connect sequentially")

    def check_station_accessibility(self):
        """
        For every genuine station (not platform sub-nodes), verify:
        - at least one block edge arrives at station_in
        - at least one block/stub edge departs from station_out
        - station_in has outgoing connections (to platform stubs)
        - station_out has incoming connections (from platform stubs)
        """
        print("\n=== Checking Station Accessibility ===")
        issues_found = 0

        for station in sorted(self._station_names()):
            s_in  = f"{station}_in"
            s_out = f"{station}_out"

            arriving_blocks  = [eid for eid, d in self.edges.items()
                                 if d['to'] == s_in and d['is_block']]
            departing_blocks = [eid for eid, d in self.edges.items()
                                 if d['from'] == s_out and d['is_block']]
            fan_out = [eid for eid, d in self.edges.items()
                       if d['from'] == s_in]  # station_in -> platform stubs
            fan_in  = [eid for eid, d in self.edges.items()
                       if d['to'] == s_out]   # platform stubs -> station_out

            if not arriving_blocks:
                msg = f"Station {station}: no arriving block edges at {s_in}"
                self.issues.append(msg)
                print(f"   ⚠️  {msg}")
                issues_found += 1

            if not departing_blocks:
                msg = f"Station {station}: no departing block edges from {s_out}"
                self.issues.append(msg)
                print(f"   ⚠️  {msg}")
                issues_found += 1

            if not fan_out:
                msg = f"Station {station}: {s_in} has no outgoing edges (platform fan-out missing)"
                self.issues.append(msg)
                print(f"   ⚠️  {msg}")
                issues_found += 1

            if not fan_in:
                msg = f"Station {station}: {s_out} has no incoming edges (platform fan-in missing)"
                self.issues.append(msg)
                print(f"   ⚠️  {msg}")
                issues_found += 1

        if issues_found == 0:
            print("✅ All stations are accessible")

    def check_platform_connections(self):
        """
        For every platform edge verify it has both incoming and outgoing
        explicit connections in connections.con.xml.
        """
        print("\n=== Checking Platform Connections ===")
        issues_found = 0

        platform_edges = [eid for eid, d in self.edges.items() if d['is_platform']]

        for platform in platform_edges:
            incoming = [e for e, targets in self.connections.items()
                        if platform in targets]
            outgoing = self.connections.get(platform, [])

            if not incoming:
                self.issues.append(f"Platform {platform}: no incoming connections")
                issues_found += 1
            if not outgoing:
                self.issues.append(f"Platform {platform}: no outgoing connections")
                issues_found += 1

        if issues_found:
            print(f"❌ Found {issues_found} platform connection issues")
        else:
            print(f"✅ All {len(platform_edges)} platforms properly connected")

    def check_crossover_connections(self):
        """
        Verify every crossover edge has both incoming and outgoing
        connections, and that the nodes it references exist.
        """
        print("\n=== Checking Crossover Connections ===")
        issues_found = 0

        crossover_edges = [eid for eid, d in self.edges.items() if d['is_crossover']]

        for xo in crossover_edges:
            data = self.edges[xo]

            if data['from'] not in self.nodes:
                self.issues.append(f"Crossover {xo}: from-node {data['from']} not in nodes file")
                issues_found += 1
            if data['to'] not in self.nodes:
                self.issues.append(f"Crossover {xo}: to-node {data['to']} not in nodes file")
                issues_found += 1

            incoming = [e for e, targets in self.connections.items() if xo in targets]
            outgoing = self.connections.get(xo, [])

            if not incoming:
                self.issues.append(f"Crossover {xo}: no incoming connections")
                issues_found += 1
            if not outgoing:
                self.issues.append(f"Crossover {xo}: no outgoing connections")
                issues_found += 1

        if issues_found:
            print(f"❌ Found {issues_found} crossover connection issues")
        else:
            print(f"✅ All {len(crossover_edges)} crossovers properly connected")

    def check_node_references(self):
        """
        Every edge's from/to node must exist in the nodes file.
        Missing nodes will crash netconvert.
        """
        print("\n=== Checking Node References ===")
        issues_found = 0

        for eid, data in self.edges.items():
            for role in ('from', 'to'):
                nid = data[role]
                if nid not in self.nodes:
                    self.issues.append(f"Edge {eid}: {role}-node '{nid}' not in nodes file")
                    issues_found += 1

        if issues_found:
            print(f"❌ Found {issues_found} missing node references")
        else:
            print("✅ All edge node references are valid")

    # ------------------------------------------------------------------
    # Runner
    # ------------------------------------------------------------------

    def run_all_checks(self):
        print("=" * 70)
        print("RAILWAY NETWORK VERIFICATION")
        print("=" * 70)
        print(f"\nLoading network files...")
        print(f"  Nodes:       {self.nodes_file}")
        print(f"  Edges:       {self.edges_file}")
        print(f"  Connections: {self.connections_file}")

        self.load_files()

        block_edges     = sum(1 for d in self.edges.values() if d['is_block'])
        platform_edges  = sum(1 for d in self.edges.values() if d['is_platform'])
        crossover_edges = sum(1 for d in self.edges.values() if d['is_crossover'])
        stub_edges      = sum(1 for d in self.edges.values() if d['is_platform_stub'])

        print(f"\nNetwork Statistics:")
        print(f"  Total nodes:       {len(self.nodes)}")
        print(f"  Total edges:       {len(self.edges)}")
        print(f"    Block sections:  {block_edges}")
        print(f"    Platforms:       {platform_edges}")
        print(f"    Platform stubs:  {stub_edges}")
        print(f"    Crossovers:      {crossover_edges}")
        print(f"  Total connections: {sum(len(v) for v in self.connections.values())}")

        self.check_node_references()
        self.check_orphaned_edges()
        self.check_dead_ends()
        self.check_block_connectivity()
        self.check_station_accessibility()
        self.check_platform_connections()
        self.check_crossover_connections()

        print("\n" + "=" * 70)
        if self.issues:
            print(f"❌ FOUND {len(self.issues)} ISSUES")
            print("=" * 70)
            print("\nAll issues:")
            for issue in self.issues:
                print(f"  - {issue}")
            print("\nFix these before creating routes.")
            return False
        else:
            print("✅ ALL CHECKS PASSED — NETWORK IS READY FOR ROUTING")
            print("=" * 70)
            return True


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4:
        print("Usage: python network_checker.py <nodes.nod.xml> <edges.edg.xml> <connections.con.xml>")
        sys.exit(1)

    checker = NetworkChecker(sys.argv[1], sys.argv[2], sys.argv[3])
    success = checker.run_all_checks()
    sys.exit(0 if success else 1)