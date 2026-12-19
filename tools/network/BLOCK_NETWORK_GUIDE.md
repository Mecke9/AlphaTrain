# Block Signaling Railway Network Builder

## What This Does

Creates realistic railway networks for RL-based train dispatching with:

✅ **Proper station naming** from GeoJSON `PlNamn` field  
✅ **Block sections** (800-1200m segments) with signals  
✅ **Crossovers** between parallel tracks at every block boundary  
✅ **Occupancy control** through block signaling system  

Perfect for real-time train dispatching with reinforcement learning.

---

## Key Concepts

### 1. Station Naming

**From GeoJSON:**
```json
{
  "properties": {
    "PlNamn": "Nässjö Central"
  }
}
```

**Becomes station ID:**
```
Nassjo_Central  (å→a, spaces→_)
```

**Normalization rules:**
- `å`, `ä` → `a`
- `ö` → `o`
- Spaces → `_`
- Other special chars removed

### 2. Adjacent Connections

You define connections between **adjacent stations only**:

```json
{
  "from": "Nässjö Central",
  "to": "Vetlanda",
  "tracks": 2
}
```

This means: "These two stations are next to each other with 2 parallel tracks between them"

**NOT:** Define all possible routes (the builder creates those automatically)

### 3. Block Sections

Long segments are automatically divided into blocks:

```
Connection: Station A -------- 10km -------- Station B

Becomes:
Station A → Block_1 → Block_2 → Block_3 → Block_4 → Block_5 → Block_6 → Block_7 → Block_8 → Block_9 → Block_10 → Station B
            (1000m)   (1000m)   (1000m)   (1000m)   (1000m)   (1000m)   (1000m)   (1000m)   (1000m)   (1000m)
```

Each block:
- Has a **signal** at the end (controls entry to next block)
- Is 800-1200m long (target: 1000m)
- Can only be occupied by **one train** at a time

### 4. Crossovers on Parallel Tracks

For connections with multiple parallel tracks, crossovers are added at **every block boundary**:

```
Track 0:  Station A ═══ Block_1 ═══ Block_2 ═══ Block_3 ═══ Station B
                        ╱ ╲         ╱ ╲         ╱ ╲         ╱ ╲
Track 1:  Station A ═══ Block_1 ═══ Block_2 ═══ Block_3 ═══ Station B
```

Crossovers allow trains to:
- Switch between express and local tracks
- Overtake slower trains
- Route around occupied blocks

---

## Complete Workflow

### Step 1: Create Configuration Template

```bash
python block_network_builder.py template stations.geojson
```

This creates `network_config.json` with all your stations listed.

**Output example:**
```json
{
  "network_name": "My_Railway_Network",
  "connections": [
    {
      "from": "Nässjö Central",
      "to": "Vetlanda",
      "distance": 20000,
      "speed": 100,
      "tracks": 2,
      "bidirectional": true
    }
  ],
  "block_section_config": {
    "min_length": 800,
    "max_length": 1200,
    "add_crossovers": true
  }
}
```

### Step 2: Edit Configuration

Define your **adjacent connections**:

```json
{
  "connections": [
    {
      "comment": "Main line - double track",
      "from": "Nässjö Central",
      "to": "Vetlanda",
      "distance": 20000,
      "speed": 100,
      "tracks": 2,
      "bidirectional": true
    },
    {
      "comment": "Branch line - single track",
      "from": "Nässjö Central",
      "to": "Eksjö",
      "distance": 35000,
      "speed": 80,
      "tracks": 1,
      "bidirectional": true
    },
    {
      "comment": "Continuing main line",
      "from": "Vetlanda",
      "to": "Jönköping",
      "distance": 45000,
      "speed": 120,
      "tracks": 2,
      "bidirectional": true
    }
  ]
}
```

**Important:** Only define connections between stations that are **directly adjacent** in reality.

### Step 3: Build Network

```bash
python block_network_builder.py build stations.geojson network_config.json
```

This generates:
- `nodes.nod.xml` - All nodes (stations + block boundaries)
- `edges.edg.xml` - All edges (block sections + crossovers)
- `connections.con.xml` - Connection rules
- `additional.add.xml` - Stations and signals
- `network_report.txt` - Detailed summary

### Step 4: Generate SUMO Network

```bash
netconvert --node-files=nodes.nod.xml \
           --edge-files=edges.edg.xml \
           --connection-files=connections.con.xml \
           --output-file=railway.net.xml
```

### Step 5: Use in Simulation

```bash
sumo --net-file=railway.net.xml \
     --additional-files=additional.add.xml \
     --route-files=your_routes.rou.xml
```

---

## Example Network

### Input Configuration:

```json
{
  "network_name": "Nassjo_Junction",
  "connections": [
    {
      "from": "Nässjö Central",
      "to": "Vetlanda",
      "distance": 20000,
      "speed": 100,
      "tracks": 2,
      "bidirectional": true
    },
    {
      "from": "Nässjö Central",
      "to": "Eksjö",
      "distance": 35000,
      "speed": 80,
      "tracks": 1,
      "bidirectional": true
    }
  ]
}
```

### Generated Network:

**Nässjö → Vetlanda (20km, 2 tracks):**
- Divided into ~20 blocks (1000m each)
- Each track has 20 block sections
- 40 crossovers total (20 block boundaries × 2 directions)
- 40 signals (20 per track)

**Nässjö → Eksjö (35km, 1 track):**
- Divided into ~35 blocks (1000m each)
- 35 block sections
- 0 crossovers (single track)
- 35 signals

**Total Network:**
- 3 stations
- ~110 nodes (3 stations + ~107 block boundaries)
- ~115 edges (block sections + crossovers)
- ~75 signals

---

## Understanding Block Sections

### Why Block Sections?

In real railways and SUMO simulations with trains:

1. **Safety:** Prevents collisions by ensuring only one train per block
2. **Capacity:** Multiple trains can be on same line, just in different blocks
3. **Signaling:** Signals control entry to blocks (red if occupied, green if clear)
4. **RL State:** Each block is a discrete state element

### Block Length Calculation

```python
# Example: 10,000m connection
# Target block length: 1000m (midpoint of 800-1200m)

num_blocks = round(10000 / 1000) = 10 blocks
actual_length = 10000 / 10 = 1000m per block ✓

# Example: 25,000m connection
num_blocks = round(25000 / 1000) = 25 blocks
actual_length = 25000 / 25 = 1000m per block ✓

# Example: 7,000m connection
num_blocks = round(7000 / 1000) = 7 blocks
actual_length = 7000 / 7 = 1000m per block ✓

# Example: 500m connection (too short)
num_blocks = max(2, round(500 / 1000)) = 2 blocks
actual_length = 500 / 2 = 250m per block
# Adjusted: 500m stays as single block ✓
```

Blocks are always between 800-1200m to balance:
- **Shorter blocks:** More fine-grained control, slower simulation
- **Longer blocks:** Less control, faster simulation, lower capacity

---

## Crossover Logic

### Crossovers at Stations

At each station with multiple tracks, trains can switch between any tracks:

```
        Track 0
       ╱╲ ╱╲ ╱╲
Station ═══════ (crossovers in all directions)
       ╲╱ ╲╱ ╲╱
        Track 1
```

### Crossovers at Block Boundaries

At each block boundary between parallel tracks:

```
Track 0: Block_A ═══════ Block_B
                  ╲    ╱
                   ╲  ╱  (crossover: can switch tracks here)
                    ╲╱
                    ╱╲
                   ╱  ╲
                  ╱    ╲
Track 1: Block_A ═══════ Block_B
```

**Use cases:**
- **Overtaking:** Fast train on Track 0 overtakes slow train on Track 1
- **Routing:** Train switches to avoid occupied block ahead
- **Load balancing:** Distribute trains across parallel tracks

### Crossover Speed

Crossovers have reduced speed (30% of main track speed):

```json
{
  "main_track_speed": 100,  // km/h
  "crossover_speed": 30     // km/h (100 × 0.3)
}
```

This models the physical constraint of track switches.

---

## RL State Representation

With block sections, your RL state becomes very structured:

### State Example:

```python
state = {
    # Station occupancy
    'stations': {
        'Nassjo_Central': {'occupied': True, 'train_id': 'train_1'},
        'Vetlanda': {'occupied': False, 'train_id': None},
        'Eksjo': {'occupied': True, 'train_id': 'train_3'}
    },
    
    # Block occupancy
    'blocks': {
        'edge_Nassjo_Central_Vetlanda_t0_0': {'occupied': False},
        'edge_Nassjo_Central_Vetlanda_t0_1': {'occupied': True, 'train_id': 'train_2'},
        'edge_Nassjo_Central_Vetlanda_t0_2': {'occupied': False},
        # ... all blocks ...
    },
    
    # Signal states
    'signals': {
        'signal_edge_Nassjo_Central_Vetlanda_t0_0': 'green',
        'signal_edge_Nassjo_Central_Vetlanda_t0_1': 'red',  # Block occupied
        'signal_edge_Nassjo_Central_Vetlanda_t0_2': 'green',
        # ... all signals ...
    },
    
    # Train positions
    'trains': [
        {
            'id': 'train_1',
            'current_edge': 'edge_Nassjo_Central_Vetlanda_t0_5',
            'position': 750.5,  # meters along edge
            'speed': 85.3,
            'destination': 'Vetlanda',
            'next_signal': 'signal_edge_Nassjo_Central_Vetlanda_t0_5',
            'signal_state': 'green'
        },
        # ... other trains ...
    ]
}
```

### Action Space:

At junctions and crossovers:

```python
actions = {
    'train_1': {
        'type': 'route_choice',
        'options': [
            'continue_on_track_0',
            'crossover_to_track_1',
            'stop_at_signal'
        ]
    },
    'train_2': {
        'type': 'signal_control',
        'options': [
            'set_signal_green',  # Allow into next block
            'set_signal_red'     # Hold at current block
        ]
    }
}
```

---

## Advanced Configuration

### Custom Block Lengths

```json
{
  "block_section_config": {
    "min_length": 500,   // Shorter blocks for more control
    "max_length": 800,
    "add_crossovers": true
  }
}
```

**Tradeoffs:**
- **Shorter blocks:** Finer control, more complex state space, slower simulation
- **Longer blocks:** Simpler state, faster simulation, less routing flexibility

### Disable Crossovers

For simple networks or testing:

```json
{
  "block_section_config": {
    "add_crossovers": false  // No track switching
  }
}
```

### Mixed Track Configurations

```json
{
  "connections": [
    {
      "comment": "Urban section - frequent crossovers",
      "from": "Stockholm Central",
      "to": "Uppsala",
      "tracks": 4,  // Quad-track
      "block_section_config": {
        "min_length": 500,
        "max_length": 800
      }
    },
    {
      "comment": "Rural section - infrequent crossovers",
      "from": "Uppsala",
      "to": "Gävle",
      "tracks": 2,
      "block_section_config": {
        "min_length": 1000,
        "max_length": 1500
      }
    }
  ]
}
```

---

## Debugging

### Visualize in SUMO-GUI

```bash
sumo-gui --net-file=railway.net.xml \
         --additional-files=additional.add.xml
```

Look for:
- ✓ All stations present
- ✓ Block boundaries evenly spaced
- ✓ Crossovers connect parallel tracks
- ✓ No disconnected segments

### Check Network Report

Open `network_report.txt`:

```
CONNECTIONS WITH BLOCK SECTIONS:
----------------------------------------------------------------------

Nässjö Central -> Vetlanda
  Distance: 20000m
  Tracks: 2
  Speed: 100km/h
  Block sections: 40  (20 per track × 2 directions)
  Crossovers: 80
```

Verify:
- Block section count makes sense (~distance/1000)
- Crossovers = (num_blocks - 1) × num_tracks × 2 × (num_tracks - 1)

### Common Issues

**Problem:** Station name not found
```
⚠ Warning: Station 'Nässjö' (Nassjo) not found
```
**Solution:** Check exact spelling in GeoJSON PlNamn field

**Problem:** Too many/few blocks
```
Block sections: 5  (expected ~20 for 20km)
```
**Solution:** Adjust `min_length` and `max_length` in config

**Problem:** No crossovers generated
```
Crossovers: 0  (expected >0 for parallel tracks)
```
**Solution:** Ensure `add_crossovers: true` in config

---

## Performance Considerations

### Network Size Impact

| Stations | Connections | Avg Distance | Blocks | Nodes | Edges | SUMO Load Time |
|----------|-------------|--------------|--------|-------|-------|----------------|
| 5 | 4 | 10km | ~40 | ~45 | ~120 | <1s |
| 10 | 12 | 15km | ~180 | ~190 | ~500 | ~2s |
| 20 | 25 | 20km | ~500 | ~520 | ~1400 | ~5s |
| 50 | 75 | 25km | ~1875 | ~1925 | ~5200 | ~15s |

### RL Training Impact

With blocks, your state space is:
```
num_states = num_blocks × 2  (occupied or not)
           + num_crossovers × num_tracks  (routing options)
           + num_trains × (speed, position, destination)
```

**Recommendations:**
- Start with 3-5 stations for initial RL training
- Gradually add stations as agent learns
- Use longer blocks (1000-1200m) to reduce state space
- Disable crossovers in early training phases

---

## Summary

This builder creates **realistic railway networks** optimized for RL training:

✅ **Proper naming** from GeoJSON PlNamn  
✅ **Block signaling** for occupancy control  
✅ **Automatic crossovers** for flexible routing  
✅ **Structured state space** for RL agents  
✅ **Scalable complexity** from simple to realistic  

Perfect for real-time train dispatching with reinforcement learning!
