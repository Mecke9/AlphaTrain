"""
Difficulty
==========
Named difficulty presets and the DifficultyConfig dataclass.
Import this in your TraCI env to build configs programmatically.

Presets are starting points — override any field freely:

    from alphatrain.config.difficulty import PRESETS, DifficultyConfig
    cfg = DifficultyConfig(**PRESETS["medium"])
    cfg.sigma = 0.2   # override one field
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional


# ============================================================================
# Route traversal time constants 
# ============================================================================

DEPARTURE_BUFFER:      int = 1200  # 20 min margin for delays () 
# ============================================================================
# Color combinations for vehicle types (for visualization)
# ============================================================================

VTYPE_COLORS: Dict[str, str] = {
    "regional_train":    "255,0,0", # Colour: Red
    "cargo_train":       "0,255,0", # Colour: Green
    "high-speed_train":  "0,0,255", # Colour: Blue
}

# ============================================================================
# Passenger work/leisure ratio + cargo sub-type vocabulary
# ============================================================================
# Shared between schedule_generator.py (samples these per vehicle)

# Uniform sampling bounds for a passenger vehicle's work_ratio.
WORK_RATIO_RANGE: tuple[float, float] = (0.15, 0.7) # Tuned here

MAX_TRAINS_PER_STATION = 7      # count at t=1 (base is 2 -> multiplier 3.5)
MAX_STOP_FRACTION      = 0.5    # share of the episode's vehicles stopped at t=1
MAX_INFRA_PER_BRANCH = 3        # per-branch closure cap at t=1
MIN_STOP_DURATION_MAX  = 180    # max_stop_duration at t=0
MAX_STOP_DURATION_MAX  = 600    # max_stop_duration at t=1

def stochastic_round(x: float, rng: random.Random) -> int:
    """Round x down or up with probability equal to its fractional part,
    so the expected value is exactly x and small counts don't step."""
    lo = math.floor(x)
    return lo + (1 if rng.random() < x - lo else 0)

def sample_difficulty(base: DifficultyConfig, rng: random.Random) -> DifficultyConfig:
    """Jitters only the vtype mix per episode. Train counts are driven by
    train_count_multiplier (set by interpolate_difficulty); sigma, route_tier
    and headways are fixed."""
    high_speed_portion = max(0.0, base.vtype_proportions["high-speed_train"] + rng.uniform(-0.15, 0.15))
    proportions = {
        "regional_train":   0.0,
        "high-speed_train": high_speed_portion,
        "cargo_train":      1 - high_speed_portion,
    }
    total = sum(proportions.values())
    proportions = {k: v / total for k, v in proportions.items()}

    fields = asdict(base)
    fields["vtype_proportions"] = proportions
    return DifficultyConfig(**fields)

def sample_curriculum_t(frontier, progress, rng, replay_weight_start=0.5, replay_weight_floor=0.30, frontier_spread=0.15):#Increase floor for a higher replay of simply scenarios
    replay_weight = replay_weight_start + (replay_weight_floor - replay_weight_start) * progress
    if rng.random() < replay_weight:
        return rng.uniform(0.0, frontier)
    return max(0.0, frontier - abs(rng.gauss(0.0, frontier_spread)))

def interpolate_difficulty(t: float, base: DifficultyConfig) -> DifficultyConfig:
    t = max(0.0, min(1.0, t))
    fields = asdict(base)
    base_n = max(1, min(base.base_trains_per_station.values()))   # 2
    fields["route_tier"] = "medium_short_mix"
    fields["train_count_multiplier"] = 1.0 + (MAX_TRAINS_PER_STATION / base_n - 1.0) * t  # 1.0 -> 3.5
    return DifficultyConfig(**fields)


def interpolate_disturbance(t: float, base: DisturbanceConfig) -> DisturbanceConfig:
    t = max(0.0, min(1.0, t))
    fields = asdict(base)
    fields["stop_fraction"]     = MAX_STOP_FRACTION * t
    fields["max_stop_duration"] = int(round(MIN_STOP_DURATION_MAX + (MAX_STOP_DURATION_MAX - MIN_STOP_DURATION_MAX) * t))
    fields["max_infra_per_branch"] = MAX_INFRA_PER_BRANCH * t
    fields["max_block_duration"] = int(round(300 + 300 * t))
    return DisturbanceConfig(**fields)

# ============================================================================
# DifficultyConfig (for generating schedules and disturbances)
# ============================================================================
@dataclass
class DisturbanceConfig:
    stop_fraction:      float = 0.0    # share of the episode's vehicles that get one forced hold
    min_stop_duration:  int   = 120
    max_stop_duration:  int   = 180
    max_infra_per_branch: float = 0.0   # upper bound on closures per branch (0..3, grows with t)
    min_block_duration: int   = 120
    max_block_duration: int   = 300
    permanent:          bool  = False


@dataclass
class DifficultyConfig:
    """
    Full configuration for one difficulty level.
    All fields have defaults matching the "low" preset.
    """

    # --- Episode window ---------------------------------------------------
    sim_duration_s: int = 7200
    warmup_s:       int = 20

    # --- Route tier -------------------------------------------------------
    # "short"  → line routes only
    # "medium" → through + roundtrip_line
    # "long"   → roundtrip_through + medium pool
    route_tier: str = "short"

    # Ratio of long-to-medium routes when tier="long".
    # 0.7 means 70% roundtrip_through, 30% medium (through + roundtrip_line).
    long_medium_ratio: float = 0.7

    # Ratio of medium-to-short when tier="medium_short_mix". 0.6 means 60%
    # medium, 40% short — independent of long_medium_ratio, which governs
    # the separate long+medium combination.
    medium_short_ratio: float = 0.6


    # When True and tier="medium_short_mix", short routes are scheduled to
    # depart after all medium departures from that station. When False,
    # both pools start at warmup_s and interleave freely once merged.
    # Deliberately separate from medium_routes_depart_last — the two tier
    # combinations (long+medium, medium+short) can have independent
    # sequencing preferences.
    short_routes_depart_last: bool = True

    # When True and tier="long", medium routes are scheduled to depart
    # after all long route departures, as close to their own latest valid
    # departure time as possible.
    medium_routes_depart_last: bool = True

    # --- Train counts per station -----------------------------------------
    # Base counts scaled by difficulty multiplier.
    # Keys must match station names in static["station_roles"].
    base_trains_per_station: Dict[str, int] = field(default_factory=lambda: {
    "Eksjo": 2, "Ormaryd": 2, "Forserum": 2, "Malmback": 2,
    "Tjunnaryd": 2, "Ulvstorp": 2, "Nassjo_central": 2,
})
    # Multiplier applied to base counts:  low=1  medium=2  high=3

    train_count_multiplier: float = 1.0 # Scale

    # --- Vehicle type proportions -----------------------------------------
    # Must sum to 1.0. Applied via largest-remainder rounding so counts
    # are always exact whole numbers.
    # Example: {"regional_train": 0.7, "express": 0.3}
    vtype_proportions: Dict[str, float] = field(
        default_factory=lambda: {"regional_train": 0.0, "high-speed_train": 0.7, "cargo_train": 0.3}
    )

    # --- Driver imperfection ----------------------------------------------
    # 0.0 = fully deterministic train behaviour (default). 1 = high variability in acceleration, deceleration, and max speed.
    sigma: float = 0.0

    # --- Stop durations ---------------------------------------------------
    # Stop time per station must match 
    stop_time_per_station: int = 240

    # Controls the amount of random additional dwell time.
    stop_duration_std_s: int = 45
    # Maximum additional dwell time allowed.
    stop_duration_max_extra_s: int = 120

    stop_duration: Dict = field(default_factory=lambda: {
        "central": {
            "dist": "half_normal",
        },
        "branch": {
            "dist": "half_normal",
        },
        "intermediate": {
            "dist": "half_normal",
        },
    })

    # --- Departure timing -------------------------------------------------
    departure_mode: str = "poisson"   # "poisson" | "fixed"


    # Minimum gap between consecutive departures from the same station.
    min_headway_s: int = stop_time_per_station # Rule of thumb from trafikverket: "Täthet mellan tåg" - 4 min, can make it 60, 120, 180 too

    # Maximum gap between consecutive departures from the same station (conflict density).
    max_headway_s: int =  2 * stop_time_per_station

    demand_bookings: Dict[str,Dict[str,float]] = field(default_factory=lambda: {
        "cargo":     {"mean": 878, "std": 270, "min": 488, "max": 1307}, # Tons and based on "Table 2. Train sets in the Samgods model" in "A stochastic logistics module in Samgods" with System train; heavy (STAX 30) removed
        "passengers": {"mean": 216,  "std": 50, "min": 50,  "max": 309}, # Passenger count based on SJ's average number of seats in a train and capcity utilizatoin from: "Resandeflöden på Sveriges järnvägsnät - Analys av utbud och efterfrågan på tågresor"
    })

    # --- Evaluation mode --------------------------------------------------
    eval_mode: bool = False

    def __post_init__(self):
        """Configure the dwell-time distribution for every station type."""

        min_s = self.stop_time_per_station
        std_s = self.stop_duration_std_s
        max_s = min_s + self.stop_duration_max_extra_s

        for station_cfg in self.stop_duration.values():
            station_cfg.update(
                min_s=min_s,
                std_s=std_s,
                max_s=max_s,
            )

# ============================================================================
# Named presets
# ============================================================================
# base_trains_per_station is left empty here — fill in your station names
# after loading static data, or set them directly in your training script.
# train_count_multiplier is the scaling knob: tune from trial and error.

PRESETS: Dict[str, Dict] = {
    "eval": {
        "route_tier":              "medium",
        "long_medium_ratio":        0.7,
        "medium_routes_depart_last": True,
        "train_count_multiplier":   2.0,
        "vtype_proportions":        {"regional_train": 0.0, "high-speed_train": 0.5, "cargo_train": 0.5},
        "departure_mode":           "fixed",    
        "max_headway_s":            480,
        "sigma":                    0.0,        # fully deterministic trains in eval
        "base_trains_per_station":  {
                "Eksjo":          2,   # longest branch, warrants more traffic
                "Ormaryd":        2,
                "Forserum":         2,
                "Malmback":        2,
                "Tjunnaryd":  2,
                "Ulvstorp": 2,  
                "Nassjo_central":          2,   # central station, but no branch routes start here
            },
        "eval_mode":                True,
    },
}