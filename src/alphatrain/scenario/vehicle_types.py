from typing import List, Dict

# Cargo sub-types. Keys here must match CARGO_RATE_BY_TYPE in metrics.py.
CARGO_TYPES: List[str] = ["bulk_low", "industrial", "process", "high_value"]
# Passenger types
PASSENGER_VTYPES: List[str] = ["regional_train", "high-speed_train"]
VTYPE_MAX_SPEED_MPS: Dict[str, float] = {
    "regional_train":   44.44,
    "high-speed_train": 55.56,
    "cargo_train":      28.0,
}#Must be consistent with the max_speed in vehicles.rou.xml for each vtype