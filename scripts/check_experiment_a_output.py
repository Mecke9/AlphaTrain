import pandas as pd

from alphatrain.paths import OUTPUT_DIR

d = OUTPUT_DIR / "Experiment_A_smoke_train3"
ep  = pd.read_csv(d / "episodes.csv")
veh = pd.read_csv(d / "vehicles.csv")
key = ["condition_id", "seed", "policy"]

print("episodes rows:", len(ep), "(expect 54)")
print("vehicle rows: ", len(veh), "(expect ~1100)")

# every vehicle row belongs to a logged episode, and vice versa
ek = set(map(tuple, ep[key].values))
vk = set(map(tuple, veh[key].values))
print("vehicle keys not in episodes:", len(vk - ek), "(expect 0)")
print("episodes without vehicle rows:", len(ek - vk), "(expect 0)")

# vehicle rows per episode must equal n_vehicles
counts = veh.groupby(key).size().rename("n_rows").reset_index()
m = ep.merge(counts, on=key)
print("n_vehicles mismatches:", (m["n_vehicles"] != m["n_rows"]).sum(), "(expect 0)")

# both policies ran on every scenario
print(ep.groupby(["condition_id", "seed"])["policy"].nunique().eq(2).all(), "(expect True)")

# per-episode totals agree with the sum of the vehicle rows (small rounding differences are fine)
s = veh.groupby(key)[["delay_s", "societal_cost"]].sum().reset_index()
m = ep.merge(s, on=key)
print("max |total_delay - sum(delay)|:", (m["total_delay_s"] - m["delay_s"]).abs().max())
print("max |total_cost - sum(cost)|:  ", (m["total_cost_actual"] - m["societal_cost"]).abs().max())

# quick sanity on the data itself
print(veh["vehicle_type"].value_counts())
print(veh["completed"].mean(), "mean completed")
print(veh.isna().sum()[lambda x: x > 0])   # cargo_type blanks for passenger trains are expected