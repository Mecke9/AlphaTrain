import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/training_log.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "cost_vs_conflicts.png"
SMOOTH_WINDOW = 20  # rolling-mean window (in logged episodes) for the per-conflict plot

df = pd.read_csv(src).sort_values("episode").reset_index(drop=True)
x = df["episode_n_unique_conflicts"]
total = df["episode_societal_cost_sek"]
uncontrollable = df["episode_unavoidable_cost_sek"]
controllable = total - uncontrollable

C_CTRL, C_UNCTRL, C_TOTAL = "#1f77b4", "#d95f02", "#444444"

series = [
    ("Controllable (total - unavoidable)", controllable, C_CTRL),
    ("Uncontrollable (unavoidable)", uncontrollable, C_UNCTRL),
]

fig = plt.figure(figsize=(13, 18))
gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1])
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, :])
ax_d = fig.add_subplot(gs[2, :])
ax_e = fig.add_subplot(gs[3, :])

# Top left: both components vs conflicts
for label, y, c in series:
    ax_a.scatter(x, y, s=12, alpha=0.5, color=c, label=label)
    k = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax_a.plot(xs, np.polyval(k, xs), color=c, lw=2)
ax_a.set_xlabel("Unique conflicts per episode")
ax_a.set_ylabel("Societal cost (SEK)")
ax_a.set_title("Controllable vs uncontrollable cost")
ax_a.legend(frameon=False)

# Top right: total vs conflicts, colored by episode
sc = ax_b.scatter(x, total, s=12, c=df["episode"], cmap="viridis", alpha=0.7)
ax_b.set_xlabel("Unique conflicts per episode")
ax_b.set_ylabel("Total societal cost (SEK)")
ax_b.set_title("Total cost, colored by training episode")
fig.colorbar(sc, ax=ax_b, label="episode")

# Bottom: cost per unique conflict vs episode
per_conflict = [
    ("Controllable", controllable / x, C_CTRL),
    ("Uncontrollable", uncontrollable / x, C_UNCTRL),
    ("Total", total / x, C_TOTAL),
]
for label, y, c in per_conflict:
    ax_c.scatter(df["episode"], y, s=8, alpha=0.25, color=c)
    ax_c.plot(df["episode"], y.rolling(SMOOTH_WINDOW, min_periods=1, center=True).mean(),
              color=c, lw=2, label=f"{label} (rolling mean, n={SMOOTH_WINDOW})")
ax_c.set_xlabel("Episode")
ax_c.set_ylabel("Cost per unique conflict (SEK / conflict)")
ax_c.set_title("Normalized cost per unique conflict over training")
ax_c.legend(frameon=False)

# Extra: unique conflicts per vehicle vs episode
conf_per_veh = df["episode_n_unique_conflicts"] / df["episode_n_vehicles"]
ax_d.scatter(df["episode"], conf_per_veh, s=8, alpha=0.25, color=C_TOTAL)
ax_d.plot(df["episode"], conf_per_veh.rolling(SMOOTH_WINDOW, min_periods=1, center=True).mean(),
          color=C_TOTAL, lw=2, label=f"Conflicts per vehicle (rolling mean, n={SMOOTH_WINDOW})")
ax_d.set_xlabel("Episode")
ax_d.set_ylabel("Unique conflicts per vehicle")
ax_d.set_title("Conflict density over training")
ax_d.legend(frameon=False)

# Extra: delay per unique conflict vs episode.
# The log has no total/controllable delay column. Unavoidable delay is known directly:
#   unavoidable_mean_s * n_vehicles  (ASSUMES unavoidable_mean_s is a per-vehicle mean).
# Total and controllable delay are DERIVED by converting SEK to seconds with the
# per-episode implied rate  rate = unavoidable_cost_sek / unavoidable_delay_s.
# This assumes controllable and unavoidable delay are valued at the same SEK/s within an
# episode, which is an approximation (the implied rate varies ~16% between episodes).
unavoid_delay_s = df["unavoidable_mean_s"] * df["episode_n_vehicles"]
rate_sek_per_s = uncontrollable / unavoid_delay_s
total_delay_s = total / rate_sek_per_s
ctrl_delay_s = controllable / rate_sek_per_s

delay_series = [
    ("Controllable (derived)", ctrl_delay_s / x, C_CTRL),
    ("Uncontrollable (unavoidable)", unavoid_delay_s / x, C_UNCTRL),
    ("Total (derived)", total_delay_s / x, C_TOTAL),
]
for label, y, c in delay_series:
    ax_e.scatter(df["episode"], y, s=8, alpha=0.25, color=c)
    ax_e.plot(df["episode"], y.rolling(SMOOTH_WINDOW, min_periods=1, center=True).mean(),
              color=c, lw=2, label=f"{label} (rolling mean, n={SMOOTH_WINDOW})")
ax_e.set_xlabel("Episode")
ax_e.set_ylabel("Delay per unique conflict (s / conflict)")
ax_e.set_title("Delay-equivalent per unique conflict over training")
ax_e.legend(frameon=False)

for a in (ax_a, ax_b, ax_c, ax_d, ax_e):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(out, dpi=150)

for label, y, _ in series:
    print(f"{label}: r = {np.corrcoef(x, y)[0, 1]:.3f}")
print(f"Total: r = {np.corrcoef(x, total)[0, 1]:.3f}")
print()
print("Cost per unique conflict (SEK/conflict), first vs last 10% of logged episodes:")
n = max(1, len(df) // 10)
for label, y, _ in per_conflict:
    print(f"  {label}: {y.iloc[:n].mean():.1f} -> {y.iloc[-n:].mean():.1f}")
print(f"  Conflicts per vehicle: {conf_per_veh.iloc[:n].mean():.2f} -> {conf_per_veh.iloc[-n:].mean():.2f}")
print(f"  Vehicles per episode: {df['episode_n_vehicles'].iloc[:n].mean():.1f} -> {df['episode_n_vehicles'].iloc[-n:].mean():.1f}")
print("Delay per unique conflict (s/conflict):")
for label, y, _ in delay_series:
    print(f"  {label}: {y.iloc[:n].mean():.1f} -> {y.iloc[-n:].mean():.1f}")
print(f"Implied SEK/s rate: mean {rate_sek_per_s.mean():.2f}, CV {rate_sek_per_s.std() / rate_sek_per_s.mean():.2f}")
print("Saved", out)