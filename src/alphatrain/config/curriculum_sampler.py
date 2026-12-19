"""
curriculum_sampler.py

Replaces frontier_gate.py. No gating, no baseline cache, no frontier: every
training episode draws its (t_traffic, t_disturbance) independently from a
fixed training region, uniformly over [0, t_traffic_max] x [0, t_disturbance_max],
with extra probability mass on the hardest corner of that region.

    t_traffic, t_disturbance = sample_t(cfg.curriculum, ep_rng)

Why this is safe on resume: sampling is stateless. train.py already builds a
per-episode rng from (seed, episode), so episode N gets the same (t_traffic,
t_disturbance) whether the run was interrupted or not. There is nothing to
restore.

Anything above the training maximum (e.g. t = 1.0) is never trained on and is
left for the evaluation to measure generalisation.
"""
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class CurriculumConfig:
    t_traffic_max:     float = 0.5
    t_disturbance_max: float = 0.5
    # Share of episodes drawn exactly at the hardest corner
    # (t_traffic_max, t_disturbance_max). The remaining episodes are uniform over the
    # whole box, which itself contains that corner with probability ~0.
    corner_prob:       float = 0.15
    # None  -> continuous uniform on [0, max].
    # 0.1   -> uniform over the grid {0.0, 0.1, ..., max} per axis (max must be a multiple).
    grid_step:         Optional[float] = None

    def __post_init__(self):
        for name in ("t_traffic_max", "t_disturbance_max"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name}={v} must be in [0, 1]")
        if not 0.0 <= self.corner_prob <= 1.0:
            raise ValueError(f"corner_prob={self.corner_prob} must be in [0, 1]")
        if self.grid_step is not None:
            if self.grid_step <= 0:
                raise ValueError("grid_step must be positive")
            for name in ("t_traffic_max", "t_disturbance_max"):
                n = getattr(self, name) / self.grid_step
                if abs(n - round(n)) > 1e-9:
                    raise ValueError(f"{name} is not a multiple of grid_step={self.grid_step}")


def _draw(t_max: float, step: Optional[float], rng: random.Random) -> float:
    if step is None:
        return rng.uniform(0.0, t_max)
    return round(rng.randint(0, round(t_max / step)) * step, 4)


def sample_t(cfg: CurriculumConfig, rng: random.Random) -> Tuple[float, float]:
    """Draw (t_traffic, t_disturbance) for one training episode."""
    if rng.random() < cfg.corner_prob:
        return cfg.t_traffic_max, cfg.t_disturbance_max
    return (_draw(cfg.t_traffic_max, cfg.grid_step, rng),
            _draw(cfg.t_disturbance_max, cfg.grid_step, rng))


if __name__ == "__main__":
    # Quick sanity check: python -m alphatrain.config.curriculum_sampler
    import statistics as st
    for cfg in (CurriculumConfig(), CurriculumConfig(grid_step=0.1)):
        s = [sample_t(cfg, random.Random(i)) for i in range(20_000)]
        corner = sum(1 for a, b in s if (a, b) == (cfg.t_traffic_max, cfg.t_disturbance_max)) / len(s)
        print(f"grid_step={cfg.grid_step}: corner share={corner:.3f} "
              f"mean t_traffic={st.mean(a for a, _ in s):.3f} mean t_dist={st.mean(b for _, b in s):.3f} "
              f"max=({max(a for a, _ in s):.2f}, {max(b for _, b in s):.2f}) distinct={len(set(s))}")