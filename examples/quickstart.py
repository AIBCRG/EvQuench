"""Minimal EvQuench-Sim example: quench an alumina plate and record it with an event camera.

Run from the repository root:  python examples/quickstart.py
Takes about two minutes; writes quickstart_events.png.
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evquench.scenario import PhysicsConfig, simulate_physics, ObsConfig, observe
from evquench.analysis import integrated_log_map, detect_cracks, pixel_metrics

# 1. physics: 100 ms of an alumina plate quenched from 800 C into water
trace = simulate_physics(PhysicsConfig(material="alumina", T0_C=800, cooling="water_quench", t_end=0.1))
print(f"physics: {trace.stats['n_broken']} broken bonds, {trace.wall_time:.0f} s")

# 2. observation with the 850 nm LED ring
obs = observe(trace, ObsConfig(led=True, keep_roi=False))
ev = obs.events
labels = np.bincount(ev["label"], minlength=3)
print(f"events: {len(ev)} (thermal {labels[0]}, crack {labels[1]}, noise {labels[2]}), {obs.wall_time:.0f} s")

# 3. detect cracks from the events and compare with ground truth
L = integrated_log_map(ev)
mask, _ = detect_cracks(L, polarity=-1, z_high=4.0, z_low=2.0)
print("crack-pixel metrics:", {k: round(v, 3) if isinstance(v, float) else v
                               for k, v in pixel_metrics(mask, obs.crack_mask).items()})

# 4. picture: integrated events (bottom half of the field of view)
fig, ax = plt.subplots(1, 2, figsize=(10, 2.6))
ax[0].imshow(np.clip(L[360:], -0.8, 0.8), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
ax[0].set_title("integrated LED events, sum of C*p")
ax[1].imshow(obs.crack_mask[360:], cmap="gray", aspect="auto")
ax[1].set_title("ground-truth cracks")
for a in ax:
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
fig.savefig("quickstart_events.png", dpi=150)
print("saved quickstart_events.png")
