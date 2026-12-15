"""Graphical abstract (Elsevier: >= 1328 x 531 px, 13 x 5 cm aspect)."""
import os
from common import *
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from evquench.scenario import load_trace
from evquench.render import Renderer
from evquench.radiometry import Radiometer
from evquench.analysis import detect_cracks, anomaly_map

det = jload("detection.json")
tr = load_trace(os.path.join(TR, "alumina_T800_water_quench_s1_t300ms.pkl"))
rend = Renderer(tr.geom, Radiometer(), tr.mat)
dl = np.load(os.path.join(OBS, "alumina_T800_water_quench_s1_t300ms_led.npz"))
r0 = 330
plt.rcParams.update({"font.size": 8})
fig = plt.figure(figsize=(13 / 2.54 * 1.6, 5 / 2.54 * 1.6))
fig.patch.set_facecolor("white")
W = [0.015, 0.265, 0.515]
titles = ["1  Physics: quench of hot alumina", "2  EVK4 events (850 nm LED)", "3  Cracks recovered from events"]
for k, x0 in enumerate(W):
    ax = fig.add_axes([x0, 0.17, 0.225, 0.66])
    if k == 0:
        i = np.searchsorted(tr.times, 0.1)
        Ti = rend.temperature_image(tr.T_grid[i]) - 273.15
        ax.imshow(Ti[r0:], cmap="inferno", vmin=100, vmax=800, aspect="auto")
        sel = tr.break_time <= 0.1
        P = 0.5 * (tr.segs[sel, 0] + tr.segs[sel, 1])
        ax.plot(P[:, 0] / 8e-6, (tr.geom.H - P[:, 1]) / 8e-6 - r0, ".", ms=0.7, color="cyan")
        ax.set_xlim(0, 1279); ax.set_ylim(720 - r0 - 1, 0)
        ax.text(10, 375, "quenched edge (water)", color="white", fontsize=6.5, va="bottom")
        ax.text(10, 20, "T field + cracks (t = 100 ms)", color="black", fontsize=6.5, va="top")
    elif k == 1:
        ev = dl["events"]
        m = (ev["t"] >= 90e3) & (ev["t"] < 110e3) & (ev["y"] >= r0)
        img = np.zeros((720 - r0, 1280))
        np.add.at(img, (ev["y"][m] - r0, ev["x"][m]), ev["p"][m].astype(float))
        L = dl["L_nom"][r0:]
        from scipy.ndimage import gaussian_filter as _gf
        ax.imshow(np.clip(_gf(L, 0.8), -0.8, 0.8), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto", interpolation="antialiased")
        ax.text(10, 20, "integrated events, 0–300 ms", color="k", fontsize=6.5, va="top")
    else:
        z = det["tuning"]["led"]["z_high"]
        mk, _ = detect_cracks(dl["L_nom"], -1, z_high=z, z_low=z / 2)
        A = np.clip(-anomaly_map(dl["L_nom"])[r0:], -3, 3)
        ax.imshow(A, cmap="gray", vmin=-3, vmax=3, aspect="auto")
        from scipy.ndimage import binary_dilation as _bd
        rgb = np.zeros((720 - r0, 1280, 4))
        rgb[_bd(dl["mask"][r0:], iterations=3)] = [0.1, 0.9, 0.2, 0.9]
        rgb[_bd(mk[r0:], iterations=3)] = [0.95, 0.15, 0.15, 0.95]
        ax.imshow(rgb, aspect="auto", interpolation="nearest")
        ax.text(10, 20, "red: detected   green: ground truth", color="white", fontsize=6.5, va="top")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(titles[k], fontsize=8.5, weight="bold", loc="left")
    if k < 2:
        fig.patches.append(FancyArrowPatch((x0 + 0.228, 0.5), (x0 + 0.248, 0.5), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=12, color="#333"))
ax = fig.add_axes([0.765, 0.08, 0.225, 0.84]); ax.axis("off")
ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", fc="#eef4f8", ec="#2a6f97", transform=ax.transAxes))
lines = [("EvQuench-Sim", 11, "bold"),
         ("heat · fracture · radiometry ·", 6.8, "normal"), ("optics · EVK4 event sensor", 6.8, "normal"),
         ("", 4, "normal"),
         ("• 1 event ≈ CλT²/c₂ of cooling", 7, "normal"), ("  (13 K at 800 °C, 850 nm)", 6.5, "normal"),
         ("• event thermometry 5–9 K RMSE", 7, "normal"),
         ("• LED-lit cracks: precision ≈ 0.9", 7, "normal"),
         ("• cracks born < 1 µm wide,", 7, "normal"), ("  visible ~10 ms after rupture", 6.5, "normal"),
         ("• 40× finer timing than 250 fps", 7, "normal"), ("  camera at 19× less data", 6.5, "normal")]
y = 0.94
for txt, fs, wt in lines:
    ax.text(0.05, y, txt, fontsize=fs, weight=wt, va="top", transform=ax.transAxes, color="#123")
    y -= 0.075 if fs > 6 else 0.04
out = os.path.join(RES, "figures", "graphical_abstract")
fig.savefig(out + ".png", dpi=300); fig.savefig(out + ".pdf")
print("saved", out)
