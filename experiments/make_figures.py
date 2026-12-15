"""Build all paper figures from results/raw/*.json and data/observations."""
import os, glob, sys
from common import *
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = os.path.join(RES, "figures")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False})
C1, C2, C3, C4, C5 = "#2a6f97", "#d1495b", "#edae49", "#00798c", "#66a182"
GREY = "#555555"
which = sys.argv[1:] or ["all"]


def want(name):
    return "all" in which or name in which


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- Fig 1 -----
if want("fig1"):
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    boxes = [
        (0.1, "1  Heat flow", "2D FV, T-dependent k, c$_p$\nRobin quench edge h(T)\nface radiation (fin)"),
        (2.1, "2  Thermo-elastic\nfracture", "random spring lattice\nWeibull bond strength\nµs crack timing"),
        (4.1, "3  Radiometry", "Planck × ε(λ,T)\n850 nm band-pass × QE\nslit-cavity crack, LED"),
        (6.1, "4  Optics", "camera equation\nPSF (diffraction+defocus)\n1280×720, 8 µm/px"),
        (8.1, "5  EVK4 sensor", "log photoreceptor τ(r)\nthreshold mismatch\nshot noise, ERC"),
    ]
    for x, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.35), 1.75, 2.3, boxstyle="round,pad=0.03", fc="#eef4f8", ec=C1, lw=1))
        ax.text(x + 0.875, 2.3, title, ha="center", va="center", fontsize=8.5, weight="bold", color=C1)
        ax.text(x + 0.875, 1.15, body, ha="center", va="center", fontsize=7, color="#222")
        if x < 8:
            ax.annotate("", xy=(x + 2.0, 1.5), xytext=(x + 1.85, 1.5), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(5, 0.05, "Outputs: events (x, y, t, p, label) · temperature field T(x,y,t) · crack masks, openings and µs initiation times",
            ha="center", fontsize=7.5, color=GREY)
    save(fig, "fig1_pipeline")

# ---------------------------------------------------------------- Fig 2 -----
if want("fig2"):
    v = jload("verify.json")
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.0))
    ax = axs[0]
    for tt, col in zip(["0.01", "0.05", "0.2", "0.5"], [C1, C4, C3, C2]):
        p = v["heat"]["ny144_h30000"]["profiles"][tt]
        y = np.array(p["y"]) * 1e3
        ax.plot(y, np.array(p["ana"]) - 273.15, color=col, lw=1.2, label=f"{float(tt)*1e3:.0f} ms")
        ax.plot(y[::8], np.array(p["num"])[::8] - 273.15, "o", ms=2.2, color=col)
    ax.set_xlabel("distance from quenched edge (mm)"); ax.set_ylabel("T (°C)")
    ax.set_title("(a) heat: FV (dots) vs series"); ax.legend(frameon=False, loc="lower right")
    ax = axs[1]
    e = v["elastic"]["disorder0.2"]; e0 = v["elastic"]["disorder0.0"]
    ax.plot(np.array(e["y"]) * 1e3, np.array(e["analytic"]) * 1e3, color="k", lw=1.2, label="beam theory")
    ax.plot(np.array(e0["y"]) * 1e3, np.array(e0["lattice"]) * 1e3, "s", ms=2.2, color=C4, label="regular lattice")
    ax.plot(np.array(e["y"]) * 1e3, np.array(e["lattice"]) * 1e3, "o", ms=2.2, color=C2, label="disordered lattice")
    ax.set_xlabel("y (mm)"); ax.set_ylabel(r"$\sigma_{xx}/E$ (×10$^{-3}$)")
    ax.set_title("(b) thermal stress"); ax.legend(frameon=False, loc="upper right")
    ax = axs[2]
    for key, col in [("C0.1_lam850", C1), ("C0.2_lam850", C4), ("C0.3_lam850", C2)]:
        d = v["event_law"][key]
        T = np.array(d["T_C"])
        ax.plot(T, d["N_predicted"], color=col, lw=1.2, label=f"C={key[1:4]}")
        ax.plot(T[::6], np.array(d["N_measured"])[::6], "o", ms=2.2, color=col)
    ax.axvspan(400, 600, color="#eee", lw=0)
    ax.invert_xaxis(); ax.set_xlabel("T (°C), cooling →"); ax.set_ylabel("events / pixel")
    ax.set_title("(c) events vs Planck integral"); ax.legend(frameon=False)
    ax = axs[3]
    L = v["latency"]
    r = np.array([d["r"] for d in L]); lat = np.array([d["latency_s"] for d in L]); pr = np.array([d["predicted_s"] for d in L])
    ax.loglog(r, pr * 1e6, color="k", lw=1.2, label=r"$\tau(r)\,\ln\frac{\Delta}{\Delta-C}$")
    ax.loglog(r, lat * 1e6, "o", ms=3, color=C2, label="simulated")
    ax.set_xlabel("photo-electron rate (e⁻/s)"); ax.set_ylabel("latency (µs)")
    ax.set_title("(d) pixel latency"); ax.legend(frameon=False)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig2_verification")

# ---------------------------------------------------------------- Fig 3 -----
if want("fig3"):
    fr = jload("fracture.json")
    import pickle
    from evquench.scenario import load_trace
    fig = plt.figure(figsize=(7.4, 5.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.62, 0.62, 1.15], hspace=0.75, wspace=0.5)
    T0s = [400, 600, 800, 1000]
    for i, T0 in enumerate(T0s):
        ax = fig.add_subplot(gs[i // 2, 2 * (i % 2):2 * (i % 2) + 2])
        tr = load_trace(os.path.join(TR, f"alumina_T{T0}_water_quench_s10_t500ms.pkl"))
        seg = tr.segs * 1e3
        t = tr.break_time * 1e3
        from matplotlib.collections import LineCollection
        lc = LineCollection(seg, cmap="viridis", norm=matplotlib.colors.LogNorm(0.5, 500), lw=1.6)
        lc.set_array(np.maximum(t, 0.5)); ax.add_collection(lc)
        ax.set_xlim(0, 10.24); ax.set_ylim(0, 3.2); ax.set_aspect("equal")
        ax.set_title(f"({'abcd'[i]}) ΔT = {T0-20} K"); ax.set_xticks([0, 2.5, 5, 7.5, 10])
        if i % 2 == 0: ax.set_ylabel("y (mm)")
        if i >= 2: ax.set_xlabel("x (mm)")
    cax = fig.add_axes([0.93, 0.50, 0.012, 0.36]); cb = fig.colorbar(lc, cax=cax); cb.set_label("break time (ms)", fontsize=7)
    # (b) spacing vs depth hierarchy
    ax = fig.add_subplot(gs[2, 0:2])
    cols = {400: C3, 600: C4, 800: C1, 1000: C2}
    for T0 in (600, 800, 1000):
        runs = [r for r in fr["runs"] if r["T0"] == T0]
        d = np.array(runs[0]["depth_mm"])
        n = np.mean([r["n_cracks"] for r in runs], axis=0)
        ok = n > 0
        ax.loglog(d[ok], 10.24 / n[ok], "o-", ms=2.5, lw=1, color=cols[T0], label=f"ΔT={T0-20} K")
    dd = np.array([0.2, 2.5]); ax.loglog(dd, 1.6 * dd / dd[0] * 1.0, "k--", lw=0.8, label="∝ depth")
    ax.set_xlabel("depth from quenched edge (mm)"); ax.set_ylabel("mean crack spacing (mm)")
    ax.set_title("(e) crack-spacing hierarchy"); ax.legend(frameon=False, ncol=2)
    # (c) dTc vs Bi
    ax = fig.add_subplot(gs[2, 2:4])
    dtc = []
    for f in glob.glob(os.path.join(RES, "raw", "dtc_*.json")):
        dtc += jload(os.path.basename(f))
    mc = {"alumina": C1, "zirconia": C2, "sic": C3}
    for m in ("alumina", "zirconia", "sic"):
        rr = [r for r in dtc if r["material"] == m]
        if not rr: continue
        hs = sorted(set(r["h"] for r in rr))
        Bi = np.array([np.mean([r["Bi"] for r in rr if r["h"] == h]) for h in hs])
        lat = np.array([[r["dTc_lattice"] for r in rr if r["h"] == h] for h in hs])
        beam = np.array([np.mean([r["dTc_beam_weakest_link"] for r in rr if r["h"] == h]) for h in hs])
        man = np.array([np.mean([r["dTc_manson"] for r in rr if r["h"] == h]) for h in hs])
        ax.errorbar(Bi, lat.mean(1), yerr=[lat.mean(1) - lat.min(1), lat.max(1) - lat.mean(1)], fmt="o", ms=3.5,
                    color=mc[m], capsize=2, label=f"{m} lattice")
        ax.plot(Bi, beam, "-", color=mc[m], lw=1)
        ax.plot(Bi, man, ":", color=mc[m], lw=1)
    ax.plot([], [], "k-", lw=1, label="beam + weakest link")
    ax.plot([], [], "k:", lw=1, label="Manson closed form")
    sim = [r for r in fr["runs"] if r["n_broken"] > 0]
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Biot number  hH/k"); ax.set_ylabel("critical ΔT$_c$ (K)")
    ax.set_title("(f) crack-initiation threshold"); ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center",
                                                              bbox_to_anchor=(0.5, -0.28))
    save(fig, "fig3_fracture")

# ---------------------------------------------------------------- Fig 4 -----
if want("fig4"):
    vis = jload("visibility.json")
    T = np.array(vis["T_C"])
    A = vis["materials"]["alumina"]
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.05))
    lc = {"650": C3, "750": C5, "850": C1, "950": C2}
    for lam in ("650", "750", "850", "950"):
        axs[0].semilogy(T, A[lam]["rate"], color=lc[lam], lw=1.2, label=f"{lam} nm")
        dt = np.array(A[lam]["dT_per_event"]); dt[dt > 200] = np.nan
        axs[1].plot(T, dt, color=lc[lam], lw=1.2)
        axs[2].semilogy(T, np.array(A[lam]["tau"]) * 1e6, color=lc[lam], lw=1.2)
    from evquench.radiometry import wien_dT_per_event
    axs[1].plot(T, wien_dT_per_event(0.2, 850e-9, T + 273.15), "k--", lw=0.8, label="Wien, 850 nm")
    axs[0].axhline(50, color=GREY, lw=0.6, ls=":"); axs[0].text(260, 70, "dark current", fontsize=6.5, color=GREY)
    axs[0].set_ylabel("e⁻/s per pixel"); axs[0].set_title("(a) photo-electron rate"); axs[0].legend(frameon=False, fontsize=6.5)
    axs[1].set_ylabel("K per event (C = 0.2)"); axs[1].set_ylim(0, 40); axs[1].set_title("(b) thermal step per event")
    axs[1].legend(frameon=False, fontsize=6.5)
    axs[2].set_ylabel("τ (µs)"); axs[2].set_title("(c) pixel time constant")
    ax = axs[3]
    ax.semilogy(T, np.array(A["850"]["w_min_passive"]) * 1e6, color=C2, lw=1.4, label="passive (glow)")
    for E, ls in (("led3", ":"), ("led10", "-"), ("led100", "--")):
        ax.semilogy(T, np.array(A[E]["w_min_active"]) * 1e6, color=C1, lw=1.2, ls=ls, label=f"LED {E[3:]} W/m²")
    ax.set_ylim(0.2, 50); ax.set_ylabel("min. opening (µm)"); ax.set_title("(d) single-event crack visibility")
    ax.legend(frameon=False, fontsize=6.2)
    for a in axs:
        a.set_xlabel("T (°C)")
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig4_visibility")

# ---------------------------------------------------------------- Fig 5 -----
if want("fig5"):
    from evquench.scenario import load_trace
    from evquench.render import Renderer
    from evquench.radiometry import Radiometer
    tr = load_trace(os.path.join(TR, "alumina_T800_water_quench_s1_t300ms.pkl"))
    rend = Renderer(tr.geom, Radiometer(), tr.mat)
    dp = np.load(os.path.join(OBS, "alumina_T800_water_quench_s1_t300ms_passive.npz"))
    dl = np.load(os.path.join(OBS, "alumina_T800_water_quench_s1_t300ms_led.npz"))
    wins = [(4e3, 8e3), (25e3, 35e3), (90e3, 110e3), (250e3, 290e3)]
    r0 = 330
    fig, axs = plt.subplots(3, 4, figsize=(7.4, 3.9))
    for j, (a, b) in enumerate(wins):
        tm = 0.5 * (a + b) * 1e-6
        i = int(np.clip(np.searchsorted(tr.times, tm), 1, len(tr.times) - 1))
        Ti = rend.temperature_image(tr.T_grid[i]) - 273.15
        ax = axs[0, j]
        im0 = ax.imshow(Ti[r0:], cmap="inferno", vmin=100, vmax=800, aspect="auto")
        sel = tr.break_time <= tm
        if sel.any():
            P = 0.5 * (tr.segs[sel, 0] + tr.segs[sel, 1])
            ax.plot(P[:, 0] / 8e-6, (tr.geom.H - P[:, 1]) / 8e-6 - r0, ".", ms=0.6, color="cyan")
        ax.set_title(f"{a/1e3:.0f}–{b/1e3:.0f} ms", fontsize=8)
        for k, (d, cm) in enumerate(((dp, "RdBu_r"), (dl, "RdBu_r"))):
            ev = d["events"]
            m = (ev["t"] >= a) & (ev["t"] < b) & (ev["y"] >= r0)
            img = np.zeros((720 - r0, 1280))
            np.add.at(img, (ev["y"][m] - r0, ev["x"][m]), ev["p"][m].astype(float))
            vmax = max(np.percentile(np.abs(img), 99.5), 1)
            axs[k + 1, j].imshow(img, cmap=cm, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].set_ylabel("GT T + cracks", fontsize=7.5)
    axs[1, 0].set_ylabel("passive events", fontsize=7.5)
    axs[2, 0].set_ylabel("850 nm LED events", fontsize=7.5)
    cax = fig.add_axes([0.92, 0.68, 0.01, 0.2]); cb = fig.colorbar(im0, cax=cax); cb.set_label("°C", fontsize=7)
    fig.text(0.5, 0.01, "bottom 3.1 mm of the 10.24 mm wide field of view (quenched edge at the bottom); red = ON, blue = OFF",
             ha="center", fontsize=7, color=GREY)
    fig.subplots_adjust(wspace=0.04, hspace=0.12, right=0.9)
    save(fig, "fig5_sequence")

# ---------------------------------------------------------------- Fig 6 -----
if want("fig6"):
    th = jload("thermometry.json")
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.2), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    ax = axs[0]
    for m, col, lab in (("T_nom", C2, "nominal C"), ("T_cal", C1, "flat-field calibrated C")):
        v = th["vs_T"][m]
        x = np.array(v["T_bin_lo"]) + 25
        y = np.array([np.nan if a is None else a for a in v["rmse"]])
        b = np.array([np.nan if a is None else a for a in v["bias"]])
        ax.plot(x, y, "o-", ms=3, color=col, label=f"RMSE, {lab}")
        ax.plot(x, b, "s--", ms=2.5, color=col, lw=0.8, label=f"bias, {lab}")
    ax.axvspan(300, 550, color="#eee", lw=0); ax.set_ylim(-5, 40)
    ax.text(310, 36, "below glow threshold:\nerror rises to >200 K", fontsize=6, color=GREY, va="top")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("true temperature (°C)"); ax.set_ylabel("error (K)"); ax.set_title("(a) event thermometry error (4×4 px)")
    ax.legend(frameon=False, fontsize=5.8, loc="upper right")
    d = np.load(os.path.join(OBS, "alumina_T800_water_quench_s1_t300ms_passive.npz"))
    k = 2
    Tg = d["T_gt"][k] - 273.15; Tc = d["T_cal"][k] - 273.15
    im = axs[1].imshow(Tc, cmap="inferno", vmin=300, vmax=800, aspect="auto")
    axs[1].set_title(f"(b) estimate, t = {d['t_eval'][k]*1e3:.0f} ms")
    err = Tc - Tg
    im2 = axs[2].imshow(np.where(Tg >= 550, err, np.nan), cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
    axs[2].set_title("(c) error where T ≥ 550 °C (K)")
    for a in axs[1:]:
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=axs[1], fraction=0.05); fig.colorbar(im2, ax=axs[2], fraction=0.05)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig6_thermometry")

# ---------------------------------------------------------------- Fig 7 -----
if want("fig7"):
    from evquench.analysis import detect_cracks, anomaly_map
    det = jload("detection.json")
    fig = plt.figure(figsize=(7.4, 4.3))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    r0 = 330
    for j, (mode, key, pol, fn, title) in enumerate((
            ("led", "L_nom", -1, "alumina_T800_water_quench_s1_t300ms_led.npz", "(a) 850 nm LED"),
            ("passive_cal_est", "L_cal_est", +1, "alumina_T800_water_quench_s1_t300ms_passive.npz", "(b) passive, flat-field cal."))):
        d = np.load(os.path.join(OBS, fn))
        z = det["tuning"][mode]["z_high"]
        m, _ = detect_cracks(d[key], pol, z_high=z, z_low=z / 2)
        A = anomaly_map(d[key]) * pol
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(np.clip(A[r0:], -3, 3), cmap="gray", vmin=-3, vmax=3, aspect="auto")
        from scipy.ndimage import binary_dilation as _bd
        g_ = _bd(d["mask"][r0:], iterations=2); m_ = _bd(m[r0:], iterations=2)
        rgb = np.zeros((720 - r0, 1280, 4))
        rgb[g_] = [0.1, 0.9, 0.2, 0.85]
        rgb[m_] = [0.95, 0.15, 0.15, 0.9]
        rgb[m_ & g_] = [1, 0.85, 0, 1]
        ax.imshow(rgb, aspect="auto", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8)
        if j == 0:
            ax.text(0, -0.08, "green: ground truth   red: detected   yellow: both", transform=ax.transAxes, fontsize=6, va="top")
    # (c) F1 by mode and T0 (held-out seeds)
    ax = fig.add_subplot(gs[0, 2])
    modes = [("passive_nominal", "passive\nnominal", C3), ("passive_cal_est", "passive\ncalibrated", C5),
             ("passive_cal_true", "passive\nideal cal.", C4), ("led", "LED", C1)]
    T0s = [600, 800, 1000]
    wdt = 0.2
    for i, (m, lab, col) in enumerate(modes):
        vals = [[r["f1"] for r in det["test"][m] if r["T0"] == T0] for T0 in T0s]
        mu = [np.mean(v) for v in vals]; sd = [np.std(v) for v in vals]
        ax.bar(np.arange(3) + (i - 1.5) * wdt, mu, wdt, yerr=sd, color=col, label=lab.replace("\n", " "), capsize=1.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{t} °C" for t in T0s]); ax.set_ylabel("F1 (held-out seeds)")
    ax.set_title("(c) crack-pixel F1"); ax.legend(frameon=False, fontsize=6); ax.set_ylim(0, 1)
    # (d) recall vs opening
    ax = fig.add_subplot(gs[1, 0])
    for m, lab, col in modes:
        rv = det["recall_vs_opening"][m]
        labs = ["<0.5", "0.5–1", "1–2", "2–5", ">5"]
        ax.plot(range(5), rv["recall"], "o-", ms=3, color=col, label=lab.replace("\n", " "))
    ax.set_xticks(range(5)); ax.set_xticklabels(labs); ax.set_xlabel("final crack opening (µm)")
    ax.set_ylabel("recall"); ax.set_title("(d) detectability vs opening"); ax.set_ylim(0, 1)
    # (e) timing distribution (|error|, log scale)
    ax = fig.add_subplot(gs[1, 1])
    for key, col, lab in (("led", C1, "vs rupture"), ("led_vs_opening1um", C2, "vs opening ≥ 1 µm")):
        if key in det["timing"]:
            e = np.sort(np.abs(np.array(det["timing"][key]["errors_us"])))
            ax.semilogx(np.maximum(e, 1), np.arange(1, len(e) + 1) / len(e), color=col, lw=1.3, label=lab)
    ax.axvline(1000, color=GREY, lw=0.6, ls=":")
    ax.set_xlabel("|t$_{event}$ − t$_{true}$| (µs)"); ax.set_ylabel("fraction of crack pixels")
    ax.set_title("(e) LED timing (baseline estimator)"); ax.legend(frameon=False, fontsize=6.5); ax.set_xlim(1, 3e5)
    # (f) materials / negative control
    ax = fig.add_subplot(gs[1, 2])
    cases = [("alumina", "alumina\nboiling"), ("zirconia", "3Y-TZP"), ("sic", "SiC\n(no cracks)")]
    for i, (mat, lab) in enumerate(cases):
        for k, (mm, col, nm) in enumerate((("led", C1, "LED"), ("passive_cal_est", C5, "passive cal."))):
            rr = [r for r in det["other"].get(mm, []) if r["material"] == mat]
            if not rr: continue
            r = rr[0]
            xb = i + (k - 0.5) * 0.36
            if r["n_gt"] > 0:
                ax.bar(xb, r["precision"], 0.36, color=col, label=nm if i == 0 else None)
            else:
                ax.text(i, 0.2 - 0.1 * k, f"{nm}: {r['n_det']} false px", ha="center", fontsize=5.8, color=col)
    ax.set_xticks(range(3)); ax.set_xticklabels([c[1] for c in cases], fontsize=6.5); ax.set_ylim(0, 1)
    ax.set_ylabel("precision"); ax.set_title("(f) other cases ($T_0$ = 800 °C)"); ax.legend(frameon=False, fontsize=6)
    save(fig, "fig7_detection")

# ---------------------------------------------------------------- Fig 8 -----
if want("fig8"):
    fr = jload("frames.json")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    d = fr["led"]
    fps = [k for k in d if k.isdigit()]
    x = [d[k]["bytes_per_s"] for k in fps]
    y = [d[k]["abs_median_err_s"] * 1e3 for k in fps]
    ax.loglog(x, y, "o-", color=C2, label="frame camera, 12-bit")
    for xi, yi, k in zip(x, y, fps):
        ax.annotate(f"{int(k):,} fps: {d[k]['hit_frac']*100:.0f}% hits", (xi, yi), textcoords="offset points",
                    xytext=(-6, 6), ha="right", fontsize=6)
    e = d["events"]
    ax.loglog([e["bytes_per_s"]], [e["abs_median_err_s"] * 1e3], "*", ms=12, color=C1, label="event camera")
    ax.annotate(f"{e['hit_frac']*100:.0f}% hits", (e["bytes_per_s"], e["abs_median_err_s"] * 1e3),
                textcoords="offset points", xytext=(8, -3), fontsize=6, color=C1)
    ax.set_xlim(3e5, 4e9); ax.set_ylim(0.1, 400)
    ax.set_xlabel("data rate, 256×160 px ROI (bytes/s)"); ax.set_ylabel("median |timing error| (ms)")
    ax.set_title("LED mode, false alarms ≤ 5 %", fontsize=8); ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    save(fig, "fig8_event_vs_frame")

# ---------------------------------------------------------------- Fig 9 -----
if want("fig9"):
    rb = []
    for f in glob.glob(os.path.join(RES, "raw", "robust_*.json")):
        rb += jload(os.path.basename(f))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    for ax, mode, col in ((axs[0], "led", C1), (axs[1], "passive", C5)):
        rr = [r for r in rb if r["mode"] == mode]
        base = [r for r in rr if r["variant"] == "baseline"]
        rr = sorted([r for r in rr if r["variant"] != "baseline"], key=lambda r: r["variant"])
        yy = np.arange(len(rr))
        ax.barh(yy, [r["f1"] for r in rr], color=col, alpha=0.85, label="frozen threshold")
        ax.plot([r["best_f1"] for r in rr], yy, "k|", ms=9, mew=1.5, label="best threshold")
        if base:
            ax.axvline(base[0]["f1"], color="k", lw=0.8, ls="--", label=f"baseline {base[0]['f1']:.2f}")
        ax.set_yticks(yy); ax.set_yticklabels([r["variant"] for r in rr], fontsize=6.5)
        ax.set_xlabel("crack-pixel F1"); ax.set_title("(a) LED mode" if mode == "led" else "(b) passive, ideal calibration")
        ax.legend(frameon=False, fontsize=6, loc="lower right"); ax.set_xlim(0, 0.8)
    fig.tight_layout()
    save(fig, "fig9_robustness")

# ---------------------------------------------------------------- Fig 10 ----
if want("fig10"):
    fr = jload("fracture.json")
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for rec, col, lab in zip(sorted(fr["cooling_compare"], key=lambda r: r["cooling"]), (C2, C1),
                             ("sub-cooled water boiling curve", "effective h = 3×10⁴ W/m²K")):
        t = np.array(rec["t"]) * 1e3
        ax.plot(t, rec["T_surface_C"], color=col, lw=1.3, label=lab)
        bt = np.array(rec["break_time_ms"])
        if len(bt):
            ax.plot(bt, np.full_like(bt, 60 if col == C1 else 30), "|", color=col, ms=6, alpha=0.5)
    ax.set_xscale("log"); ax.set_xlim(0.1, 1000)
    ax.set_xlabel("time after quench (ms)"); ax.set_ylabel("quenched-edge T (°C)")
    ax.set_title("cooling law sets crack timing (ticks = bond breaks)", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, "fig10_cooling_law")


# ---------------------------------------------------------------- Fig 11 ----
if want("fig11"):
    fr = jload("fracture.json")
    B = fr["births"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.2))
    ax = axs[0]
    wb = np.concatenate([b["w_birth_um"] for b in B]); wf = np.concatenate([b["w_final_um"] for b in B])
    bins = np.logspace(-1.3, 1.5, 40)
    ax.hist(wb, bins=bins, color=C2, alpha=0.75, label=f"at rupture (median {np.median(wb):.2f} µm)")
    ax.hist(wf, bins=bins, color=C1, alpha=0.6, label=f"at 300 ms (median {np.median(wf):.2f} µm)")
    ax.axvspan(2.0, 3.0, color="#ddd", lw=0, zorder=0); ax.text(3.2, ax.get_ylim()[1] * 0.55, "single-event\nvisibility\n(LED)", fontsize=6, color=GREY)
    ax.set_xscale("log"); ax.set_xlabel("crack opening (µm)"); ax.set_ylabel("bonds")
    ax.legend(frameon=False, fontsize=5.8, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
    ax.set_title("(a) cracks are born sub-resolution")
    ax = axs[1]
    for T0, col in ((600, C3), (800, C1), (1000, C2)):
        d = np.concatenate([b["delay_1um_ms"] for b in B if b["T0"] == T0])
        d = np.sort(np.maximum(d, 1e-3))
        ax.semilogx(d, np.arange(1, len(d) + 1) / len(d) * np.mean([b["frac_reach_1um"] for b in B if b["T0"] == T0]),
                    color=col, lw=1.3, label=f"ΔT = {T0-20} K")
    ax.set_xlabel("delay rupture → opening ≥ 1 µm (ms)"); ax.set_ylabel("fraction of broken bonds")
    ax.set_title("(b) optical emergence lags rupture"); ax.legend(frameon=False, fontsize=6.5)
    ax = axs[2]
    for T0, col in ((600, C3), (800, C1), (1000, C2)):
        d = np.concatenate([b["delay_2um_ms"] for b in B if b["T0"] == T0])
        d = np.sort(np.maximum(d, 1e-3))
        ax.semilogx(d, np.arange(1, len(d) + 1) / len(d) * np.mean([b["frac_reach_2um"] for b in B if b["T0"] == T0]),
                    color=col, lw=1.3, label=f"ΔT = {T0-20} K")
    ax.set_xlabel("delay rupture → opening ≥ 2 µm (ms)"); ax.set_title("(c) same, 2 µm")
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig11_crack_birth")
